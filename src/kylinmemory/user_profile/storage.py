"""Authenticated encrypted persistence for complete profile documents."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Protocol

from kylinmemory.common.files import FileWatch

from .codec import decode_profile, encode_profile
from .models import UserProfile


class ProfileDependencyError(RuntimeError):
    """The optional encrypted profile backend is unavailable."""


def _validate_key(key: bytes) -> None:
    # L1 derives its user identifier from these same encoded bytes. Keep the
    # existing key format even when encrypted profile storage is not installed.
    if len(base64.b64decode(key, altchars=b'-_', validate=True)) != 32:
        raise ValueError("Profile key must contain 32 URL-safe base64-encoded bytes")


def require_profile_crypto():
    try:
        from cryptography import fernet
    except ImportError as exc:
        raise ProfileDependencyError("Encrypted profiles require pip install 'kylinmemory[crypto]'") from exc
    return fernet


class ProfileNotFoundError(KeyError):
    pass


class ProfileDecryptionError(ValueError):
    pass


class KeyProvider(Protocol):
    def get_key(self) -> bytes: ...


class EnvironmentKeyProvider:
    def __init__(self, variable: str = "KYLINMEMORY_PROFILE_KEY") -> None:
        self.variable = variable

    def get_key(self) -> bytes:
        value = os.environ.get(self.variable)
        if not value:
            raise RuntimeError(f"missing encryption key environment variable: {self.variable}")
        key = value.encode("ascii")
        _validate_key(key)
        return key


class FileKeyProvider:
    """Local-development key provider; production deployments should use a KMS."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cached: tuple[tuple[int, ...], bytes] | None = None
        self._watch: FileWatch | None = None

    def _invalidate(self) -> None:
        self._cached = None
        if self._watch is not None:
            self._watch.close()
            self._watch = None

    def clear_cache(self) -> None:
        with self._lock:
            self._invalidate()

    def get_key(self) -> bytes:
        with self._lock:
            stat = self.path.stat()
            # Include file identity: rotation can preserve both size and mtime.
            signature = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            # Linux may coalesce successive writes into one timestamp tick.
            # Use a nonblocking notification only until that timestamp settles.
            recent = time.time_ns() - max(stat.st_mtime_ns, stat.st_ctime_ns) < 2_000_000_000
            if self._cached and self._cached[0][:2] != signature[:2]:
                self._invalidate()
            changed = self._watch is not None and self._watch.changed()
            if not recent and self._watch is not None:
                self._watch.close()
                self._watch = None
            if not changed and self._cached and self._cached[0] == signature:
                return self._cached[1]

            cacheable = True
            if recent and sys.platform == "linux" and self._watch is None:
                try:
                    self._watch = FileWatch(self.path)
                except (AttributeError, ImportError, OSError):
                    # Unsupported filesystem or watch limit: prefer a fresh key.
                    cacheable = False
            self._cached = None
            try:
                key = self.path.read_bytes().strip()
                _validate_key(key)
            except Exception:
                self._invalidate()
                raise
            if cacheable:
                self._cached = signature, key
            return key

    def create(self) -> bytes:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                raise FileExistsError(f"refusing to overwrite existing key: {self.path}")
            key = base64.urlsafe_b64encode(os.urandom(32))
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(key + b"\n")
            self._invalidate()
            return key


def _file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass(frozen=True)
class GroupSnapshot:
    path: Path
    version: tuple[int, ...]
    groups: Mapping[str, frozenset[str]]

    @classmethod
    def build(cls, path, version, profile):
        links = defaultdict(set)
        for field, entry in profile.entries.items():
            if not entry.archived:
                for evidence in entry.evidence:
                    if evidence.atom_id:
                        links[evidence.atom_id].add(field.split(".", 1)[0])
        return cls(path, version, MappingProxyType(
            {mid: frozenset(groups) for mid, groups in links.items()}))

    def current(self):
        try:
            return self.version == _file_version(self.path)
        except OSError:
            return False


class EncryptedFileProfileStore:
    """Stores one Fernet-authenticated ciphertext file per pseudonymous user key."""

    def __init__(self, directory: str | Path, key_provider: KeyProvider) -> None:
        self.directory = Path(directory)
        self.key_provider = key_provider
        self._groups: GroupSnapshot | None = None
        self._lock = threading.RLock()

    def _key(self) -> bytes:
        return self.key_provider.get_key()

    def _profile_path(self, user_id: str) -> Path:
        return self._profile_path_for_key(user_id, self._key())

    def _profile_path_for_key(self, user_id: str, key: bytes) -> Path:
        raw_key = base64.urlsafe_b64decode(key)
        digest = hmac.new(raw_key, user_id.encode("utf-8"), hashlib.sha256).hexdigest()
        return self.directory / f"{digest}.profile.enc"

    def group_snapshot(self, user_id: str) -> GroupSnapshot | None:
        """Publish one immutable index. Never retain the decrypted profile."""
        path = self._profile_path(user_id)
        cached = self._groups
        if cached and cached.path == path and cached.current():
            return cached
        with self._lock:
            cached = self._groups
            if cached and cached.path == path and cached.current():
                return cached
            version = _file_version(path)
            profile = self.load(user_id)
            snapshot = GroupSnapshot.build(path, version, profile)
            if not snapshot.current() or path != self._profile_path(user_id):
                return None
            self._groups = snapshot
            return snapshot

    def exists(self, user_id: str) -> bool:
        with self._lock:
            return self._profile_path(user_id).exists()

    def load(self, user_id: str) -> UserProfile:
        with self._lock:
            key = self._key()
            path = self._profile_path_for_key(user_id, key)
            if not path.exists():
                raise ProfileNotFoundError(user_id)
            crypto = require_profile_crypto()
            try:
                plaintext = crypto.Fernet(key).decrypt(path.read_bytes())
                profile = decode_profile(plaintext)
            except (crypto.InvalidToken, ValueError) as exc:
                raise ProfileDecryptionError(f"cannot decrypt or validate profile for {user_id!r}") from exc
            if not hmac.compare_digest(profile.user_id, user_id):
                raise ProfileDecryptionError("encrypted profile belongs to a different user")
            return profile

    def save(self, profile: UserProfile) -> None:
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            key = self._key()
            ciphertext = require_profile_crypto().Fernet(key).encrypt(encode_profile(profile))
            target = self._profile_path_for_key(profile.user_id, key)
            fd, temporary_name = tempfile.mkstemp(prefix=".profile-", dir=self.directory)
            try:
                with os.fdopen(fd, "wb") as stream:
                    if hasattr(os, "fchmod"):
                        os.fchmod(stream.fileno(), 0o600)
                    stream.write(ciphertext)
                    stream.flush()
                    os.fsync(stream.fileno())
                written = os.stat(temporary_name)
                os.replace(temporary_name, target)
                self._groups = None
                # A concurrent writer may already have replaced our file.
                try:
                    version = _file_version(target)
                except OSError:
                    return
                if written.st_ino and version[:2] == (written.st_dev, written.st_ino):
                    self._groups = GroupSnapshot.build(target, version, profile)
            finally:
                Path(temporary_name).unlink(missing_ok=True)

    def delete(self, user_id: str) -> bool:
        with self._lock:
            path = self._profile_path(user_id)
            if not path.exists():
                return False
            path.unlink()
            self._groups = None
            return True
