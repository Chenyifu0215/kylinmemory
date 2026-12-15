"""L1 Atom and L2 Scenario memory for the local runtime.

This module is deliberately dependency-light.  L1 is an append-only JSONL
audit stream backed by SQLite/FTS5 for current-version retrieval.  L2 is a
scope-isolated set of Markdown scene blocks with a small JSON index.  LLM
extraction/consolidation can be plugged in later; deterministic callers can
already validate, persist, retrieve, and consolidate records safely.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import secrets
import sqlite3
import tempfile
import threading
import time
from urllib.parse import quote, urlsplit, urlunsplit
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import httpx

from kylinmemory.support.config import get_hermes_home
from kylinmemory.support.clock import now as _hermes_now
from kylinmemory.pipeline import memory_graph
from kylinmemory.pipeline.l1_embeddings import EmbeddingError, _normalize_embedding

logger = logging.getLogger(__name__)


_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_SQLITE_IN_CHUNK = 500


class OpenAICompatibleEmbedding:
    """Standard OpenAI Embeddings client for L1 Atom vectors.

    Sends batches of texts and reads top-level ``data`` entries, ordered by
    their input indexes. Vectors are normalized before persistence.
    """

    provider_name = "openai-compatible"

    def __init__(self, *, model: str, dimensions: int | str | None, base_url: str,
                 api_key: str = "", timeout: float = 10.0, batch_size: int = 32,
                 max_retries: int = 2, retry_base_delay: float = 0.5):
        self.model = str(model or "").strip()
        raw_dimensions = dimensions
        self._dimensions_auto = raw_dimensions is None or str(raw_dimensions).strip().lower() == "auto"
        if self._dimensions_auto:
            self.dimensions: int | None = None
        else:
            self.dimensions = int(raw_dimensions)
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.timeout = min(max(float(timeout), 0.1), 120.0)
        self.batch_size = max(1, min(int(batch_size), 128))
        self.max_retries = max(0, min(int(max_retries), 5))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self._client_lock = threading.Lock()
        self._http_client: httpx.Client | None = None
        self._closed = False
        if not self.model or (self.dimensions is not None and self.dimensions <= 0) or not re.match(r"^https?://", self.base_url, re.I):
            raise EmbeddingError("invalid OpenAI-compatible embedding configuration")

    @property
    def model_id(self) -> str:
        """Return a stable model identity once dimensions are known.

        ``dimensions: auto`` cannot participate in the identity until the
        first successful embedding response tells us the vector size.
        """
        dimensions = self.dimensions if self.dimensions is not None else "auto"
        digest = hashlib.sha256(
            f"{self.provider_name}\0{self.base_url}\0{self.model}\0{dimensions}".encode()
        ).hexdigest()[:24]
        return f"atom_remote_{digest}"

    @property
    def endpoint(self) -> str:
        url = urlsplit(self.base_url)
        path = url.path.rstrip("/")
        if not path:
            path = "/v1/embeddings"
        elif not path.endswith("/embeddings"):
            path += "/embeddings"
        return urlunsplit((url.scheme, url.netloc, path, url.query, ""))

    def _get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._closed:
                raise EmbeddingError("embedding client closed")
            if self._http_client is None:
                self._http_client = httpx.Client(
                    timeout=self.timeout,
                    limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
                )
            return self._http_client

    def close(self) -> None:
        with self._client_lock:
            self._closed = True
            if self._http_client is not None:
                self._http_client.close()
                self._http_client = None

    def _retry_delay(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                parsed = float(retry_after)
                if 0.0 <= parsed <= 30.0:
                    return parsed
            except ValueError:
                pass
        base = self.retry_base_delay * (2**attempt)
        return min(base + random.uniform(0.0, base * 0.25), 15.0)

    def _request(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "input": list(texts), "encoding_format": "float"}
        for attempt in range(self.max_retries + 1):
            retry_after = None
            try:
                response = self._get_client().post(self.endpoint, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                break
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in _RETRYABLE_STATUS_CODES or attempt == self.max_retries:
                    raise EmbeddingError(f"embedding HTTP {exc.response.status_code}") from exc
                retry_after = exc.response.headers.get("Retry-After")
            except (httpx.TransportError, TimeoutError) as exc:
                if attempt == self.max_retries:
                    raise EmbeddingError("embedding request failed") from exc
            except (httpx.HTTPError, ValueError, OSError, RuntimeError) as exc:
                raise EmbeddingError("embedding request failed") from exc
            delay = self._retry_delay(attempt, retry_after)
            if delay:
                time.sleep(delay)
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError("embedding response length is invalid")
        vectors: list[Any] = [None] * len(texts)
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
                raise EmbeddingError("embedding response item is invalid")
            index = item.get("index")
            if type(index) is not int or not 0 <= index < len(texts) or vectors[index] is not None:
                raise EmbeddingError("embedding response indexes are invalid")
            vectors[index] = item["embedding"]
        dimensions = self.dimensions
        if dimensions is None:
            try:
                dimensions = len(vectors[0])
            except (IndexError, TypeError) as exc:
                raise EmbeddingError("embedding response vector is invalid") from exc
            if dimensions <= 0:
                raise EmbeddingError("embedding response vector is empty")
        normalized = [_normalize_embedding(vector, dimensions) for vector in vectors]
        # Only commit the detected dimension after the complete response has
        # validated successfully; a malformed batch must not poison the
        # client for subsequent retries.
        with self._client_lock:
            if self.dimensions is None:
                self.dimensions = dimensions
            elif self.dimensions != dimensions:
                raise EmbeddingError("embedding dimension mismatch")
        return normalized

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        values = [str(text) for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(values), self.batch_size):
            vectors.extend(self._request(values[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        result = self.embed_documents([text])
        if not result:
            raise EmbeddingError("empty query embedding")
        return result[0]


def create_atom_embedding(config: Mapping[str, Any] | None) -> OpenAICompatibleEmbedding | None:
    """Create the configured standard OpenAI Embeddings client.

    ``mode`` may be ``remote``/``openai-compatible`` (``disabled`` remains
    the safe default).  ``dimensions: auto`` is resolved from the first
    response. Secrets come from environment variables or the data directory's
    ``.env`` file. An empty ``api_key_env`` enables an anonymous local endpoint.
    """
    cfg = dict(config or {})
    mode = str(cfg.get("mode", "disabled") or "disabled").strip().lower()
    if mode not in {"remote", "openai", "openai-compatible"}:
        return None
    model = str(cfg.get("model") or os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small")
    base_url = str(
        cfg.get("base_url")
        or os.getenv("OPENAI_EMBEDDING_BASE_URL")
        or "https://api.openai.com/v1"
    )
    # An explicitly empty api_key_env enables anonymous local servers.  Keep
    # the historical OPENAI_API_KEY fallback only when neither key field was
    # supplied at all.
    if "api_key_env" in cfg:
        key_env = str(cfg.get("api_key_env") or "").strip()
    elif "key_env" in cfg:
        key_env = str(cfg.get("key_env") or "").strip()
    else:
        key_env = "OPENAI_API_KEY"
    api_key = os.getenv(key_env, "") if key_env else ""
    if not api_key and key_env:
        try:
            # Reuse the runtime's dotenv/profile secret resolver without
            # storing credentials in memory configuration.
            from kylinmemory.support.config import get_env_value

            api_key = str(get_env_value(key_env) or "")
        except Exception:
            pass
    # A non-empty key environment remains required for hosted services.  An
    # explicitly empty api_key_env is the opt-in anonymous/local mode.
    if not api_key and key_env:
        return None
    try:
        dimensions = cfg.get("dimensions", "auto")
        return OpenAICompatibleEmbedding(model=model, dimensions=dimensions, base_url=base_url,
                                         api_key=api_key, timeout=float(cfg.get("timeout", 10.0)),
                                         batch_size=int(cfg.get("batch_size", 32)),
                                         max_retries=int(cfg.get("max_retries", 2)),
                                         retry_base_delay=float(cfg.get("retry_base_delay", 0.5)))
    except (TypeError, ValueError, EmbeddingError):
        logger.info("L1 embedding configuration unavailable; using lexical retrieval")
        return None

ATOM_TYPES = frozenset({"persona", "episodic", "instruction", "work_fact", "work_task", "work_method", "work_artifact"})
CHAT_TYPES = frozenset({"persona", "episodic", "instruction"})
CODE_TYPES = frozenset({"work_fact", "work_task", "work_method", "work_artifact"})
TYPE_ALIASES = {"episode": "episodic", "instruct": "instruction", "preference": "persona"}
PRIORITY_MIN = {"persona": 50, "episodic": 60, "instruction": 70, "work_fact": 70, "work_task": 70, "work_method": 70, "work_artifact": 70}
ALLOWED_METADATA = {
    "persona": set(), "episodic": {"activity_start_time", "activity_end_time"},
    "instruction": set(), "work_fact": {"work_object", "status", "activity_start_time", "activity_end_time"},
    "work_task": {"owner", "deadline", "status"}, "work_method": {"scope", "method_type"},
    "work_artifact": {"artifact_type", "artifact_ref"},
}
_NOISE = re.compile(r"^\s*(?:/\S+|NO_REPLY|bootstrap|session reset|system note)\b", re.I)
_XML = re.compile(r"</?\s*(?:memory|persona|scene|user[-_ ]profile)[^>]*>", re.I)
_SAFE_FILENAME = re.compile(r"[^\w\-.\u3400-\u9fff]+", re.UNICODE)


def utc_iso(value: datetime | None = None) -> str:
    return (value or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_validity_time(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("validity timestamps require a timezone")
    return utc_iso(parsed)


def _validity_clause(table: str, at: str) -> tuple[str, tuple[str, str]]:
    return (f"(julianday(COALESCE({table}.valid_from,{table}.created_time)) <= julianday(?) "
            f"AND ({table}.valid_until IS NULL OR julianday({table}.valid_until) > julianday(?)))", (at, at))


def _scene_iso() -> str:
    """Return an aware L2 metadata timestamp in the user's wall-clock zone."""
    return _hermes_now().isoformat()


def normalize_scope(team_id: str | None = None, agent_id: str | None = None, user_id: str | None = None) -> str:
    team = str(team_id or user_id or "default")
    agent = str(agent_id or "default")
    return f"team:{team}|agent:{agent}"


def _safe_scope(scope: str) -> str:
    encoded = quote(str(scope), safe="-_.!~*'()")
    if len(encoded) <= 180:
        return encoded
    return encoded[:140] + "-" + hashlib.sha256(str(scope).encode("utf-8")).hexdigest()[:24]


def sanitize_l0_text(value: Any) -> str:
    if isinstance(value, list):
        value = "\n".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in value)
    text = _XML.sub(" ", str(value or ""))
    text = re.sub(r"\x00|data:image/[^;]+;base64,[^\s]+", " ", text, flags=re.I)
    text = re.sub(r"^\s*\[[^\]]*(?:gateway|telegram|discord|timestamp)[^\]]*\]\s*", "", text, flags=re.I)
    return " ".join(text.split()).strip()


def should_extract_l1(content: str) -> bool:
    text = sanitize_l0_text(content)
    if not text or _NOISE.search(text) or text in {"?", "？"}:
        return False
    if len(text) <= 5 and not any(ch.isalnum() for ch in text):
        return False
    return True


def _now_ms() -> int:
    return int(time.time() * 1000)


def new_atom_id() -> str:
    return f"m_{_now_ms()}_{secrets.token_hex(4)}"


@dataclass(slots=True)
class Atom:
    id: str
    content: str
    type: str
    priority: int
    scene_name: str = ""
    source_message_ids: list[int] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamps: list[str] = field(default_factory=list)
    createdAt: str = ""
    updatedAt: str = ""
    version: int = 0
    sessionKey: str = ""
    sessionId: str = ""
    taskId: str = ""
    teamId: str = ""
    userId: str = ""
    agentId: str = ""
    valid_from: str | None = None
    valid_until: str | None = None
    ingested_at: str | None = None
    superseded_by: str | None = None
    is_ephemeral: bool = False

    def active_at(self, at: str) -> bool:
        point = datetime.fromisoformat(at.replace("Z", "+00:00"))
        start = datetime.fromisoformat((self.valid_from or self.createdAt or at).replace("Z", "+00:00"))
        end = datetime.fromisoformat(self.valid_until.replace("Z", "+00:00")) if self.valid_until else None
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        return start <= point and (end is None or point < end)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], *, mode: str = "chat", new_id: bool = True) -> "Atom":
        mode = str(mode or "chat").strip().lower()
        if mode not in {"chat", "code"}:
            raise ValueError("mode must be chat or code")
        raw_type = str(value.get("type", "")).strip().lower()
        atom_type = TYPE_ALIASES.get(raw_type, raw_type)
        allowed = CHAT_TYPES if mode == "chat" else CODE_TYPES
        if atom_type not in allowed:
            raise ValueError(f"unsupported atom type: {raw_type}")
        content = sanitize_l0_text(value.get("content"))
        if not content:
            raise ValueError("atom content is empty")
        try:
            priority = int(value.get("priority", 50))
        except (TypeError, ValueError) as exc:
            raise ValueError("priority must be an integer") from exc
        if not (priority == -1 and atom_type == "instruction" or 0 <= priority <= 100):
            raise ValueError("priority outside 0..100")
        if priority != -1 and priority < PRIORITY_MIN[atom_type]:
            raise ValueError("priority below type threshold")
        metadata = value.get("metadata") or {}
        if not isinstance(metadata, dict) or set(metadata) - (ALLOWED_METADATA[atom_type] | {"merged_session_ids"}):
            raise ValueError("unknown atom metadata")
        # A newly stored Atom always has at least one related timestamp.  An
        # empty LLM timestamp array means "not specified", so anchor it at
        # persistence time rather than creating an untraceable empty record.
        timestamps = value.get("timestamps")
        if timestamps in (None, []):
            timestamps = [utc_iso()]
        if not isinstance(timestamps, list) or any(not isinstance(x, str) for x in timestamps):
            raise ValueError("timestamps must be a string array")
        now = utc_iso()
        start = normalize_validity_time(value.get("valid_from"))
        end = normalize_validity_time(value.get("valid_until"))
        ephemeral = value.get("is_ephemeral", False)
        if not isinstance(ephemeral, bool) or (ephemeral and not end):
            raise ValueError("ephemeral atoms require an expiration")
        if start and end and datetime.fromisoformat(start) >= datetime.fromisoformat(end):
            raise ValueError("invalid validity interval")
        return cls(
            id=str(value.get("id") or new_atom_id()) if new_id else str(value["id"]),
            content=content, type=atom_type, priority=priority,
            scene_name=sanitize_l0_text(value.get("scene_name")),
            source_message_ids=[int(x) for x in (value.get("source_message_ids") or [])],
            metadata=metadata, timestamps=sorted(set(timestamps)),
            entities=list(dict.fromkeys(sanitize_l0_text(entity).casefold()[:100]
                          for entity in (value.get("entities") or [])[:5]
                          if isinstance(entity, str) and sanitize_l0_text(entity)))
            if isinstance(value.get("entities"), list) else [],
            createdAt=str(value.get("createdAt") or now), updatedAt=now,
            version=int(value.get("version", 0)),
            sessionKey=str(value.get("sessionKey") or ""), sessionId=str(value.get("sessionId") or ""),
            taskId=str(value.get("taskId") or ""), teamId=str(value.get("teamId") or ""),
            userId=str(value.get("userId") or ""), agentId=str(value.get("agentId") or ""),
            valid_from=start, valid_until=end, is_ephemeral=ephemeral,
            ingested_at=value.get("ingested_at"), superseded_by=value.get("superseded_by"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "content": self.content, "type": self.type, "priority": self.priority, "scene_name": self.scene_name,
                "source_message_ids": list(self.source_message_ids), "entities": list(self.entities), "metadata": dict(self.metadata), "timestamps": list(self.timestamps),
                "createdAt": self.createdAt, "updatedAt": self.updatedAt, "version": self.version, "sessionKey": self.sessionKey,
                "sessionId": self.sessionId, "taskId": self.taskId, "teamId": self.teamId, "userId": self.userId, "agentId": self.agentId,
                "valid_from": self.valid_from, "valid_until": self.valid_until, "ingested_at": self.ingested_at,
                "superseded_by": self.superseded_by, "is_ephemeral": self.is_ephemeral}


def _fts_terms(query: str) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9_./+#-]+|[\u3400-\u9fff]+", sanitize_l0_text(query))
    return [x for x in terms if len(x) >= 2][:12]


def _index_text(text: str) -> str:
    """Keep CJK characters independently searchable without Jieba."""
    return text


class AtomStore:
    """Durable L1 store.  SQLite contains current versions; JSONL keeps history."""

    def __init__(self, root: str | Path | None = None, *, db_name: str = "vectors.db",
                 embedding: Mapping[str, Any] | None = None,
                 retrieval: Mapping[str, Any] | None = None):
        self.retrieval = retrieval if retrieval is not None else {}
        self.root = Path(root or get_hermes_home())
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / db_name
        self.records_dir = self.root / "records"
        self.records_dir.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._jsonl_lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        try:
            from kylinmemory.ingestion.state import apply_wal_with_fallback
        except ImportError:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:
                self._conn.execute("PRAGMA journal_mode=DELETE")
        else:
            apply_wal_with_fallback(self._conn, db_label=self.db_path.name)
        self._conn.executescript("""
        CREATE TABLE IF NOT EXISTS l1_records (
          id TEXT PRIMARY KEY, content TEXT NOT NULL, type TEXT NOT NULL,
          priority INTEGER NOT NULL, scene_name TEXT, session_key TEXT,
          session_id TEXT, task_id TEXT, team_id TEXT, user_id TEXT, agent_id TEXT,
          version INTEGER NOT NULL, timestamp_str TEXT, timestamp_start TEXT,
          timestamp_end TEXT, created_time TEXT NOT NULL, updated_time TEXT NOT NULL,
          metadata_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_l1_scope ON l1_records(team_id,agent_id,user_id,session_id,updated_time);
        CREATE VIRTUAL TABLE IF NOT EXISTS l1_fts USING fts5(content, content_original UNINDEXED, id UNINDEXED, type UNINDEXED, scene_name UNINDEXED, team_id UNINDEXED, user_id UNINDEXED, agent_id UNINDEXED, session_id UNINDEXED);
        CREATE VIRTUAL TABLE IF NOT EXISTS l1_fts_trigram USING fts5(content, content_original UNINDEXED, id UNINDEXED, type UNINDEXED, scene_name UNINDEXED, team_id UNINDEXED, user_id UNINDEXED, agent_id UNINDEXED, session_id UNINDEXED, tokenize='trigram');
        CREATE TABLE IF NOT EXISTS embedding_meta (
          model_id TEXT PRIMARY KEY, provider TEXT NOT NULL, model TEXT NOT NULL,
          dimensions INTEGER NOT NULL, status TEXT NOT NULL, updated_time TEXT NOT NULL
        );
        """)
        self._conn.executescript(memory_graph.SCHEMA)
        self._conn.commit()
        # NULL distinguishes unmigrated rows from newly written empty evidence.
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(l1_records)")}
            for column, declaration in {
                "source_message_ids_json": "TEXT", "timestamps_json": "TEXT",
                "valid_from": "TEXT", "valid_until": "TEXT", "ingested_at": "TEXT",
                "superseded_by": "TEXT", "is_ephemeral": "INTEGER NOT NULL DEFAULT 0",
            }.items():
                if column not in columns:
                    self._conn.execute(f"ALTER TABLE l1_records ADD COLUMN {column} {declaration}")
        self.embedding = None
        self.embedding_meta: dict[str, Any] | None = None
        self.needs_reindex = False
        self._sqlite_vec = None
        self._vec_table: str | None = None
        try:
            # sqlite-vec is loaded from the installed Python package. If it is
            # unavailable, vector writes are skipped and FTS remains usable.
            from kylinmemory.pipeline.l1_embeddings import load_sqlite_vec_extension

            self._sqlite_vec = load_sqlite_vec_extension(self._conn)
        except Exception:
            self._sqlite_vec = None
        try:
            self.embedding = create_atom_embedding(embedding)
            self._sync_embedding_meta()
        except Exception:
            logger.info("L1 embedding service unavailable; using lexical retrieval", exc_info=True)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()
        close = getattr(self.embedding, "close", None)
        if callable(close):
            close()

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("AtomStore is closed")

    def _sync_embedding_meta(self) -> bool:
        """Create/update vector metadata once the embedding dimension is known."""
        with self._lock:
            self._require_open()
            if self.embedding is None or self.embedding.dimensions is None:
                return False
            meta = {
                "model_id": self.embedding.model_id,
                "provider": self.embedding.provider_name,
                "model": self.embedding.model,
                "dimensions": int(self.embedding.dimensions),
            }
            if self.embedding_meta == meta and self._vec_table is not None:
                return True
            self.embedding_meta = meta
            self._register_embedding_meta()
            return self._vec_table is not None

    def _register_embedding_meta(self) -> None:
        meta = self.embedding_meta
        if not meta or meta.get("dimensions") is None or self._sqlite_vec is None:
            # Embeddings without sqlite-vec have nowhere durable to go. Keep
            # the FTS-only mode explicit instead of pretending a vector index
            # is pending forever.
            self.needs_reindex = False
            return
        with self._lock, self._conn:
            if self._sqlite_vec is not None:
                digest = hashlib.sha256(str(meta["model_id"]).encode("utf-8")).hexdigest()[:20]
                self._vec_table = f"l1_vec_{digest}"
                self._conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._vec_table} USING vec0(embedding float[{int(meta['dimensions'])}] distance_metric=cosine)"
                )
            current = self._conn.execute(
                "SELECT model_id,provider,model,dimensions FROM embedding_meta WHERE status='active' LIMIT 1"
            ).fetchone()
            changed = current is not None and (
                str(current["model_id"]) != str(meta["model_id"])
                or str(current["provider"]) != str(meta["provider"])
                or str(current["model"]) != str(meta["model"])
                or int(current["dimensions"]) != int(meta["dimensions"])
            )
            if changed:
                # Vectors are model/dimension-bound. Metadata and FTS remain
                # usable while the new model backfills the vector index.
                if current is not None and self._sqlite_vec is not None:
                    old_digest = hashlib.sha256(
                        str(current["model_id"]).encode("utf-8")
                    ).hexdigest()[:20]
                    old_table = f"l1_vec_{old_digest}"
                    if old_table != self._vec_table:
                        self._conn.execute(f"DROP TABLE IF EXISTS {old_table}")
                if self._vec_table:
                    self._conn.execute(f"DELETE FROM {self._vec_table}")
                self._conn.execute("UPDATE embedding_meta SET status='retired' WHERE status='active'")
                self.needs_reindex = True
            self._conn.execute(
                "INSERT OR REPLACE INTO embedding_meta(model_id,provider,model,dimensions,status,updated_time) VALUES(?,?,?,?, 'active', ?)",
                (meta["model_id"], meta["provider"], meta["model"], int(meta["dimensions"]), utc_iso()),
            )
            total = int(self._conn.execute("SELECT COUNT(*) FROM l1_records").fetchone()[0])
            indexed = (
                int(self._conn.execute(f"SELECT COUNT(*) FROM {self._vec_table}").fetchone()[0])
                if self._vec_table
                else 0
            )
            self.needs_reindex = self.needs_reindex or total > indexed

    def _atom_embedding_text(self, atom: Atom) -> str:
        return f"{atom.type}\n{atom.scene_name}\n{atom.content}\n" + " ".join(
            f"{key}:{value}" for key, value in sorted(atom.metadata.items())
        )

    def _delete_vector(self, record_id: str) -> None:
        """Remove all derived vector representations for one Atom.

        sqlite-vec uses the stable SQLite rowid of ``l1_records`` as its
        primary key.  Using that rowid avoids Python's process-randomized
        ``hash()`` and means a database can be closed and reopened without
        losing the record/vector mapping.
        """
        row = self._conn.execute(
            "SELECT rowid FROM l1_records WHERE id=?", (record_id,)
        ).fetchone()
        if row is not None and self._vec_table:
            self._conn.execute(
                f"DELETE FROM {self._vec_table} WHERE rowid=?", (int(row[0]),)
            )

    def _table_exists(self, name: str) -> bool:
        return self._conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None

    def _insert_vector(self, atom: Atom, vector: Sequence[float]) -> None:
        if not self.embedding_meta or not self._vec_table or self._sqlite_vec is None:
            return
        row = self._conn.execute(
            "SELECT rowid FROM l1_records WHERE id=?", (atom.id,)
        ).fetchone()
        if row is None:
            raise sqlite3.IntegrityError("L1 record is missing before vector insert")
        normalized = _normalize_embedding(
            vector, int(self.embedding_meta["dimensions"])
        )
        rowid = int(row[0])
        self._conn.execute(f"DELETE FROM {self._vec_table} WHERE rowid=?", (rowid,))
        self._conn.execute(
            f"INSERT INTO {self._vec_table}(rowid,embedding) VALUES(?,?)",
            (rowid, self._sqlite_vec.serialize(normalized)),
        )

    def _embed_atom(self, atom: Atom) -> list[float] | None:
        if self.embedding is None or self._sqlite_vec is None:
            return None
        try:
            vector = self.embedding.embed_query(self._atom_embedding_text(atom))
            self._sync_embedding_meta()
            if not self.embedding_meta or self._vec_table is None:
                return None
            return _normalize_embedding(vector, int(self.embedding_meta["dimensions"]))
        except Exception as exc:
            logger.warning("L1 embedding failed; retaining metadata/FTS (%s)", type(exc).__name__)
            return None

    def rebuild_vectors(self, *, batch_size: int | None = None) -> dict[str, Any]:
        """Commit each valid batch, stopping if the source changes during remote I/O."""
        with self._lock:
            if self._closed:
                return {"success": False, "embedded": 0, "reason": "store_closed"}
            if self.embedding is None or self._sqlite_vec is None:
                return {"success": False, "embedded": 0, "reason": "embedding_unavailable"}
            size = max(1, min(int(batch_size or getattr(self.embedding, "batch_size", 32) or 32), 256))
            version = self._conn.execute("PRAGMA data_version").fetchone()[0]
            rows = self._conn.execute("SELECT * FROM l1_records ORDER BY updated_time,id").fetchall()
            if not rows:
                with self._conn:
                    if self._vec_table:
                        self._conn.execute(f"DELETE FROM {self._vec_table}")
                self.needs_reindex = False
                return {"success": True, "embedded": 0,
                        "model_id": self.embedding_meta["model_id"] if self.embedding_meta else None}
            # Embedding text does not use entities. Avoid retaining a second full copy of the store.
            changes = self._conn.total_changes
            self.needs_reindex = True

        embedded = 0
        total = len(rows)
        try:
            for start in range(0, total, size):
                atoms = [self._row(row, entities=[]) for row in rows[start:start + size]]
                vectors = self.embedding.embed_documents([self._atom_embedding_text(a) for a in atoms])
                if len(vectors) != len(atoms):
                    raise EmbeddingError("embedding batch length mismatch")
                with self._lock:
                    if self._closed:
                        return {"success": False, "embedded": embedded, "total": total, "reason": "store_closed"}
                    if self._conn.total_changes != changes:
                        return {"success": False, "embedded": embedded, "total": total, "reason": "store_changed"}
                    if not self._sync_embedding_meta():
                        raise EmbeddingError("embedding index is unavailable")
                    with self._conn:
                        self._conn.execute("BEGIN IMMEDIATE")
                        if self._conn.execute("PRAGMA data_version").fetchone()[0] != version:
                            return {"success": False, "embedded": embedded, "total": total, "reason": "store_changed"}
                        if not embedded:
                            self._conn.execute(f"DELETE FROM {self._vec_table}")
                        for atom, vector in zip(atoms, vectors):
                            self._insert_vector(atom, vector)
                    changes = self._conn.total_changes
                    embedded += len(atoms)
                    if embedded == total:
                        self.needs_reindex = False
        except Exception as exc:
            logger.warning("L1 vector rebuild failed at %d/%d (%s)", embedded, total, type(exc).__name__)
            return {"success": False, "embedded": embedded, "total": total, "reason": type(exc).__name__}
        return {"success": True, "embedded": embedded, "model_id": self.embedding_meta["model_id"]}

    def _write_jsonl_many(self, atoms: Sequence[Atom], *, event: dict | None = None) -> None:
        path = self.records_dir / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
        try:
            with self._jsonl_lock, path.open("a", encoding="utf-8") as stream:
                for atom in atoms:
                    record = atom.as_dict()
                    if event:
                        record["audit"] = event
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("L1 JSONL audit append failed", exc_info=True)

    def _write_jsonl(self, atom: Atom, *, event: dict | None = None) -> None:
        self._write_jsonl_many([atom], event=event)

    def _write_record(self, atom: Atom) -> None:
        self._conn.execute("""INSERT OR REPLACE INTO l1_records (
            id,content,type,priority,scene_name,session_key,session_id,task_id,team_id,user_id,agent_id,
            version,timestamp_str,timestamp_start,timestamp_end,created_time,updated_time,metadata_json,
            source_message_ids_json,timestamps_json,valid_from,valid_until,ingested_at,superseded_by,is_ephemeral
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            atom.id, atom.content, atom.type, atom.priority, atom.scene_name, atom.sessionKey, atom.sessionId,
            atom.taskId, atom.teamId, atom.userId, atom.agentId, atom.version,
            atom.timestamps[0] if atom.timestamps else None, min(atom.timestamps, default=None),
            max(atom.timestamps, default=None), atom.createdAt, atom.updatedAt,
            json.dumps(atom.metadata, ensure_ascii=False), json.dumps(atom.source_message_ids), json.dumps(atom.timestamps),
            atom.valid_from, atom.valid_until, atom.ingested_at or atom.createdAt, atom.superseded_by, int(atom.is_ephemeral),
        ))

    def _expire(self, record_id: str, at: str, replacement: str | None, reason: str = "") -> bool:
        changed = self._conn.execute(
            """UPDATE l1_records SET valid_until=?,superseded_by=? WHERE id=?
               AND (valid_until IS NULL OR julianday(valid_until)>julianday(?))""",
            (at, replacement, record_id, at),
        ).rowcount
        if changed:
            row = self._conn.execute("SELECT * FROM l1_records WHERE id=?", (record_id,)).fetchone()
            historical = self._row(row)
            self._write_jsonl(historical, event={"action": "supersede" if replacement else "forget", "reason": reason})
        return bool(changed)

    def expire(self, record_id: str, *, reason: str = "") -> bool:
        with self._lock:
            if self._closed:
                return False
            with self._conn:
                return self._expire(record_id, utc_iso(), None, reason)

    def upsert(self, atom: Atom, *, replace_ids: Sequence[str] = (), relations: Sequence[tuple[str, str]] = (), reason: str = "") -> Atom:
        self._require_open()
        vector = self._embed_atom(atom)
        with self._lock:
            self._require_open()
            self._write_jsonl(atom)
            with self._conn:
                for old_id in replace_ids:
                    if old_id != atom.id:
                        self._expire(old_id, utc_iso(), atom.id, reason)
                self._index_atom(atom, vector, relations)
        return atom

    def _index_atom(self, atom: Atom, vector: list[float] | None,
                    relations: Sequence[tuple[str, str]] = ()) -> None:
        """Update all derived indexes inside the caller's locked transaction."""
        # REPLACE can change the rowid, so remove the previous vector first.
        self._delete_vector(atom.id)
        self._write_record(atom)
        memory_graph.associate(self._conn, atom, relations)
        fields = (_index_text(atom.content), atom.content, atom.id, atom.type,
                  atom.scene_name, atom.teamId, atom.userId, atom.agentId, atom.sessionId)
        for table in ("l1_fts", "l1_fts_trigram"):
            self._conn.execute(f"DELETE FROM {table} WHERE id=?", (atom.id,))
            self._conn.execute(
                f"INSERT INTO {table}(content,content_original,id,type,scene_name,team_id,user_id,agent_id,session_id) "
                "VALUES (?,?,?,?,?,?,?,?,?)", fields)
        if vector is not None:
            self._insert_vector(atom, vector)
        elif self._vec_table:
            self.needs_reindex = True

    def upsert_many(self, atoms: Sequence[Atom]) -> list[Atom]:
        """Append and index a batch, embedding all Atom texts in one call."""
        values = list(atoms)
        if not values:
            return []
        self._require_open()
        vectors_per_atom: list[list[float] | None] = [None] * len(values)
        if self.embedding is not None and self._sqlite_vec:
            try:
                vectors = self.embedding.embed_documents([self._atom_embedding_text(atom) for atom in values])
                if len(vectors) != len(values):
                    raise EmbeddingError("embedding batch length mismatch")
                self._sync_embedding_meta()
                if not self.embedding_meta or self._vec_table is None:
                    raise EmbeddingError("embedding index is unavailable")
                vectors_per_atom = [_normalize_embedding(vector, int(self.embedding_meta["dimensions"])) for vector in vectors]
            except Exception as exc:
                logger.warning("L1 batch embedding failed; retaining metadata/FTS (%s)", type(exc).__name__)
        with self._lock:
            self._require_open()
            self._write_jsonl_many(values)
            with self._conn:
                for atom, vector in zip(values, vectors_per_atom):
                    self._index_atom(atom, vector)
        return values

    def count_atoms(self, *, team_id: str, agent_id: str, user_id: str) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute(
                "SELECT COUNT(*) FROM l1_records WHERE team_id=? AND agent_id=? AND user_id=?",
                (team_id, agent_id, user_id),
            ).fetchone()
            return int(row[0]) if row else 0

    def count_expired_ephemeral(
        self,
        *,
        team_id: str,
        agent_id: str,
        user_id: str,
        task_id: str,
        cutoff_iso: str,
    ) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self._conn.execute(
                "SELECT COUNT(*) FROM l1_records "
                "WHERE team_id=? AND agent_id=? AND user_id=? AND task_id=? "
                "AND is_ephemeral=1 AND julianday(valid_until)<julianday(?)",
                (team_id, agent_id, user_id, task_id, cutoff_iso),
            ).fetchone()
            return int(row[0]) if row else 0

    def get(self, record_id: str) -> Atom | None:
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute("SELECT * FROM l1_records WHERE id=?", (record_id,)).fetchone()
            return self._row(row) if row else None

    def get_many(self, record_ids: Sequence[str]) -> list[Atom]:
        """Return current Atom rows for the requested IDs in stable ID order."""
        ids = sorted({str(record_id) for record_id in record_ids if record_id})
        if not ids:
            return []
        with self._lock:
            if self._closed:
                return []
            result: list[Atom] = []
            for start in range(0, len(ids), _SQLITE_IN_CHUNK):
                batch = ids[start : start + _SQLITE_IN_CHUNK]
                rows = self._conn.execute(
                    "SELECT * FROM l1_records WHERE id IN (%s) ORDER BY id"
                    % ",".join("?" for _ in batch),
                    batch,
                ).fetchall()
                result.extend(self._rows(rows))
            return result

    def list_after_cursor(
        self,
        *,
        updated_after: str = "",
        id_after: str = "",
        team_id: str = "",
        user_id: str = "",
        agent_id: str = "",
        limit: int = 5000,
    ) -> list[Atom]:
        """List scoped current Atoms after a stable ``(updatedAt, id)`` cursor."""
        clauses = ["1=1"]
        params: list[Any] = []
        if updated_after:
            clauses.append("(updated_time > ? OR (updated_time = ? AND id > ?))")
            params.extend((updated_after, updated_after, id_after))
        for column, value in (
            ("team_id", team_id),
            ("user_id", user_id),
            ("agent_id", agent_id),
        ):
            if value:
                clauses.append(f"{column}=?")
                params.append(value)
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                "SELECT * FROM l1_records WHERE "
                + " AND ".join(clauses)
                + " ORDER BY updated_time,id LIMIT ?",
                (*params, max(1, min(int(limit), 20_000))),
            ).fetchall()
            return self._rows(rows)

    def _load_entities_map(self, atom_ids: Sequence[str]) -> dict[str, list[str]]:
        """Batch-load entity mentions for a list of Atom IDs. Caller holds self._lock."""
        unique_ids = list(dict.fromkeys(str(aid) for aid in atom_ids if aid))
        if not unique_ids:
            return {}
        entities_by_id: dict[str, list[str]] = {}
        for start in range(0, len(unique_ids), _SQLITE_IN_CHUNK):
            chunk = unique_ids[start : start + _SQLITE_IN_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            for atom_id, entity in self._conn.execute(
                f"SELECT atom_id, entity FROM l1_entities "
                f"WHERE atom_id IN ({placeholders}) ORDER BY atom_id, entity",
                chunk,
            ):
                entities_by_id.setdefault(atom_id, []).append(entity)
        return entities_by_id

    def _rows(self, rows: Sequence[sqlite3.Row]) -> list[Atom]:
        """Batch-convert SQLite rows with a single grouped entity lookup."""
        if not rows:
            return []
        entities_map = self._load_entities_map([row["id"] for row in rows])
        return [self._row(row, entities=entities_map.get(row["id"], [])) for row in rows]

    def _row(self, row: sqlite3.Row, *, entities: list[str] | None = None) -> Atom:
        source_json, timestamps_json = row["source_message_ids_json"], row["timestamps_json"]
        source_ids = json.loads(source_json or "[]")
        timestamps = json.loads(timestamps_json) if timestamps_json is not None else [x for x in (row["timestamp_str"],) if x]
        if entities is None:
            entities = self._load_entities_map([row["id"]]).get(row["id"], [])
        return Atom(id=row["id"], entities=entities, content=row["content"], type=row["type"], priority=row["priority"], scene_name=row["scene_name"] or "",
                    source_message_ids=source_ids, metadata=json.loads(row["metadata_json"] or "{}"), timestamps=timestamps,
                    createdAt=row["created_time"], updatedAt=row["updated_time"], version=row["version"], sessionKey=row["session_key"] or "",
                    sessionId=row["session_id"] or "", taskId=row["task_id"] or "", teamId=row["team_id"] or "", userId=row["user_id"] or "", agentId=row["agent_id"] or "",
                    valid_from=row["valid_from"], valid_until=row["valid_until"],
                    ingested_at=row["ingested_at"] or row["created_time"],
                    superseded_by=row["superseded_by"], is_ephemeral=bool(row["is_ephemeral"]))

    def _search_fts(self, query: str, *, limit: int = 5, team_id: str = "", user_id: str = "", agent_id: str = "", session_id: str | None = "", task_id: str = "", types: Iterable[str] | None = None, exact_scope: bool = False, valid_at: str | None = None) -> list[Atom]:
        terms = _fts_terms(query)
        if not terms:
            return []
        indexed_terms = list(terms)
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in indexed_terms)
        clauses, params = ["l1_fts MATCH ?"], [match]
        for col, val in (("team_id", team_id), ("user_id", user_id), ("agent_id", agent_id), ("session_id", session_id), ("task_id", task_id)):
            if val or (exact_scope and val is not None):
                clauses.append(f"l1_records.{col}=?"); params.append(val)
        if types:
            vals = list(types); clauses.append("l1_records.type IN (%s)" % ",".join("?" for _ in vals)); params.extend(vals)
        if valid_at:
            clause, bounds = _validity_clause("l1_records", valid_at)
            clauses.append(clause)
            params.extend(bounds)
        has_cjk = any(any("\u3400" <= c <= "\u9fff" for c in term) for term in terms)
        short_cjk = has_cjk and any(len(term) < 3 for term in terms)
        if short_cjk:
            like_clauses = clauses[1:]
            like_params = params[1:]
            like_clauses.append("(" + " OR ".join("l1_records.content LIKE ?" for _ in terms) + ")")
            like_params.extend(f"%{term}%" for term in terms)
            rows = self._conn.execute(
                "SELECT l1_records.* FROM l1_records WHERE " + " AND ".join(like_clauses) +
                " ORDER BY updated_time DESC LIMIT ?",
                (*like_params, max(1, min(int(limit), 50))),
            ).fetchall()
        else:
            table = "l1_fts_trigram" if has_cjk else "l1_fts"
            clauses[0] = f"{table} MATCH ?"
            rows = self._conn.execute("SELECT l1_records.* FROM " + table + " JOIN l1_records ON l1_records.id=" + table + ".id WHERE " + " AND ".join(clauses) + " ORDER BY bm25(" + table + ") LIMIT ?", (*params, max(1, min(int(limit), 50)))).fetchall()
            if not rows and has_cjk:
                # Unicode fallback for natural-language CJK queries whose
                # characters are separated by words not represented in the
                # trigram index.  This remains a scoped SQLite query.
                like_clauses = clauses[1:]
                like_params = params[1:]
                like_clauses.append("(" + " OR ".join("l1_records.content LIKE ?" for _ in terms) + ")")
                like_params.extend(f"%{term}%" for term in terms)
                rows = self._conn.execute(
                    "SELECT l1_records.* FROM l1_records WHERE " + " AND ".join(like_clauses) +
                    " ORDER BY updated_time DESC LIMIT ?",
                    (*like_params, max(1, min(int(limit), 50))),
                ).fetchall()
        return self._rows(rows)

    def _search_vector(self, query: str, *, limit: int = 5, team_id: str = "", user_id: str = "", agent_id: str = "", session_id: str | None = "", task_id: str = "", types: Iterable[str] | None = None, exact_scope: bool = False, valid_at: str | None = None) -> list[tuple[Atom, float]]:
        """Return cosine-ranked Atom candidates from the active L1 vectors."""
        if self.embedding is None or self._sqlite_vec is None:
            return []
        try:
            query_vector = self.embedding.embed_query(query)
            with self._lock:
                if self._closed or not self._sync_embedding_meta():
                    return []
                dimensions = int(self.embedding_meta["dimensions"])
            query_vector = _normalize_embedding(query_vector, dimensions)
        except Exception as exc:
            logger.debug("L1 vector query unavailable (%s)", type(exc).__name__)
            return []
        requested = max(1, min(int(limit), 50))
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("r.team_id", team_id),
            ("r.user_id", user_id),
            ("r.agent_id", agent_id),
            ("r.session_id", session_id),
            ("r.task_id", task_id),
        ):
            if value or (exact_scope and value is not None):
                clauses.append(f"{column}=?")
                params.append(value)
        if types:
            values = list(types)
            clauses.append("r.type IN (%s)" % ",".join("?" for _ in values))
            params.extend(values)

        if valid_at:
            clause, bounds = _validity_clause("r", valid_at)
            clauses.append(clause)
            params.extend(bounds)

        # Constrain rowids inside the KNN query, not after ranking. Otherwise
        # another tenant can fill the candidate window even with no data leak.
        scope = (" AND rowid IN (SELECT r.rowid FROM l1_records r WHERE "
                 + " AND ".join(clauses) + ")") if clauses else ""
        sql = (
            "SELECT r.*,v.distance FROM ("
            f"SELECT rowid,distance FROM {self._vec_table} "
            "WHERE embedding MATCH ? AND k=?" + scope + " ORDER BY distance"
            ") v JOIN l1_records r ON r.rowid=v.rowid ORDER BY v.distance,r.id"
        )
        try:
            with self._lock:
                if self._closed:
                    return []
                rows = self._conn.execute(
                    sql, (self._sqlite_vec.serialize(query_vector), requested, *params),
                ).fetchall()
                return [(atom, 1.0 - float(row["distance"])) for atom, row in zip(self._rows(rows), rows)]
        except sqlite3.DatabaseError as exc:
            logger.debug("sqlite-vec L1 query failed; using FTS-only recall (%s)", type(exc).__name__)
        return []

    def duplicate_candidates(self, *, team_id: str, agent_id: str, user_id: str,
                             task_id: str) -> dict[str, Any]:
        """Compare at most 256 recent active indexed Atoms without embedding or writing."""
        with self._lock:
            if self._closed or not self._vec_table or not self._sqlite_vec:
                return {'status': 'vector_unavailable', 'pairs': [], 'scanned': 0, 'truncated': False}
            active, bounds = _validity_clause('r', utc_iso())
            try:
                rows = self._conn.execute(f'''
                    WITH candidates AS MATERIALIZED (
                        SELECT r.id, r.type, v.embedding FROM l1_records r
                        JOIN {self._vec_table} v ON v.rowid=r.rowid
                        WHERE r.team_id=? AND r.agent_id=? AND r.user_id=? AND r.task_id=?
                          AND r.superseded_by IS NULL AND {active}
                        ORDER BY r.updated_time DESC, r.id LIMIT 257
                    ), sample AS MATERIALIZED (SELECT * FROM candidates LIMIT 256),
                    scores AS MATERIALIZED (
                        SELECT a.id AS first, b.id AS second,
                               1.0-vec_distance_cosine(a.embedding,b.embedding) AS similarity
                        FROM sample a JOIN sample b ON a.id < b.id AND a.type=b.type
                    )
                    SELECT first,second,similarity,(SELECT count(*) FROM candidates) AS total
                    FROM scores WHERE similarity > 0.92
                    UNION ALL SELECT NULL,NULL,NULL,count(*) FROM candidates
                    ORDER BY similarity DESC,first,second LIMIT 101
                ''', (team_id, agent_id, user_id, task_id, *bounds)).fetchall()
            except sqlite3.DatabaseError:
                logger.debug('Offline duplicate candidate scan unavailable', exc_info=True)
                return {'status': 'vector_unavailable', 'pairs': [], 'scanned': 0, 'truncated': False}
            total = int(rows[0]['total'])
            pairs = [{'atom_ids': [row['first'], row['second']], 'similarity': row['similarity']}
                     for row in rows[:100] if row['first'] is not None]
            return {'status': 'review' if pairs else 'no_candidates', 'pairs': pairs,
                    'scanned': min(total, 256), 'truncated': total > 256 or rows[-1]['first'] is not None}

    def delete(self, record_id: str) -> bool:
        """Delete one current Atom and every derived index row."""
        with self._lock:
            if self._closed:
                return False
            with self._conn:
                exists = self._conn.execute(
                    "SELECT 1 FROM l1_records WHERE id=?", (record_id,)
                ).fetchone()
                if exists is None:
                    return False
                self._conn.execute("DELETE FROM l1_fts WHERE id=?", (record_id,))
                self._conn.execute("DELETE FROM l1_fts_trigram WHERE id=?", (record_id,))
                self._delete_vector(record_id)
                self._conn.execute("DELETE FROM l1_entities WHERE atom_id=?", (record_id,))
                self._conn.execute("DELETE FROM l1_edges WHERE src_id=? OR dst_id=?", (record_id, record_id))
                self._conn.execute("DELETE FROM l1_records WHERE id=?", (record_id,))
                return True

    def retrieval_limit(self, limit: int | None = None) -> int:
        return max(1, min(int(self.retrieval.get("top_k", 2) if limit is None else limit), 50))

    def search(self, query: str, *, limit: int | None = None, **scope: Any) -> list[Atom]:
        """Return matching Atoms without the internal scoring metadata."""
        return [atom for atom, _ in self.search_scored(query, limit=limit, **scope)]

    def search_scored(
        self, query: str, *, limit: int | None = None, mode: str | None = None,
        team_id: str = "", user_id: str = "", agent_id: str = "",
        session_id: str | None = "", task_id: str = "", types: Iterable[str] | None = None,
        exact_scope: bool = False, score_threshold: float | None = None,
        as_of: str | None = None, include_superseded: bool = False, multi_hop: bool = False,
    ) -> list[tuple[Atom, dict[str, Any]]]:
        """Fuse scoped candidates; a lexical hit is not gated by cosine score."""
        if self._closed or not query.strip():
            return []
        requested = self.retrieval_limit(limit)
        pool = max(requested, min(50, int(self.retrieval.get("candidate_k", 20))))
        mode = str(mode or self.retrieval.get("mode", "hybrid")).lower()
        threshold = float(self.retrieval.get("score_threshold", 0.5) if score_threshold is None else score_threshold)
        scope = dict(team_id=team_id, user_id=user_id, agent_id=agent_id, session_id=session_id,
                     task_id=task_id, types=tuple(types or ()), exact_scope=exact_scope,
                     valid_at=normalize_validity_time(as_of) if as_of else (None if include_superseded else utc_iso()))
        lexical = []
        if mode not in {"vector", "vector_only"}:
            with self._lock:
                if self._closed:
                    return []
                lexical = self._search_fts(query, limit=pool, **scope)
        # Don't hold the SQLite lock across a potentially remote embedding call.
        vector = [] if mode in {"fts", "lexical", "fts_only"} else self._search_vector(query, limit=pool, **scope)
        lexical_ranks = {atom.id: rank for rank, atom in enumerate(lexical, 1)}
        vector_scores = {atom.id: score for atom, score in vector}
        qualified = [atom for atom, score in vector if score >= threshold]
        vector_ranks = {atom.id: rank for rank, atom in enumerate(qualified, 1)}
        candidates = {atom.id: atom for atom in lexical}
        candidates.update((atom.id, atom) for atom in qualified)
        now = datetime.now(timezone.utc)
        scored = []
        for atom in candidates.values():
            lexical_rank = lexical_ranks.get(atom.id)
            vector_rank = vector_ranks.get(atom.id)
            vector_score = vector_scores.get(atom.id)
            rrf = 0.85 / (60 + lexical_rank) if lexical_rank is not None else 0.0
            if vector_rank is not None:
                rrf += 1.0 / (60 + vector_rank)
            freshness = 0.0
            try:
                updated = datetime.fromisoformat(atom.updatedAt.replace("Z", "+00:00"))
                if updated.tzinfo is None:
                    updated = updated.replace(tzinfo=timezone.utc)
                age_days = max(0.0, (now - updated).total_seconds() / 86400)
                half_life = 180 if atom.type in {"instruction", "persona"} else 30
                freshness = 2 ** (-age_days / half_life)
            except ValueError:
                pass
            priority = 1.0 if atom.priority == -1 else max(0, min(100, atom.priority)) / 100
            final = rrf * (1 + 0.06 * freshness + 0.06 * priority)
            scored.append((atom, {"lexical_rank": lexical_rank, "vector_score": vector_score,
                                  "final_score": final}))
        ranked = sorted(scored, key=lambda hit: (-hit[1]["final_score"], hit[0].id))[:requested]
        if not multi_hop or not ranked or requested < 2:
            return ranked
        valid_at = scope["valid_at"] or utc_iso()
        seed_scopes = {(a.teamId, a.userId, a.agentId, a.taskId) for a, _ in ranked}

        def allowed(row):
            if (row["team_id"], row["user_id"], row["agent_id"], row["task_id"]) not in seed_scopes:
                return None
            if (session_id or (exact_scope and session_id is not None)) and row["session_id"] != session_id:
                return None
            if scope["types"] and row["type"] not in scope["types"]:
                return None
            atom = self._row(row, entities=[])
            return atom if scope["valid_at"] is None or atom.active_at(valid_at) else None

        with self._lock:
            if self._closed:
                return ranked
            expanded = memory_graph.expand(self._conn, {a.id: a for a, _ in ranked}, allowed, valid_at)
            if expanded:
                atom, score = expanded[0]
                atom.entities = self._load_entities_map([atom.id]).get(atom.id, [])
                return [*ranked[:requested - 1], (atom, {"graph_score": score, "final_score": score})]
        return ranked

    def atomic_update(self, record_id: str, patch: Mapping[str, Any], *, mode: str = "chat") -> Atom:
        """Update a current record while retaining its id and createdAt."""
        self._require_open()
        current = self.get(record_id)
        if current is None:
            raise KeyError(record_id)
        value = current.as_dict(); value.update(dict(patch)); value["id"] = record_id
        value["version"] = current.version + 1; value["createdAt"] = current.createdAt
        # A replacement version is evidenced only by the newly supplied
        # messages, while temporal coverage remains the union of old and new
        # timestamps.  The historical JSONL rows retain the old evidence.
        if "timestamps" in patch:
            value["timestamps"] = sorted(set(current.timestamps) | set(patch.get("timestamps") or []))
        value["source_message_ids"] = list(patch.get("source_message_ids", []))
        atom = Atom.from_mapping(value, mode=mode, new_id=False)
        vector = self._embed_atom(atom)
        with self._lock:
            self._require_open()
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if self.get(record_id) != current:
                    raise RuntimeError("Atom changed during atomic_update")
                self._write_jsonl(atom)
                self._index_atom(atom, vector)
        return atom

    def find_equivalent(self, atom: Atom) -> Atom | None:
        """Find the current scoped row used to make background mirroring idempotent."""
        with self._lock:
            if self._closed:
                return None
            row = self._conn.execute(
                "SELECT * FROM l1_records WHERE content=? AND type=? AND team_id=? AND agent_id=? AND user_id=? LIMIT 1",
                (atom.content, atom.type, atom.teamId, atom.agentId, atom.userId),
            ).fetchone()
            return self._row(row) if row else None

    def list_updated(self, *, updated_after: str = "", session_id: str = "", team_id: str = "", user_id: str = "", agent_id: str = "", limit: int = 100) -> list[Atom]:
        clauses, params = ["1=1"], []
        for col, val in (("updated_time", updated_after), ("session_id", session_id), ("team_id", team_id), ("user_id", user_id), ("agent_id", agent_id)):
            if val:
                clauses.append(f"{col} > ?" if col == "updated_time" else f"{col} = ?"); params.append(val)
        clause, bounds = _validity_clause("l1_records", utc_iso())
        clauses.append(clause)
        params.extend(bounds)
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute("SELECT * FROM l1_records WHERE " + " AND ".join(clauses) + " ORDER BY updated_time,id LIMIT ?", (*params, max(1, int(limit)))).fetchall()
            return self._rows(rows)

    def validate_source_ids(self, source_ids: Sequence[int], *, messages: Sequence[Mapping[str, Any]], session_id: str = "", team_id: str = "", user_id: str = "", agent_id: str = "", task_id: str = "") -> bool:
        """Validate evidence IDs against the current L0 batch and isolation."""
        def _get(row: Mapping[str, Any], *names: str) -> Any:
            for name in names:
                if name in row and row[name] not in (None, ""):
                    return row[name]
            return None
        by_id = {int(_get(m, "id", "message_id")): m for m in messages if _get(m, "id", "message_id") is not None}
        for mid in source_ids:
            row = by_id.get(int(mid))
            if row is None:
                return False
            fields = (("session_id", ("session_id", "sessionId"), session_id), ("team_id", ("team_id", "teamId"), team_id),
                      ("user_id", ("user_id", "userId"), user_id), ("agent_id", ("agent_id", "agentId"), agent_id),
                      ("task_id", ("task_id", "taskId"), task_id))
            for _key, names, expected in fields:
                if expected and _get(row, *names) not in (None, "", expected):
                    return False
        return bool(source_ids)


def normalize_scene_filename(name: str, existing: Iterable[str] = ()) -> str:
    base = _SAFE_FILENAME.sub("-", str(name or "scene").strip()).strip("-.") or "scene"
    base = re.sub(r"-+", "-", base).lower()
    if not base.endswith(".md"):
        base += ".md"
    used = set(existing)
    if base not in used:
        return base
    stem = base[:-3]
    n = 2
    while f"{stem}-{n}.md" in used:
        n += 1
    return f"{stem}-{n}.md"


@dataclass(slots=True)
class SceneIndexEntry:
    filename: str
    summary: str
    heat: int
    created: str
    updated: str

    def as_dict(self) -> dict[str, Any]:
        return {"filename": self.filename, "summary": self.summary, "heat": self.heat, "created": self.created, "updated": self.updated}


def _atomic_write_text(path: Path, text: str) -> None:
    """Write text to a unique temp file in the same directory and atomically replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_path = stream.name
            stream.write(text)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class ScenarioStore:
    """Scope-isolated L2 Markdown scenes and navigation index."""

    def __init__(self, root: str | Path | None = None, *, scope: str = "global", max_scenes: int = 15, prompt_mode: str = "chat", candidate_fulltext_k: int = 3, embedding=None):
        self.root = Path(root or get_hermes_home())
        self.scope = scope
        self.candidate_fulltext_k = max(0, min(15, int(candidate_fulltext_k)))
        self.max_scenes = max(1, int(max_scenes))
        self.prompt_mode = "code" if str(prompt_mode).lower() == "code" else "chat"
        base = self.root if scope == "global" else self.root / "profiles" / _safe_scope(scope)
        self.base = base; self.scene_dir = base / "scene_blocks"; self.meta_dir = base / ".metadata"
        self.scene_dir.mkdir(parents=True, exist_ok=True); self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir = self.scene_dir / "archive"
        self.index_path = self.meta_dir / "scene_index.json"
        self._lock = threading.RLock()
        self._embedding = embedding
        self._summary_index = None
        self._archive_cache = {}
        self._closed = False

    def _parse_meta(self, path: Path) -> SceneIndexEntry | None:
        return self._parse_meta_text(path.name, path.read_text(encoding="utf-8"))

    @staticmethod
    def _parse_meta_text(filename: str, text: str) -> SceneIndexEntry | None:
        match = re.search(r"-----META-START-----\s*created:\s*(.*?)\s*updated:\s*(.*?)\s*summary:\s*(.*?)\s*heat:\s*(-?\d+)\s*(?:revision: [0-9a-f]+\s*)?-----META-END-----", text, re.S)
        if not match: return None
        return SceneIndexEntry(filename, match.group(3).strip(), int(match.group(4)), match.group(1).strip(), match.group(2).strip())

    def _scan_scenes(self) -> list[SceneIndexEntry]:
        entries = []
        for path in sorted(self.scene_dir.glob("*.md")):
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8")
                item = self._parse_meta_text(path.name, text)
                if item and "[DELETED]" not in text:
                    entries.append(item)
            except (OSError, UnicodeError):
                logger.warning("Could not index scene %s", path, exc_info=True)
        entries.sort(key=lambda x: (-x.heat, x.updated, x.filename))
        return entries

    def rebuild_index(self) -> list[SceneIndexEntry]:
        with self._lock:
            entries = self._scan_scenes()
            _atomic_write_text(
                self.index_path,
                json.dumps([x.as_dict() for x in entries], ensure_ascii=False, indent=2),
            )
            return entries

    def index(self) -> list[SceneIndexEntry]:
        with self._lock:
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                return [
                    SceneIndexEntry(
                        str(x["filename"]),
                        str(x.get("summary", "")),
                        int(x.get("heat", 0)),
                        str(x.get("created", "")),
                        str(x.get("updated", "")),
                    )
                    for x in data
                ]
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                return self.rebuild_index()

    def navigation(self, *, absolute: bool = False) -> str:
        rows = self.index(); prefix = str(self.scene_dir) + "/" if absolute else "scene_blocks/"
        return "\n".join(f"- {prefix}{x.filename} | heat={x.heat} | updated={x.updated} | {x.summary}" for x in rows)

    def read(self, filename: str) -> str:
        raw = str(filename or "")
        candidate = Path(raw)
        if candidate.is_absolute() or candidate.name != raw or candidate.suffix.lower() != ".md":
            raise ValueError("invalid scene filename")
        path = self.scene_dir / candidate
        return path.read_text(encoding="utf-8")

    def archived(self) -> list[SceneIndexEntry]:
        import stat

        with self._lock:
            entries = {}
            if not self.archive_dir.is_symlink():
                for path in sorted(self.archive_dir.glob("*.md")):
                    try:
                        info = path.lstat()
                        if not stat.S_ISREG(info.st_mode):
                            continue
                        key = (info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)
                        cached = self._archive_cache.get(path)
                        if cached and cached[0] == key:
                            entries[path] = cached
                            continue
                        entry = self._parse_meta(path)
                        if entry is not None:
                            entry.filename = "archive/" + entry.filename
                            entries[path] = key, entry
                    except (OSError, UnicodeError):
                        continue
            self._archive_cache = entries
            return [entry for _, entry in entries.values()]

    def search_summaries(self, query: str, *, limit: int = 3,
                         allowed: Callable[[SceneIndexEntry], bool] | None = None) -> list[SceneIndexEntry]:
        from kylinmemory.pipeline.scene_search import SceneSearchIndex

        terms = _fts_terms(query)
        if limit <= 0 or not terms:
            return []
        with self._lock:
            if self._closed:
                return []
            entries = {e.filename: e for e in [*self.index(), *self.archived()]}
            if self._summary_index is None:
                self._summary_index = SceneSearchIndex(self._embedding)
            index = self._summary_index
        eligible = {name for name, e in entries.items() if allowed is None or allowed(e)}
        texts = {name: f"{Path(name).stem} {e.summary}" for name, e in entries.items()}
        match = " OR ".join('"' + t + '"' for t in terms if len(t) >= 3)
        selected = index.lexical(texts, eligible, match)
        short = [t.casefold() for t in terms if len(t) < 3]
        for term in terms:
            if re.fullmatch(r"[\u3400-\u9fff]+", term):
                short.extend(term[i:i+2] for i in range(min(len(term)-1, 64)))
        if short:
            present = set(selected)
            selected.extend(name for name, text in texts.items() if name in eligible - present
                            and any(t in text.casefold() for t in short))
        semantic = index.vector(query, {name: texts[name] for name in eligible}, limit)
        if semantic:
            scores = {}
            for ranking in (selected, semantic):
                for rank, name in enumerate(ranking, 1):
                    scores[name] = scores.get(name, 0) + 1 / (60 + rank)
            selected = sorted(scores, key=lambda name: (-scores[name], name))
        return [entries[name] for name in selected[:limit]]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._summary_index is not None:
                self._summary_index.close()
                self._summary_index = None

    def read_listed(self, filename: str) -> str:
        if not isinstance(filename, str) or "\\" in filename:
            raise ValueError("invalid scene filename")
        parts = filename.split("/")
        warm = len(parts) == 2 and parts[0] == "archive"
        if (len(parts) != 1 and not warm) or not parts[-1].endswith(".md"):
            raise ValueError("invalid scene filename")
        directory = self.archive_dir if warm else self.scene_dir
        with self._lock:
            if any(path.is_symlink() for path in (directory, *directory.parents)):
                raise ValueError("invalid scene directory")
            if filename not in {entry.filename for entry in (self.archived() if warm else self.index())}:
                raise ValueError("scene not listed")
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            import stat
            with os.fdopen(os.open(directory / parts[-1], flags), "r", encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("invalid scene file")
                return stream.read()

    def _archive(self, filename: str, *, rebuild: bool = True) -> None:
        self.archive_dir.mkdir(exist_ok=True)
        if self.archive_dir.is_symlink():
            raise ValueError("invalid scene archive")
        destination = self.archive_dir / filename
        if destination.exists() or destination.is_symlink():
            raise ValueError("scene archive already contains this filename")
        (self.scene_dir / filename).replace(destination)
        if rebuild:
            self.rebuild_index()

    def write(self, filename: str, body: str, *, rebuild: bool = True) -> str:
        with self._lock:
            raw = str(filename or "")
            candidate = Path(raw)
            if candidate.is_absolute() or candidate.name != raw:
                raise ValueError("invalid scene filename")
            filename = candidate.name
            # apply_action has already resolved name collisions against its snapshot.
            existing = {x.filename for x in self.index()} if rebuild else set()
            # A MemoryCore-style soft delete must overwrite the original
            # physical file even though rebuild_index intentionally removes
            # deleted entries from the active index.
            soft_delete = str(body).strip() == "[DELETED]" and (self.scene_dir / filename).exists()
            if filename not in existing and not soft_delete and (rebuild or not (self.scene_dir / filename).is_file()):
                filename = normalize_scene_filename(filename, existing)
            path = self.scene_dir / filename
            _atomic_write_text(path, str(body))
            if rebuild:
                self.rebuild_index()
            return filename

    @staticmethod
    def _eviction_candidate(entries: Sequence[SceneIndexEntry]) -> SceneIndexEntry | None:
        """Return the coldest, least recently active scene.

        ``heat`` is the existing activity/access-frequency proxy and ``updated``
        is the only persisted recency signal in legacy scene metadata.  Keep
        the policy deterministic so capacity pressure cannot cause arbitrary
        scene deletion.
        """
        if not entries:
            return None
        return min(entries, key=lambda entry: (int(entry.heat), entry.updated, entry.filename))

    @staticmethod
    def _scene_document(*, created: str, updated: str, summary: str,
                        heat: int, body: str) -> str:
        clean_body = str(body or "").strip()
        if not clean_body or clean_body == "[DELETED]":
            raise ValueError("scene body is empty")
        if "-----META-START-----" in clean_body:
            if "-----META-END-----" not in clean_body:
                raise ValueError("invalid scene metadata")
            clean_body = clean_body.split("-----META-END-----", 1)[1].strip()
        return (
            "-----META-START-----\n"
            f"created: {created}\n"
            f"updated: {updated}\n"
            f"summary: {sanitize_l0_text(summary)[:240]}\n"
            f"heat: {int(heat)}\n"
            f"revision: {secrets.token_hex(16)}\n"
            "-----META-END-----\n\n"
            f"{clean_body}"
        )

    def apply_action(
        self,
        atoms: Sequence[Atom],
        *,
        action: str,
        scene_name: str,
        target_files: Sequence[str] = (),
        delete_files: Sequence[str] = (),
        summary: str = "",
        body: str | None = None,
    ) -> dict[str, Any]:
        """Apply the text-host equivalent of MemoryCore's L2 file tools.

        The LLM proposes CREATE/UPDATE/MERGE and the store performs the
        corresponding bounded file operations.  The caller owns snapshot
        restore, so any exception is a failed L2 job with an unchanged cursor.
        """
        if not atoms:
            return {"skipped": True, "changed": [], "latestCursor": ""}
        action = str(action or "update").strip().lower()
        if action not in {"create", "update", "merge"}:
            raise ValueError("invalid scene action")
        with self._lock:
            entries = self.index() if self.index_path.exists() else self._scan_scenes()
            by_name = {entry.filename: entry for entry in entries}
            targets = list(dict.fromkeys(str(x) for x in target_files if str(x)))
            deletes = list(dict.fromkeys(str(x) for x in delete_files if str(x)))
            warm = {e.filename: e for e in self.archived()}
            if any(name not in by_name and (action != "update" or name not in warm) for name in [*targets, *deletes]):
                raise ValueError("unknown scene target")
            if action != "merge" and deletes:
                raise ValueError("only merge may delete scene files")
            if action == "merge" and set(deletes) - set(targets):
                raise ValueError("merge may only delete target files")
            now = _scene_iso()
            clean_summary = summary or scene_name

            if action == "create":
                if targets:
                    return {"skipped": True, "reason": "scene_limit", "changed": [],
                            "latestCursor": max(x.updatedAt for x in atoms)}
                evicted: list[str] = []
                # Evict exactly one cold scene only when the current set is
                # already full.  Reaching the limit after creation is valid.
                if len(entries) >= self.max_scenes:
                    victim = self._eviction_candidate(entries)
                    if victim is None:
                        return {"skipped": True, "reason": "scene_limit", "changed": [],
                                "latestCursor": max(x.updatedAt for x in atoms)}
                    self._archive(victim.filename, rebuild=False)
                    evicted.append(victim.filename)
                    by_name.pop(victim.filename)
                    warm[f"archive/{victim.filename}"] = victim
                filename = normalize_scene_filename(scene_name, {*by_name, *(Path(name).name for name in warm)})
                document = self._scene_document(
                    created=now, updated=now, summary=clean_summary, heat=1,
                    body=str(body or ""),
                )
                written = self.write(filename, document, rebuild=False)
                changed = [*evicted, written]

            elif action == "update":
                if len(targets) != 1:
                    raise ValueError("update requires exactly one target")
                target = targets[0]
                prior = warm.get(target) or by_name[target]
                if target in warm:
                    evicted = []
                    if len(entries) >= self.max_scenes:
                        victim = self._eviction_candidate(entries)
                        self._archive(victim.filename, rebuild=False)
                        evicted.append(victim.filename)
                    name = Path(target).name
                    document = self._scene_document(created=prior.created, updated=now,
                                                    summary=clean_summary, heat=prior.heat + 1,
                                                    body=str(body or ""))
                    written = self.write(name, document, rebuild=False)
                    changed = [*evicted, written]
                    (self.scene_dir / target).unlink()
                    return {"skipped": False, "changed": changed,
                            "written_scene": written, "prior_scenes": targets,
                            "latestCursor": max(x.updatedAt for x in atoms),
                            "sceneIndex": [x.as_dict() for x in self.rebuild_index()]}
                # An UPDATE may also change the scene's semantic name when the
                # same ongoing activity has moved to a new object/goal (for
                # example, 深圳求职 -> 成都求职).  Exclude the target itself from
                # collision detection so an unchanged name remains stable.
                filename = normalize_scene_filename(
                    scene_name or Path(target).stem,
                    (set(by_name) - {target}) | {Path(name).name for name in warm},
                )
                document = self._scene_document(
                    created=prior.created, updated=now, summary=clean_summary,
                    heat=prior.heat + 1, body=str(body or ""),
                )
                if filename == target:
                    written = self.write(target, document, rebuild=False)
                    changed = [written]
                else:
                    written = self.write(filename, document, rebuild=False)
                    self.write(target, "[DELETED]", rebuild=False)
                    changed = [target, written]

            else:  # merge
                if len(targets) < 2:
                    raise ValueError("merge requires at least two targets")
                filename = normalize_scene_filename(scene_name, {*by_name, *(Path(name).name for name in warm)})
                heat = sum(by_name[name].heat for name in targets) + 1
                document = self._scene_document(
                    created=now, updated=now, summary=clean_summary, heat=heat,
                    body=str(body or ""),
                )
                written = self.write(filename, document, rebuild=False)
                changed = [written]
                for old in dict.fromkeys([*targets, *deletes]):
                    if old == changed[0] or old not in by_name:
                        continue
                    self.write(old, "[DELETED]", rebuild=False)

            # SceneExtractor removes soft-deleted/META-only artifacts before
            # rebuilding scene_index.json.  Do the same after the proposed
            # action has completed successfully.
            for path in list(self.scene_dir.glob("*.md")):
                try:
                    text = path.read_text(encoding="utf-8")
                    if not text.strip() or text.strip() == "[DELETED]":
                        path.unlink()
                except OSError:
                    raise
            final_index = self.rebuild_index()
            if len(final_index) > self.max_scenes:
                return {"skipped": True, "reason": "scene_limit", "changed": [],
                        "latestCursor": max(x.updatedAt for x in atoms)}
            return {
                "skipped": False,
                "changed": changed,
                "written_scene": written,
                "prior_scenes": targets,
                "latestCursor": max(x.updatedAt for x in atoms),
                "sceneIndex": [x.as_dict() for x in final_index],
            }

    def consolidate(self, atoms: Sequence[Atom], *, scene_name: str, summary: str = "", body: str | None = None) -> dict[str, Any]:
        if not atoms: return {"skipped": True, "changed": [], "latestCursor": ""}
        with self._lock:
            entries = self.index(); by_name = {x.filename: x for x in entries}
            target = next((x.filename for x in entries if x.filename.rsplit(".", 1)[0].casefold() == scene_name.casefold()), None)
            evicted: list[str] = []
            if target is None:
                if len(entries) >= self.max_scenes:
                    victim = self._eviction_candidate(entries)
                    if victim is None:
                        return {"skipped": True, "reason": "scene_limit", "changed": [], "latestCursor": max(x.updatedAt for x in atoms)}
                    self._archive(victim.filename)
                    evicted.append(victim.filename)
                    entries = self.index(); by_name = {x.filename: x for x in entries}
                target = normalize_scene_filename(scene_name, {*by_name, *(Path(e.filename).name for e in self.archived())})
            now = _scene_iso(); old = self.scene_dir / target
            if body is None:
                prior = old.read_text(encoding="utf-8") if old.exists() else ""
                facts = "\n".join(f"- {a.content}" for a in atoms)
                if prior:
                    # Deterministic mode is used only when L2 intentionally has
                    # no model consolidator.  It must still consume every new
                    # Atom; retaining the old body verbatim would advance the
                    # cursor while silently dropping the new evidence.
                    prior_body = prior.split("-----META-END-----", 1)[-1].strip()
                    existing_facts = {
                        line.strip()[2:].strip()
                        for line in prior_body.splitlines()
                        if line.strip().startswith("- ")
                    }
                    additions = [
                        f"- {a.content}" for a in atoms
                        if a.content not in existing_facts
                    ]
                    body = prior_body
                    if additions:
                        heading = "## 演变轨迹" if self.prompt_mode != "code" else "## 关键事实依据"
                        if heading in body:
                            body = body.rstrip() + "\n" + "\n".join(additions)
                        else:
                            body = body.rstrip() + f"\n\n{heading}\n" + "\n".join(additions)
                elif self.prompt_mode == "code":
                    body = f"## 任务场景\n{sanitize_l0_text(scene_name)}\n\n## 适用条件\n{sanitize_l0_text(summary or scene_name)}\n\n## 核心 SOP\n{facts}\n\n## 判断逻辑\n基于已持久化 Atom 逐项核验，必要时回溯 L0 证据。\n\n## 关键事实依据\n{facts}"
                else:
                    narrative = "；".join(sanitize_l0_text(a.content) for a in atoms)
                    body = (
                        f"## 用户基础信息\n{sanitize_l0_text(summary or scene_name)}\n\n"
                        f"## 用户核心特征\n{narrative[:100]}\n\n"
                        f"## 用户偏好\n{narrative[:240]}\n\n"
                        f"## 隐性信号\n基于已持久化 Atom，未作额外推断。\n\n"
                        f"## 核心叙事\n{narrative[:400]}\n\n"
                        f"## 演变轨迹\n{facts}\n\n"
                        f"## 待确认/矛盾点\n无。"
                    )
            prior_scenes = [target] if target in by_name else []
            created = by_name[target].created if target in by_name else now
            heat = (by_name[target].heat + 1) if target in by_name else 1
            meta = f"-----META-START-----\ncreated: {created}\nupdated: {now}\nsummary: {sanitize_l0_text(summary or scene_name)[:240]}\nheat: {heat}\nrevision: {secrets.token_hex(16)}\n-----META-END-----\n\n"
            # MemoryCore does not impose the historical 1500-character local
            # truncation.  Preserve the complete scene document; prompt-time
            # consumers already apply their own context budgets.
            written = self.write(target, meta + body)
            return {"skipped": False, "changed": [*evicted, written],
                    "written_scene": written, "prior_scenes": prior_scenes, "latestCursor": max(x.updatedAt for x in atoms), "sceneIndex": [x.as_dict() for x in self.index()]}


__all__ = [
    "Atom", "AtomStore", "ScenarioStore", "SceneIndexEntry",
    "EmbeddingError", "OpenAICompatibleEmbedding", "create_atom_embedding",
    "normalize_scope", "normalize_scene_filename", "sanitize_l0_text",
    "should_extract_l1", "new_atom_id", "CHAT_TYPES", "CODE_TYPES",
]
