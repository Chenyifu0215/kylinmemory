"""Persist cursors, scheduler state and generation logs."""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
from pathlib import Path
from typing import Mapping, Sequence

from kylinmemory.common.files import atomic_write_text

logger = logging.getLogger(__name__)


class CheckpointMixin:
    """Persist cursors, scheduler state and generation logs."""

    def _scope_meta(self, scope: str) -> Path:
        store = self.scene_store(team_id=scope.split("|", 1)[0].removeprefix("team:"),
                                 agent_id=scope.split("|agent:", 1)[-1] if "|agent:" in scope else "default")
        return store.meta_dir

    def _checkpoint_path(self, scope: str) -> Path:
        return self._scope_meta(scope) / "checkpoint.json"

    def _load_cursor(self, key: str) -> str:
        path = self._checkpoint_path(key.split("|session:", 1)[0])
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return str(data.get("scopes", {}).get(key, {}).get("last_extraction_updated_time", ""))
        except Exception:
            return ""

    def _scheduler_file(self, key: int | str) -> Path:
        if isinstance(key, int):
            return self._scheduler_dir / f"{key}.json"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._scheduler_dir / f"{digest}.json"

    def _load_scheduler_state(self, key: int | str) -> None:
        try:
            payload = json.loads(self._scheduler_file(key).read_text(encoding="utf-8"))
            if not isinstance(payload, Mapping):
                return
            if payload.get("session_ref") != key:
                return
            raw = payload.get("state")
            if not isinstance(raw, Mapping):
                return
            state = self._new_scheduler_state()
            for field in state:
                if field in raw and field != "buffer":
                    state[field] = raw[field]
            if not self.l1_warmup:
                # A checkpoint created before the small-window fix may still
                # contain warmup_threshold=1. Do not let stale scheduler state
                # split a newly configured two-conversation batch after a
                # restart.
                state["warmup_threshold"] = 0
            state["buffer"] = [dict(item) for item in (raw.get("buffer") or []) if isinstance(item, Mapping)]
            self._scheduler_state[key] = state
        except (OSError, ValueError, TypeError):
            return

    def _persist_scheduler_state(self, session_ref: int | str | None = None) -> None:
        with self._scheduler_guard:
            keys = self._scheduler_state if session_ref is None else (session_ref,)
            for key in keys:
                state = self._scheduler_state.get(key, {})
                path = self._scheduler_file(key)
                active = bool(
                    state.get("buffer")
                    or state.get("conversation_count")
                    or state.get("last_l1_cursor")
                    or state.get("l1_backlog_pending")
                    or state.get("l2_pending")
                    or state.get("l2_fire_at")
                )
                try:
                    if not active:
                        path.unlink(missing_ok=True)
                        continue
                    payload = {
                        "schema_version": 1,
                        "session_ref": key,
                        "state": {
                            **{k: v for k, v in state.items() if k != "context"},
                            "context": dict(state.get("context") or {}),
                        },
                    }
                    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))
                except (OSError, TypeError, ValueError):
                    logger.warning("memory pipeline scheduler checkpoint write failed", exc_info=True)

    def _save_cursor(self, key: str, cursor: str) -> None:
        scope = key.split("|session:", 1)[0]
        path = self._checkpoint_path(scope)
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except Exception:
            data = {}
        data.setdefault("schema_version", 1)
        data.setdefault("scopes", {})
        data["scopes"].setdefault(key, {})["last_extraction_updated_time"] = cursor
        atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))

    def _generation_log(self, layer: str, input_refs: Sequence[str], output_refs: Sequence[str], *, scope: str, scene_digest: str = "", source_digest: str = "") -> None:
        try:
            now = time.time()
            stamp = time.strftime("%Y-%m-%d/hour=%H", time.gmtime(now))
            root = self.atoms.root / "memory-generation-logs" / "v1" / f"layer={layer}" / f"date={stamp.split('/')[0]}" / stamp.split('/')[1]
            root.mkdir(parents=True, exist_ok=True)
            log_id = secrets.token_hex(8)
            path = root / f"{int(now * 1000)}__mid={len(input_refs)}__lid={log_id}.json"
            payload = {"generation_id": log_id, "layer": layer, "scope": scope,
                       "input_refs": list(input_refs), "output_refs": list(output_refs),
                       "scene_digest": scene_digest, "created_at": now}
            if source_digest:
                payload["source_digest"] = source_digest
            text = json.dumps(payload, ensure_ascii=False, indent=2)
            if layer == "l2":
                with self._provenance_lock:
                    atomic_write_text(path, text)
                    self._provenance.record(path, payload, text)
            else:
                atomic_write_text(path, text)
        except Exception:
            if layer == "l2" and source_digest:
                raise
            logger.warning("memory generation log write failed", exc_info=True)
