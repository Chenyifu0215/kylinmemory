"""Scoped Markdown scenes, navigation and archiving."""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

from kylinmemory.atom.models import Atom
from kylinmemory.atom.preprocessing import sanitize_l0_text
from kylinmemory.retrieval.tokenizer import query_terms, build_fts_match
from kylinmemory.common.clock import now as _hermes_now
from kylinmemory.common.config import get_hermes_home
from kylinmemory.common.files import atomic_write_text
from kylinmemory.common.scope import safe_scope
from kylinmemory.scene.models import SceneIndexEntry, normalize_scene_filename

logger = logging.getLogger(__name__)


def _scene_iso() -> str:
    """Return an aware L2 metadata timestamp in the user's wall-clock zone."""
    return _hermes_now().isoformat()


class ScenarioStore:
    """Scope-isolated L2 Markdown scenes and navigation index."""

    def __init__(self, root: str | Path | None = None, *, scope: str = "global", max_scenes: int = 15, prompt_mode: str = "chat", candidate_fulltext_k: int = 3, embedding=None):
        self.root = Path(root or get_hermes_home())
        self.scope = scope
        self.candidate_fulltext_k = max(0, min(15, int(candidate_fulltext_k)))
        self.max_scenes = max(1, int(max_scenes))
        self.prompt_mode = "code" if str(prompt_mode).lower() == "code" else "chat"
        base = self.root if scope == "global" else self.root / "profiles" / safe_scope(scope)
        self.base = base; self.scene_dir = base / "scene_blocks"; self.meta_dir = base / ".metadata"
        self.scene_dir.mkdir(parents=True, exist_ok=True); self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir = self.scene_dir / "archive"
        self.index_path = self.meta_dir / "scene_index.json"
        self._lock = threading.RLock()
        self._summary_index = None
        self._listing = threading.local()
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
            atomic_write_text(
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

    def navigation(self, *, absolute: bool = False, max_entries: int | None = None) -> str:
        rows = self.index()
        total = len(rows)
        if max_entries and 0 < max_entries < total:
            rows = sorted(rows, key=lambda row: (row.heat, row.updated), reverse=True)[:max_entries]
        prefix = str(self.scene_dir) + "/" if absolute else "scene_blocks/"
        lines = [f"- {prefix}{x.filename} | heat={x.heat} | updated={x.updated} | {x.summary}" for x in rows]
        if total > len(rows):
            lines.append(f"另有 {total - len(rows)} 个低频场景已省略，可用 memory_search 或 memory_read_scene 查阅。")
        return "\n".join(lines)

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
        from kylinmemory.scene.search import SceneSearchIndex

        terms = query_terms(query)
        if limit <= 0 or not terms:
            return []
        with self._lock:
            if self._closed:
                return []
            entries = {e.filename: e for e in [*self.index(), *self.archived()]}
            if self._summary_index is None:
                self._summary_index = SceneSearchIndex()
            texts = {key: f"{Path(key).stem} {e.summary}" for key, e in entries.items()}
            ranked = self._summary_index.lexical(texts, None, build_fts_match(terms))
        # Keep directory membership local to this call. Always recheck the
        # actual file, its digest and the sources before returning a match.
        previous = getattr(self._listing, 'names', None)
        self._listing.names = entries.keys()
        try:
            result = []
            for name in ranked:
                entry = entries[name]
                if allowed is None or allowed(entry):
                    result.append(entry)
                    if len(result) >= limit:
                        break
            return result
        finally:
            self._listing.names = previous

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
            names = getattr(self._listing, 'names', None)
            if names is None:
                names = {entry.filename for entry in (self.archived() if warm else self.index())}
            if filename not in names:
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
            atomic_write_text(path, str(body))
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
