"""Session lifecycle, titles and lineage."""
import json
import re
import time
from typing import Any, Dict, List, Optional

from kylinmemory.common.scope import ensure_scope


class SessionMixin:
    def bind_scope(self, team_id, user_id, agent_id, task_id=""):
        with self._lock:
            self._scope = (team_id or "default", user_id or "default", agent_id or "default", task_id or "")

    @staticmethod
    def _ensure_ref(conn, scope, session_id, source="unknown", model=None, model_config=None,
                    system_prompt=None, parent_session_id=None):
        scope_id = ensure_scope(conn, scope)
        row = conn.execute("SELECT id FROM sessions WHERE scope_id=? AND session_id=?",
                           (scope_id, session_id)).fetchone()
        if row:
            return row[0]
        return conn.execute("""
            INSERT INTO sessions(scope_id,session_id,source,started_at,model,model_config,
                                 system_prompt,parent_session_id) VALUES(?,?,?,?,?,?,?,?)
        """, (scope_id, session_id, source, time.time(), model,
              json.dumps(model_config) if model_config is not None else None,
              system_prompt, parent_session_id)).lastrowid

    def session_ref(self, session_id, scope=None):
        scope = scope or self._scope
        with self._lock:
            row = self._conn.execute("""
                SELECT id FROM sessions JOIN l1_scopes USING(scope_id)
                WHERE team_id=? AND user_id=? AND agent_id=? AND task_id=? AND session_id=?
            """, (*scope, session_id)).fetchone()
        if row:
            return row[0]
        return self._execute_write(lambda conn: self._ensure_ref(conn, scope, session_id))

    def ensure_session(self, session_id, source="unknown", model=None, user_id=None, **kwargs):
        if user_id and self._scope == ("default", "default", "default", ""):
            self.bind_scope("default", user_id, "default")
        self._execute_write(lambda conn: self._ensure_ref(conn, self._scope, session_id, source, model, **kwargs))
        return session_id

    create_session = ensure_session

    def update_system_prompt(self, session_id, system_prompt):
        self._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET system_prompt=? WHERE id=(SELECT session_ref FROM history_sessions WHERE id=?)",
            (system_prompt, session_id)))

    def update_token_counts(
        self,
        session_id: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        model: str = None,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
        absolute: bool = False,
    ) -> None:
        fields = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
        updates = ", ".join(f"{name}=?" if absolute else f"{name}={name}+?" for name in fields)
        self._execute_write(lambda conn: conn.execute(
            f"UPDATE sessions SET {updates},model=coalesce(model,?) "
            "WHERE id=(SELECT session_ref FROM history_sessions WHERE id=?)",
            (input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens, model, session_id)))

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get a session by ID."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT * FROM history_sessions WHERE id = ?", (session_id,)
            )
            row = cursor.fetchone()
        return dict(row) if row else None

    def resolve_session_id(self, session_id_or_prefix: str) -> Optional[str]:
        """Resolve an exact or uniquely prefixed session ID to the full ID.

        Returns the exact ID when it exists. Otherwise treats the input as a
        prefix and returns the single matching session ID if the prefix is
        unambiguous. Returns None for no matches or ambiguous prefixes.
        """
        exact = self.get_session(session_id_or_prefix)
        if exact:
            return exact["id"]

        escaped = (
            session_id_or_prefix
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        with self._lock:
            cursor = self._conn.execute(
                "SELECT id FROM history_sessions WHERE id LIKE ? ESCAPE '\\' ORDER BY started_at DESC LIMIT 2",
                (f"{escaped}%",),
            )
            matches = [row["id"] for row in cursor.fetchall()]
        if len(matches) == 1:
            return matches[0]
        return None

    # Maximum length for session titles
    MAX_TITLE_LENGTH = 100

    @classmethod
    def sanitize_title(cls, title: Optional[str]) -> Optional[str]:
        """Validate and sanitize a session title.

        - Strips leading/trailing whitespace
        - Removes ASCII control characters (0x00-0x1F, 0x7F) and problematic
          Unicode control chars (zero-width, RTL/LTR overrides, etc.)
        - Collapses internal whitespace runs to single spaces
        - Normalizes empty/whitespace-only strings to None
        - Enforces MAX_TITLE_LENGTH

        Returns the cleaned title string or None.
        Raises ValueError if the title exceeds MAX_TITLE_LENGTH after cleaning.
        """
        if not title:
            return None

        # Remove ASCII control characters (0x00-0x1F, 0x7F) but keep
        # whitespace chars (\t=0x09, \n=0x0A, \r=0x0D) so they can be
        # normalized to spaces by the whitespace collapsing step below
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', title)

        # Remove problematic Unicode control characters:
        # - Zero-width chars (U+200B-U+200F, U+FEFF)
        # - Directional overrides (U+202A-U+202E, U+2066-U+2069)
        # - Object replacement (U+FFFC), interlinear annotation (U+FFF9-U+FFFB)
        cleaned = re.sub(
            r'[\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff\ufffc\ufff9-\ufffb]',
            '', cleaned,
        )

        # Collapse internal whitespace runs and strip
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        if not cleaned:
            return None

        if len(cleaned) > cls.MAX_TITLE_LENGTH:
            raise ValueError(
                f"Title too long ({len(cleaned)} chars, max {cls.MAX_TITLE_LENGTH})"
            )

        return cleaned

    def set_session_title(self, session_id: str, title: str) -> bool:
        """Set or update a session's title.

        Returns True if session was found and title was set.
        Raises ValueError if title is already in use by another session,
        or if the title fails validation (too long, invalid characters).
        Empty/whitespace-only strings are normalized to None (clearing the title).
        """
        title = self.sanitize_title(title)
        def _do(conn):
            if title:
                # Check uniqueness (allow the same session to keep its own title)
                cursor = conn.execute(
                    "SELECT id FROM history_sessions WHERE title = ? AND id != ?",
                    (title, session_id),
                )
                conflict = cursor.fetchone()
                if conflict:
                    raise ValueError(
                        f"Title '{title}' is already in use by session {conflict['id']}"
                    )
            cursor = conn.execute(
                "UPDATE sessions SET title = ? WHERE id=(SELECT session_ref FROM history_sessions WHERE id=?)",
                (title, session_id),
            )
            return cursor.rowcount
        rowcount = self._execute_write(_do)
        return rowcount > 0

    def get_session_title(self, session_id: str) -> Optional[str]:
        """Get the title for a session, or None."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT title FROM history_sessions WHERE id = ?", (session_id,)
            )
            row = cursor.fetchone()
        return row["title"] if row else None

    def get_session_by_title(self, title: str) -> Optional[Dict[str, Any]]:
        """Look up a session by exact title. Returns session dict or None."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT * FROM history_sessions WHERE title = ?", (title,)
            )
            row = cursor.fetchone()
        return dict(row) if row else None

    def resolve_session_by_title(self, title: str) -> Optional[str]:
        """Resolve a title to a session ID, preferring the latest in a lineage.

        If the exact title exists, returns that session's ID.
        If not, searches for "title #N" variants and returns the latest one.
        If the exact title exists AND numbered variants exist, returns the
        latest numbered variant (the most recent continuation).
        """
        # First try exact match
        exact = self.get_session_by_title(title)

        # Also search for numbered variants: "title #2", "title #3", etc.
        # Escape SQL LIKE wildcards (%, _) in the title to prevent false matches
        escaped = title.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            cursor = self._conn.execute(
                "SELECT id, title, started_at FROM history_sessions "
                "WHERE title LIKE ? ESCAPE '\\' ORDER BY started_at DESC",
                (f"{escaped} #%",),
            )
            numbered = cursor.fetchall()

        if numbered:
            # Return the most recent numbered variant
            return numbered[0]["id"]
        elif exact:
            return exact["id"]
        return None

    def get_next_title_in_lineage(self, base_title: str) -> str:
        """Generate the next title in a lineage (e.g., "my session" → "my session #2").

        Strips any existing " #N" suffix to find the base name, then finds
        the highest existing number and increments.
        """
        # Strip existing #N suffix to find the true base
        match = re.match(r'^(.*?) #(\d+)$', base_title)
        if match:
            base = match.group(1)
        else:
            base = base_title

        # Find all existing numbered variants
        # Escape SQL LIKE wildcards (%, _) in the base to prevent false matches
        escaped = base.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            cursor = self._conn.execute(
                "SELECT title FROM history_sessions WHERE title = ? OR title LIKE ? ESCAPE '\\'",
                (base, f"{escaped} #%"),
            )
            existing = [row["title"] for row in cursor.fetchall()]

        if not existing:
            return base  # No conflict, use the base name as-is

        # Find the highest number
        max_num = 1  # The unnumbered original counts as #1
        for t in existing:
            m = re.match(r'^.* #(\d+)$', t)
            if m:
                max_num = max(max_num, int(m.group(1)))

        return f"{base} #{max_num + 1}"

    def list_sessions_rich(
        self,
        source: str = None,
        exclude_sources: List[str] = None,
        limit: int = 20,
        offset: int = 0,
        include_children: bool = False,
        order_by_last_active: bool = False,
    ) -> List[Dict[str, Any]]:
        filters, args = [], []
        if source:
            filters.append("source=?")
            args.append(source)
        if exclude_sources:
            filters.append("source NOT IN (" + ",".join("?" for _ in exclude_sources) + ")")
            args.extend(exclude_sources)
        if not include_children:
            filters.append("parent_session_id IS NULL")
        where = " AND ".join(filters) or "1"
        order = "last_active" if order_by_last_active else "started_at"
        with self._lock:
            rows = self._conn.execute(f"""
                SELECT s.*, (SELECT substr(content,1,60) FROM messages WHERE session_ref=s.session_ref
                    AND role='user' ORDER BY id LIMIT 1) AS preview,
                    coalesce((SELECT max(timestamp) FROM messages WHERE session_ref=s.session_ref),
                             started_at) AS last_active
                FROM history_sessions s WHERE {where} ORDER BY {order} DESC LIMIT ? OFFSET ?
            """, (*args, limit, offset))
            return [dict(row) for row in rows]
