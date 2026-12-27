"""Task execution, subruns and checkpoints."""
import json
import sqlite3
import time
from typing import Any, Dict, List, Optional


class TaskRunMixin:
    """Task execution, subruns and checkpoints."""

    # ------------------------------------------------------------------
    # Durable task execution / recovery state
    # ------------------------------------------------------------------

    def start_task_run(
        self,
        run_id: str,
        session_id: str,
        original_user_message: str,
        *,
        model: Optional[str] = None,
        priority: int = 0,
        execution_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Create a durable running task before agent execution starts."""
        now = time.time()

        def _do(conn):
            conn.execute(
                """INSERT INTO task_runs (
                       id, session_id, status, original_user_message, model,
                       priority, started_at, updated_at, completed_steps,
                       execution_context
                   ) VALUES (?, ?, 'running', ?, ?, ?, ?, ?, '[]', ?)""",
                (
                    run_id,
                    session_id,
                    original_user_message,
                    model,
                    max(0, min(int(priority), 2)),
                    now,
                    now,
                    (
                        json.dumps(
                            execution_context,
                            ensure_ascii=False,
                            default=str,
                        )
                        if execution_context is not None
                        else None
                    ),
                ),
            )
            return run_id

        return self._execute_write(_do)

    def update_task_execution_context(
        self,
        run_id: str,
        updates: Dict[str, Any],
    ) -> bool:
        """Merge resumable runtime metadata without replacing prior fields."""
        if not isinstance(updates, dict) or not updates:
            return False
        now = time.time()

        def _do(conn):
            row = conn.execute(
                "SELECT execution_context FROM task_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return False
            raw = row["execution_context"] if isinstance(row, sqlite3.Row) else row[0]
            try:
                context = json.loads(raw or "{}")
            except (TypeError, json.JSONDecodeError):
                context = {}
            if not isinstance(context, dict):
                context = {}
            context.update(updates)
            cursor = conn.execute(
                """UPDATE task_runs
                   SET execution_context = ?, updated_at = ?
                   WHERE id = ? AND status = 'running'""",
                (
                    json.dumps(context, ensure_ascii=False, default=str),
                    now,
                    run_id,
                ),
            )
            return cursor.rowcount == 1

        return self._execute_write(_do)

    def resume_task_run(self, run_id: str) -> bool:
        """Atomically claim an interrupted task for another execution attempt."""
        now = time.time()

        def _do(conn):
            cursor = conn.execute(
                """UPDATE task_runs
                   SET status = 'running', updated_at = ?,
                       interruption_reason = NULL,
                       recovery_attempts = recovery_attempts + 1
                   WHERE id = ? AND status = 'interrupted'""",
                (now, run_id),
            )
            return cursor.rowcount == 1

        return self._execute_write(_do)

    def update_task_checkpoint(
        self,
        run_id: str,
        *,
        current_location: Optional[str] = None,
        current_tool: Optional[str] = None,
        current_tool_call_id: Optional[str] = None,
        current_tool_args: Optional[Any] = None,
        current_recovery_policy: Optional[str] = None,
        todo_snapshot: Optional[Any] = None,
        completed_step: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Persist the current tool boundary and an optional completed step."""
        now = time.time()

        def _do(conn):
            row = conn.execute(
                "SELECT completed_steps FROM task_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return False
            raw_steps = row["completed_steps"] if isinstance(row, sqlite3.Row) else row[0]
            try:
                steps = json.loads(raw_steps or "[]")
            except (TypeError, json.JSONDecodeError):
                steps = []
            if completed_step:
                steps.append(completed_step)
                # Keep the recovery record bounded. Full tool results remain in
                # the canonical messages table and are not duplicated here.
                steps = steps[-200:]
            cursor = conn.execute(
                """UPDATE task_runs
                   SET updated_at = ?, current_location = ?,
                       current_tool = ?, current_tool_call_id = ?,
                       current_tool_args = ?,
                       current_recovery_policy = ?,
                       todo_snapshot = COALESCE(?, todo_snapshot),
                       completed_steps = ?
                   WHERE id = ? AND status = 'running'""",
                (
                    now,
                    current_location,
                    current_tool,
                    current_tool_call_id,
                    (
                        json.dumps(current_tool_args, ensure_ascii=False, default=str)
                        if current_tool_args is not None
                        else None
                    ),
                    current_recovery_policy,
                    (
                        json.dumps(todo_snapshot, ensure_ascii=False, default=str)
                        if todo_snapshot is not None
                        else None
                    ),
                    json.dumps(steps, ensure_ascii=False, default=str),
                    run_id,
                ),
            )
            return cursor.rowcount == 1

        return self._execute_write(_do)

    def start_task_subrun(
        self,
        subrun_id: str,
        task_run_id: str,
        goal: str,
        *,
        parent_subrun_id: Optional[str] = None,
        child_session_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> str:
        """Create a durable child-agent branch before it begins execution."""
        now = time.time()

        def _do(conn):
            conn.execute(
                """INSERT INTO task_subruns (
                       id, task_run_id, parent_subrun_id, child_session_id,
                       goal, status, model, started_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?)""",
                (
                    subrun_id,
                    task_run_id,
                    parent_subrun_id,
                    child_session_id,
                    goal,
                    model,
                    now,
                    now,
                ),
            )
            return subrun_id

        return self._execute_write(_do)

    def resume_task_subrun(self, subrun_id: str) -> bool:
        now = time.time()

        def _do(conn):
            cursor = conn.execute(
                """UPDATE task_subruns
                   SET status = 'running', updated_at = ?,
                       interruption_reason = NULL,
                       recovery_attempts = recovery_attempts + 1
                   WHERE id = ? AND status = 'interrupted'""",
                (now, subrun_id),
            )
            return cursor.rowcount == 1

        return self._execute_write(_do)

    def update_task_subrun_checkpoint(
        self,
        subrun_id: str,
        *,
        current_tool: Optional[str],
        current_tool_call_id: Optional[str],
        current_tool_args: Optional[Any] = None,
        current_recovery_policy: Optional[str] = None,
    ) -> bool:
        now = time.time()

        def _do(conn):
            cursor = conn.execute(
                """UPDATE task_subruns
                   SET updated_at = ?, current_tool = ?,
                       current_tool_call_id = ?, current_tool_args = ?,
                       current_recovery_policy = ?
                   WHERE id = ? AND status = 'running'""",
                (
                    now,
                    current_tool,
                    current_tool_call_id,
                    (
                        json.dumps(current_tool_args, ensure_ascii=False, default=str)
                        if current_tool_args is not None
                        else None
                    ),
                    current_recovery_policy,
                    subrun_id,
                ),
            )
            return cursor.rowcount == 1

        return self._execute_write(_do)

    def finish_task_subrun(
        self,
        subrun_id: str,
        status: str,
        *,
        result: Optional[Any] = None,
        reason: Optional[str] = None,
    ) -> bool:
        if status not in {"completed", "failed", "interrupted"}:
            raise ValueError(f"Invalid task subrun status: {status}")
        now = time.time()
        completed_at = now if status in {"completed", "failed"} else None

        def _do(conn):
            cursor = conn.execute(
                """UPDATE task_subruns
                   SET status = ?, updated_at = ?, completed_at = ?,
                       interruption_reason = ?,
                       result_json = COALESCE(?, result_json)
                   WHERE id = ? AND status = 'running'""",
                (
                    status,
                    now,
                    completed_at,
                    reason,
                    (
                        json.dumps(result, ensure_ascii=False, default=str)
                        if result is not None
                        else None
                    ),
                    subrun_id,
                ),
            )
            return cursor.rowcount == 1

        return self._execute_write(_do)

    @staticmethod
    def _decode_task_subrun(row: sqlite3.Row) -> Dict[str, Any]:
        result = dict(row)
        for field, fallback in (("current_tool_args", None), ("result_json", None)):
            try:
                result[field] = json.loads(result.get(field)) if result.get(field) else fallback
            except (TypeError, json.JSONDecodeError):
                pass
        return result

    def list_task_subruns(self, task_run_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT * FROM task_subruns
                   WHERE task_run_id = ? ORDER BY started_at, id""",
                (task_run_id,),
            ).fetchall()
        return [self._decode_task_subrun(row) for row in rows]

    def get_latest_task_subrun(
        self,
        task_run_id: str,
        goal: str,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """SELECT * FROM task_subruns
                   WHERE task_run_id = ? AND goal = ?
                   ORDER BY updated_at DESC LIMIT 1""",
                (task_run_id, goal),
            ).fetchone()
        return self._decode_task_subrun(row) if row is not None else None

    def add_task_checkpoint(
        self,
        task_run_id: str,
        *,
        kind: str,
        location: str,
        status: str = "completed",
        subrun_id: Optional[str] = None,
        payload: Optional[Any] = None,
    ) -> int:
        """Append an immutable semantic recovery point.

        Checkpoints are intentionally append-only: after abrupt power loss the
        highest committed row is the exact boundary from which work may resume.
        """
        now = time.time()

        def _do(conn):
            cursor = conn.execute(
                """INSERT INTO task_checkpoints (
                       task_run_id, subrun_id, kind, location,
                       status, payload, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    task_run_id,
                    subrun_id,
                    kind,
                    location,
                    status,
                    (
                        json.dumps(payload, ensure_ascii=False, default=str)
                        if payload is not None
                        else None
                    ),
                    now,
                ),
            )
            return int(cursor.lastrowid)

        return self._execute_write(_do)

    def list_task_checkpoints(
        self,
        task_run_id: str,
        *,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        bounded_limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute(
                """SELECT * FROM task_checkpoints
                   WHERE task_run_id = ? ORDER BY id DESC LIMIT ?""",
                (task_run_id, bounded_limit),
            ).fetchall()
        result = []
        for row in reversed(rows):
            item = dict(row)
            try:
                item["payload"] = (
                    json.loads(item["payload"]) if item.get("payload") else None
                )
            except (TypeError, json.JSONDecodeError):
                pass
            result.append(item)
        return result

    def finish_task_run(
        self,
        run_id: str,
        status: str,
        *,
        reason: Optional[str] = None,
    ) -> bool:
        """Move a task to completed, failed, interrupted, or cancelled.

        ``cancelled`` is also allowed to replace an ``interrupted`` state so
        an explicit superseding request can win a race with SSE disconnect
        handling and suppress an obsolete recovery offer.
        """
        if status not in {"completed", "failed", "interrupted", "cancelled"}:
            raise ValueError(f"Invalid task run status: {status}")
        now = time.time()
        completed_at = now if status in {"completed", "failed", "cancelled"} else None

        def _do(conn):
            cursor = conn.execute(
                """UPDATE task_runs
                   SET status = ?, updated_at = ?, completed_at = ?,
                       interruption_reason = ?,
                       current_location = CASE
                           WHEN ? = 'completed' THEN 'completed'
                           ELSE current_location
                       END
                   WHERE id = ? AND (
                       status = 'running' OR
                       (? = 'cancelled' AND status = 'interrupted')
                   )""",
                (status, now, completed_at, reason, status, run_id, status),
            )
            if cursor.rowcount == 1 and status in {"interrupted", "failed", "cancelled"}:
                conn.execute(
                    """UPDATE task_subruns
                       SET status = ?, updated_at = ?,
                           completed_at = CASE
                               WHEN ? IN ('failed', 'cancelled') THEN ?
                               ELSE completed_at
                           END,
                           interruption_reason = COALESCE(?, interruption_reason)
                       WHERE task_run_id = ? AND status = 'running'""",
                    (status, now, status, now, reason, run_id),
                )
            return cursor.rowcount == 1

        return self._execute_write(_do)

    def mark_running_tasks_interrupted(
        self,
        reason: str = "runtime_restarted",
    ) -> int:
        """Recover leases left running by a terminated runtime process."""
        now = time.time()

        def _do(conn):
            cursor = conn.execute(
                """UPDATE task_runs
                   SET status = 'interrupted', updated_at = ?,
                       interruption_reason = ?
                   WHERE status = 'running'""",
                (now, reason),
            )
            root_count = cursor.rowcount
            conn.execute(
                """UPDATE task_subruns
                   SET status = 'interrupted', updated_at = ?,
                       interruption_reason = ?
                   WHERE status = 'running'""",
                (now, reason),
            )
            return root_count

        return self._execute_write(_do)

    def get_task_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM task_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        try:
            result["completed_steps"] = json.loads(result.get("completed_steps") or "[]")
        except (TypeError, json.JSONDecodeError):
            result["completed_steps"] = []
        try:
            result["todo_snapshot"] = json.loads(result.get("todo_snapshot") or "[]")
        except (TypeError, json.JSONDecodeError):
            result["todo_snapshot"] = []
        try:
            result["execution_context"] = json.loads(
                result.get("execution_context") or "{}"
            )
        except (TypeError, json.JSONDecodeError):
            result["execution_context"] = {}
        return result

    def get_recoverable_task(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """SELECT * FROM task_runs
                   WHERE session_id = ?
                     AND status = 'interrupted'
                     AND started_at > COALESCE((
                         SELECT MAX(started_at) FROM task_runs
                         WHERE session_id = ?
                           AND status = 'cancelled'
                     ), 0)
                   ORDER BY updated_at DESC LIMIT 1""",
                (session_id, session_id),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        try:
            result["completed_steps"] = json.loads(result.get("completed_steps") or "[]")
        except (TypeError, json.JSONDecodeError):
            result["completed_steps"] = []
        try:
            result["todo_snapshot"] = json.loads(result.get("todo_snapshot") or "[]")
        except (TypeError, json.JSONDecodeError):
            result["todo_snapshot"] = []
        try:
            result["execution_context"] = json.loads(
                result.get("execution_context") or "{}"
            )
        except (TypeError, json.JSONDecodeError):
            result["execution_context"] = {}
        return result

    def get_running_task(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return the newest active task lease for explicit interruption."""
        with self._lock:
            row = self._conn.execute(
                """SELECT id FROM task_runs
                   WHERE session_id = ? AND status = 'running'
                   ORDER BY updated_at DESC LIMIT 1""",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return self.get_task_run(str(row["id"]))
