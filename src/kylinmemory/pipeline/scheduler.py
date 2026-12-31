"""Batch conversations, manage timers and resume scheduled work."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from kylinmemory.common.config import context_timer
from kylinmemory.conversation.messages import memory_message

logger = logging.getLogger(__name__)


class SchedulingMixin:
    """Batch conversations, manage timers and resume scheduled work."""

    def notify_conversation(
        self,
        session_ref: int | str,
        messages: Sequence[Mapping[str, Any]],
        *,
        session_id: str = "",
        team_id: str = "",
        user_id: str = "",
        agent_id: str = "",
        task_id: str = "",
        schedule: bool = True,
    ) -> dict[str, Any]:
        """Record one completed conversation and apply MemoryCore triggers.

        This is the Python equivalent of ``PipelineManager.notifyConversation``:
        threshold-triggered work runs immediately; below threshold, a
        resettable idle timer flushes the pending messages.  A per-session lock
        prevents overlapping L1/L2 jobs.
        """
        key = session_ref or session_id or "default"
        with self._scheduler_guard:
            if self._closing or self._closed:
                return {"success": False, "reason": "pipeline_closed"}
            state = self._scheduler_state.setdefault(key, self._new_scheduler_state())
            # Capture hooks can replay a session transcript at a boundary.
            # Keep scheduler buffering idempotent by ignoring message ids that
            # were already acknowledged for this session.
            captured: list[dict[str, Any]] = []
            last_id = int(state.get("last_notified_message_id") or 0)
            for item in messages:
                if not isinstance(item, Mapping):
                    continue
                value = memory_message(item)
                try:
                    msg_id = int(value.get("id", value.get("message_id")))
                except (TypeError, ValueError):
                    msg_id = 0
                if msg_id and msg_id <= last_id:
                    continue
                captured.append(value)
                last_id = max(last_id, msg_id)
            if not captured and not callable(self.l0_reader):
                return {"success": True, "queued": False, "reason": "no_new_messages"}
            state["conversation_count"] += 1
            state["last_active"] = time.time()
            state["l1_retry_count"] = 0
            state["last_notified_message_id"] = last_id
            state["buffer"].extend(captured)
            if callable(self.l0_reader):
                # Durable L0 is authoritative for cadence. A stale scheduler
                # checkpoint or assistant/tool rows must not hide/inflate
                # pending user turns after a restart.
                try:
                    self._reconcile_l0_scheduler_state(key, state)
                except Exception:
                    logger.warning("SQLite L0 read failed while accounting pending L1 turns", exc_info=True)
            state["context"] = {
                "session_id": str(session_id or key), "team_id": str(team_id or ""),
                "user_id": str(user_id or ""), "agent_id": str(agent_id or ""),
                "task_id": str(task_id or ""),
            }
            threshold = self._l1_trigger_threshold(state)
            self._persist_scheduler_state(key)
            if not schedule:
                return {"success": True, "queued": False}
            if state["conversation_count"] >= threshold:
                self._schedule_idle_flush(
                    key, delay=0, session_id=session_id, team_id=team_id,
                    user_id=user_id, agent_id=agent_id, task_id=task_id,
                )
            elif self.l1_idle_seconds > 0:
                self._schedule_idle_flush(
                    key, session_id=session_id, team_id=team_id, user_id=user_id,
                    agent_id=agent_id, task_id=task_id,
                )
            return {"success": True, "queued": True, "conversation_count": state["conversation_count"], "threshold": threshold}

    def _new_scheduler_state(self) -> dict[str, Any]:
        return {
            "conversation_count": 0,
            "buffer": [],
            "warmup_threshold": 1 if self.l1_warmup else 0,
            "last_active": time.time(),
            "last_l2": 0.0,
            "l2_pending": 0,
            "l1_retry_count": 0,
            "context": {},
            "l2_fire_at": 0.0,
            "l2_source": "",
            "last_notified_message_id": 0,
            "last_l1_cursor": 0,
            "l1_backlog_pending": False,
            # The final assistant message from a consumed batch can be the
            # question answered by the next user (for example, "Yes"). Keep
            # that one-message overlap without counting it as another turn.
            "l1_assistant_context": [],
        }

    @staticmethod
    def _l1_user_count(messages: Sequence[Mapping[str, Any]]) -> int:
        return sum(
            1
            for message in messages
            if str(message.get("role") or "").lower() == "user"
        )

    def _l1_trigger_threshold(self, state: Mapping[str, Any]) -> int:
        """Return the active user-turn threshold for one scheduler state."""
        if self.l1_warmup:
            return int(state.get("warmup_threshold") or self.l1_threshold)
        return self.l1_threshold

    def _reconcile_l0_scheduler_state(
        self,
        key: int | str,
        state: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Rebuild pending cadence and missing context from durable L0.

        Scheduler checkpoints are only an optimization. They may be absent,
        stale, or written before the latest committed L0 turn, so SQLite is
        authoritative whenever an L0 reader is installed.
        """
        if not callable(self.l0_reader):
            return []
        pending_rows = [
            dict(item)
            for item in self.l0_reader(
                key,
                after_recorded_at_ms=int(state.get("last_l1_cursor") or 0),
                # Counting must be able to reach the configured trigger even
                # when it is larger than the extraction query batch.
                limit=max(self.l1_batch_query, self.l1_threshold),
            )
            if isinstance(item, Mapping)
        ]
        state["conversation_count"] = self._l1_user_count(pending_rows)

        if pending_rows:
            evidence = next(
                (
                    item
                    for item in reversed(pending_rows)
                    if str(item.get("role") or "").lower() == "user"
                ),
                pending_rows[-1],
            )
            context = dict(state.get("context") or {})
            defaults = {
                "session_id": evidence.get("session_id") or key,
                "team_id": evidence.get("team_id") or "",
                "user_id": evidence.get("user_id") or "",
                "agent_id": evidence.get("agent_id") or "",
                "task_id": evidence.get("task_id") or "",
            }
            for field, value in defaults.items():
                if context.get(field) in (None, ""):
                    context[field] = str(value or "")
            state["context"] = context
        return pending_rows

    def _slice_l1_user_turns(
        self,
        messages: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool, bool]:
        """Select a bounded user-turn batch while retaining assistant context.

        A recorded-at boundary is never split because the durable cursor is a
        millisecond timestamp. This preserves all rows captured atomically,
        even when doing so includes slightly more than the configured number
        of user turns.
        """
        eligible = [
            dict(message)
            for message in messages
            if str(message.get("role") or "").lower()
            in {"user", "assistant"}
        ]
        if not eligible:
            return [], False, False

        user_count = 0
        slice_end = len(eligible)
        for index, message in enumerate(eligible):
            if str(message.get("role") or "").lower() != "user":
                continue
            user_count += 1
            if user_count < self.l1_batch_process:
                continue
            boundary = int(message.get("recorded_at_ms") or 0)
            slice_end = index + 1
            while (
                slice_end < len(eligible)
                and int(eligible[slice_end].get("recorded_at_ms") or 0)
                == boundary
            ):
                slice_end += 1
            break

        batch = eligible[:slice_end]
        has_unprocessed = len(eligible) > slice_end
        queried_users = self._l1_user_count(eligible)
        has_full_backlog = (
            queried_users >= self.l1_batch_query and has_unprocessed
        )
        return batch, has_unprocessed and not has_full_backlog, has_full_backlog

    @staticmethod
    def _trailing_assistant_context(
        messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return only the nearest assistant message for the next user turn."""
        for message in reversed(messages):
            role = str(message.get("role") or "").lower()
            if role == "assistant":
                return [dict(message)]
            if role == "user":
                break
        return []

    @staticmethod
    def _l1_semantic_messages(
        messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build user-anchored semantic turns for the extractor.

        Only the nearest assistant message before a user message is retained.
        This preserves the question needed to interpret answers such as
        "yes", while dropping tool output and assistant progress narration.
        """
        result: list[dict[str, Any]] = []
        pending_assistant: dict[str, Any] | None = None
        for raw in messages:
            if not isinstance(raw, Mapping):
                continue
            role = str(raw.get("role") or "").lower()
            if role == "assistant":
                pending_assistant = dict(raw)
                continue
            if role != "user":
                continue
            if pending_assistant is not None:
                result.append(pending_assistant)
            result.append(dict(raw))
            pending_assistant = None
        return result

    @staticmethod
    def _timer_key(layer: str, key: int | str) -> str:
        return f"{layer}:{key}"

    def _cancel_scheduler_timer(self, layer: str, key: int | str) -> None:
        with self._scheduler_guard:
            timer = self._scheduler_timers.pop(self._timer_key(layer, key), None)
            if timer is not None:
                timer.cancel()

    def _timer_call(self, layer: str, key: int | str, callback: Callable[[], Any], *,
                    timer_ref: threading.Timer) -> None:
        with self._scheduler_guard:
            slot = self._timer_key(layer, key)
            if self._closing or self._closed or self._scheduler_timers.get(slot) is not timer_ref:
                return
            del self._scheduler_timers[slot]
        try:
            callback()
        except Exception:
            logger.exception("Memory pipeline %s timer failed for %s", layer, key)

    def _arm_timer(self, layer: str, key: int | str, seconds: float, callback: Callable[[], Any]) -> None:
        """Caller holds the scheduler guard until the new slot is installed."""
        self._cancel_scheduler_timer(layer, key)
        timer = context_timer(seconds, lambda: self._timer_call(layer, key, callback, timer_ref=timer))
        timer.daemon = True
        self._scheduler_timers[self._timer_key(layer, key)] = timer
        timer.start()

    def _schedule_idle_flush(self, key: int | str, *, delay: float | None = None, **kwargs: Any) -> None:
        with self._scheduler_guard:
            if self._closing or self._closed:
                return
            seconds = self.l1_idle_seconds if delay is None else max(0.0, float(delay))
            self._arm_timer("l1", key, seconds, lambda: self.flush_conversation(key, **kwargs))

    def flush_conversation(self, session_ref: int | str, **kwargs: Any) -> dict[str, Any]:
        with self._l1_job_lock, self._locks[f"scheduler:{session_ref}"]:
            if self._closed:
                return {"success": False, "reason": "pipeline_closed", "written": []}
            # A threshold timer and an explicit session flush can arrive
            # together. Re-check only after entering both queue/session locks.
            with self._scheduler_guard:
                state = self._scheduler_state.get(session_ref)
                if not state:
                    return {"success": True, "skipped": True, "written": []}
                snapshot = {**state, "buffer": list(state["buffer"])}
            context = {**dict(snapshot.get("context") or {}), **{k: v for k, v in kwargs.items() if v not in (None, "")}}
            durable_l0_mode = callable(self.l0_reader)
            has_more = False
            has_full_backlog = False
            if durable_l0_mode:
                try:
                    queried = [
                        dict(item)
                        for item in self.l0_reader(
                            session_ref,
                            after_recorded_at_ms=int(snapshot.get("last_l1_cursor") or 0),
                            limit=self.l1_batch_query,
                        )
                        if isinstance(item, Mapping)
                    ]
                except Exception as exc:
                    logger.warning("SQLite L0 read failed; retaining L1 cursor", exc_info=True)
                    return {
                        "success": False,
                        "reason": "l0_read_failed",
                        "error": type(exc).__name__,
                        "written": [],
                    }
                queried.sort(key=lambda item: (
                    int(item.get("recorded_at_ms") or 0),
                    int(item.get("timestamp") or 0),
                    int(item.get("id") or 0),
                ))
                batch, has_more, has_full_backlog = (
                    self._slice_l1_user_turns(queried)
                )
            else:
                batch = snapshot["buffer"]

            # An idle/backlog poll with no rows is still a successful L1 run
            # in MemoryCore: it resets the conversation counter and advances
            # warm-up just like a runner that returned processedCount=0.
            if not batch and not durable_l0_mode:
                return {"success": True, "skipped": True, "written": []}
            if not batch and durable_l0_mode:
                if not int(snapshot.get("conversation_count") or 0):
                    with self._scheduler_guard:
                        state["l1_backlog_pending"] = False
                        self._persist_scheduler_state(session_ref)
                    return {"success": True, "skipped": True, "written": []}
            try:
                extraction_batch = batch
                if durable_l0_mode and batch:
                    previous_context = [
                        dict(item)
                        for item in snapshot.get("l1_assistant_context") or []
                        if isinstance(item, Mapping)
                    ]
                    seen_ids = {
                        int(item.get("id", item.get("message_id")))
                        for item in batch
                        if item.get("id", item.get("message_id")) is not None
                    }
                    contextual_batch = [
                        item
                        for item in previous_context
                        if int(item.get("id", item.get("message_id"))) not in seen_ids
                    ] + batch
                    extraction_batch = self._l1_semantic_messages(
                        contextual_batch
                    )
                if durable_l0_mode:
                    result = self._ingest_l0_groups(
                        extraction_batch,
                        session_ref=session_ref,
                        context=context,
                    )
                else:
                    result = self.ingest(
                        batch, session_id=str(context.get("session_id") or session_ref),
                        task_id=str(context.get("task_id") or ""), team_id=str(context.get("team_id") or ""),
                        user_id=str(context.get("user_id") or ""), agent_id=str(context.get("agent_id") or ""),
                    )
            except Exception as exc:
                logger.warning("L1 pipeline run failed; retaining buffer for retry (%s)", type(exc).__name__)
                result = {"success": False, "reason": "l1_extraction_failed", "error": type(exc).__name__, "written": []}
            with self._scheduler_guard:
                if result.get("success") is False:
                    state["conversation_count"] = max(1, int(state.get("conversation_count") or 0))
                    state["l1_retry_count"] = int(state.get("l1_retry_count") or 0) + 1
                    if state["l1_retry_count"] <= self.l1_max_retries:
                        self._schedule_idle_flush(session_ref, delay=self.l1_retry_seconds, **context)
                    self._persist_scheduler_state(session_ref)
                    return result
                if durable_l0_mode and batch:
                    state["last_l1_cursor"] = max(
                        int(item.get("recorded_at_ms") or 0) for item in batch
                    )
                    state["l1_assistant_context"] = (
                        self._trailing_assistant_context(batch)
                    )
                state["l1_backlog_pending"] = bool(has_more or has_full_backlog)
                # Notifications may have arrived while the model was running.
                del state["buffer"][:len(snapshot["buffer"])]
                state["conversation_count"] = max(0, state["conversation_count"] - snapshot["conversation_count"])
                state["l1_retry_count"] = 0
                if self.l1_warmup and state.get("warmup_threshold", 0):
                    next_threshold = int(state["warmup_threshold"]) * 2
                    state["warmup_threshold"] = 0 if next_threshold >= self.l1_threshold else next_threshold
                state["l2_pending"] = 1
                # notify_conversation replaces the context, even for same-tick notifications.
                if state["context"] is snapshot["context"]:
                    state["context"] = context
                else:
                    context = dict(state["context"])
                    if durable_l0_mode:
                        try:
                            self._reconcile_l0_scheduler_state(session_ref, state)
                        except Exception:
                            logger.warning("L0 refresh failed after concurrent notification", exc_info=True)
                # MemoryCore advances L2 after every successful L1 run.  The L2
                # reader itself decides whether there are any rows past its cursor.
                self._schedule_l2_flush(session_ref, source="delay-after-l1", **context)
                self._persist_scheduler_state(session_ref)
                if has_full_backlog:
                    self._schedule_idle_flush(session_ref, delay=0, **context)
                elif has_more:
                    self._schedule_idle_flush(session_ref, delay=self.l1_idle_seconds, **context)
            return {
                **result,
                "processed_count": self._l1_user_count(batch),
                "processed_message_count": len(batch),
                "has_more": has_more,
                "has_full_backlog": has_full_backlog,
            }

    def _ingest_l0_groups(
        self,
        batch: Sequence[Mapping[str, Any]],
        *,
        session_ref: int | str,
        context: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Run L1 per L0 isolation/session group, oldest group first."""
        if not batch:
            return {"success": True, "written": [], "skipped": True}
        grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
        for item in batch:
            key = (
                str(item.get("team_id") or context.get("team_id") or ""),
                str(item.get("user_id") or context.get("user_id") or ""),
                str(item.get("agent_id") or context.get("agent_id") or ""),
                str(item.get("session_id") or context.get("session_id") or session_ref),
                str(item.get("task_id") or context.get("task_id") or ""),
            )
            grouped.setdefault(key, []).append(dict(item))
        ordered = sorted(
            grouped.items(),
            key=lambda pair: min(
                (int(item.get("recorded_at_ms") or 0), int(item.get("timestamp") or 0))
                for item in pair[1]
            ),
        )
        written: list[str] = []
        for (team_id, user_id, agent_id, session_id, task_id), messages in ordered:
            result = self.ingest(
                messages,
                session_id=session_id,
                task_id=task_id,
                team_id=team_id,
                user_id=user_id,
                agent_id=agent_id,
            )
            if result.get("success") is False:
                return result
            written.extend(str(value) for value in result.get("written", ()))
        return {"success": True, "written": written, "skipped": not bool(written)}

    def request_scene_refresh(self, session_ref, **context):
        """Use the existing L2 timer and checkpoint for corrections outside L1 extraction."""
        with self._scheduler_guard:
            if self._closed or self._closing:
                return
            state = self._scheduler_state.setdefault(session_ref, self._new_scheduler_state())
            state["l2_pending"] = 1
            state["context"] = {**state["context"], **context}
            self._schedule_l2_flush(session_ref, source="delay-after-l1", **context)
            self._persist_scheduler_state(session_ref)

    def _schedule_l2_flush(self, session_ref: int | str, *, source: str, **kwargs: Any) -> None:
        with self._scheduler_guard:
            if self._closing or self._closed or (self.l2_max_interval_seconds <= 0 and source == "max-interval"):
                return
            state = self._scheduler_state.setdefault(session_ref, self._new_scheduler_state())
            now = time.time()
            if source == "max-interval":
                fire_at = now + self.l2_max_interval_seconds
            else:
                last_l2 = float(state.get("last_l2") or 0.0)
                floor = last_l2 + self.l2_min_interval_seconds if last_l2 else 0.0
                fire_at = max(now + self.l2_delay_seconds, floor)
                current_fire = float(state.get("l2_fire_at") or 0.0)
                # L2 delay timers are downward-only: a new L1 event can advance a
                # later schedule, but can never postpone an earlier one.
                if self._timer_key("l2", session_ref) in self._scheduler_timers and current_fire and current_fire <= fire_at:
                    return
            state["l2_fire_at"] = fire_at
            state["l2_source"] = source
            state["context"] = {**dict(state.get("context") or {}), **kwargs}
            context = dict(state["context"])
            self._arm_timer("l2", session_ref, max(0.0, fire_at - now),
                            lambda: self.run_l2(session_ref, source=source, **context))

    def run_l2(self, session_ref: int | str, *, source: str = "delay-after-l1", **kwargs: Any) -> dict[str, Any]:
        """Run one L2 job through the global MemoryCore-style serial queue."""
        with self._l2_job_lock, self._locks[f"scheduler:{session_ref}"]:
            return self._run_l2(session_ref, source=source, **kwargs)

    def _run_l2(self, session_ref: int | str, *, source: str = "delay-after-l1", **kwargs: Any) -> dict[str, Any]:
        if self._closed:
            return {"success": False, "reason": "pipeline_closed", "changed": []}
        with self._scheduler_guard:
            state = self._scheduler_state.setdefault(session_ref, self._new_scheduler_state())
            context = {**state["context"], **{k: v for k, v in kwargs.items() if v not in (None, "")}}
            state["context"] = context
            now = time.time()
            if (
                source == "max-interval"
                and self.l2_active_window_seconds > 0
                and now - float(state.get("last_active") or 0.0) >= self.l2_active_window_seconds
            ):
                state["l2_fire_at"] = 0.0
                state["l2_source"] = ""
                self._persist_scheduler_state(session_ref)
                return {"success": True, "skipped": True, "reason": "cold_session", "changed": []}
        result = self.consolidate(
            team_id=str(context.get("team_id") or ""), agent_id=str(context.get("agent_id") or ""),
            user_id=str(context.get("user_id") or ""), session_id=str(context.get("session_id") or session_ref),
            task_id=context.get("task_id"),
        )
        with self._scheduler_guard:
            if result.get("deferred") or not result.get("success"):
                # Keep the checkpoint for a later session with a consolidator.
                state["l2_pending"] = 1
            elif result.get("success"):
                state["l2_pending"] = 0
                # A first empty poll must not rate-limit the first real L1 event.
                if not (not state.get("last_l2") and result.get("skipped")):
                    state["last_l2"] = time.time()
            # Do not persist a fired timer when periodic polling is disabled.
            if self._timer_key("l2", session_ref) not in self._scheduler_timers:
                state["l2_fire_at"] = 0.0
                state["l2_source"] = ""
            # No periodic polling while this runtime has no consolidator.
            if not result.get("deferred"):
                self._schedule_l2_flush(session_ref, source="max-interval", **state["context"])
            self._persist_scheduler_state(session_ref)
        return result

    def resume_scheduled_work(self, session_ref: int | str) -> None:
        """Re-arm durable pending L1/L2 work after provider initialization."""
        with self._locks[f"scheduler:{session_ref}"], self._scheduler_guard:
            if self._closing or self._closed:
                return
            key = session_ref or ""
            if not key:
                return
            if key not in self._scheduler_state:
                self._load_scheduler_state(key)
            # A scheduler checkpoint is only an optimization. L0 can contain a
            # committed turn even when the process exited before the checkpoint
            # was created or refreshed, so recover the requested key from SQLite
            # even when no state file exists.
            state = self._scheduler_state.get(key)
            if state is None and not callable(self.l0_reader):
                # Direct provider adapters have no durable L0 scheduler to
                # recover.  Do not manufacture an empty state here: the explicit
                # session-boundary path must remain able to ingest its supplied
                # transcript.
                return
            if state is None and callable(self.l0_reader):
                try:
                    probe = self.l0_reader(
                        key,
                        after_recorded_at_ms=0,
                        limit=max(self.l1_batch_query, self.l1_threshold),
                    )
                    if not any(
                        str(item.get("role") or "").lower() == "user"
                        for item in probe
                        if isinstance(item, Mapping)
                    ):
                        # Do not create scheduler state for a session that never
                        # committed user evidence. This preserves the provider's
                        # no-synthetic-L0 contract.
                        return
                except Exception:
                    logger.warning(
                        "SQLite L0 read failed while probing L1 scheduler state",
                        exc_info=True,
                    )
                    return
            state = self._scheduler_state.setdefault(key, self._new_scheduler_state())
            if callable(self.l0_reader):
                try:
                    self._reconcile_l0_scheduler_state(key, state)
                except Exception:
                    logger.warning(
                        "SQLite L0 read failed while recovering L1 scheduler state",
                        exc_info=True,
                    )

            context = dict(state.get("context") or {})
            threshold = self._l1_trigger_threshold(state)
            if state.get("buffer"):
                delay = (
                    0
                    if int(state.get("conversation_count") or 0) >= threshold
                    else self.l1_idle_seconds
                )
                self._schedule_idle_flush(key, delay=delay, **context)
            elif callable(self.l0_reader) and int(state.get("conversation_count") or 0):
                # SQLite-backed L1 keeps evidence outside the legacy in-memory
                # buffer, so an empty buffer can still have pending work. A
                # recovered threshold runs now rather than waiting for a new
                # turn or for the full idle timeout.
                delay = (
                    0
                    if int(state["conversation_count"]) >= threshold
                    else self.l1_idle_seconds
                )
                self._schedule_idle_flush(key, delay=delay, **context)
            elif callable(self.l0_reader) and state.get("l1_backlog_pending"):
                self._schedule_idle_flush(key, delay=self.l1_idle_seconds, **context)
            if state.get("l2_pending") or state.get("l2_fire_at"):
                source = str(state.get("l2_source") or "delay-after-l1")
                if source == "max-interval":
                    delay = max(0.0, float(state.get("l2_fire_at") or 0.0) - time.time())
                    if delay == 0:
                        delay = self.l2_max_interval_seconds
                    state["l2_fire_at"] = time.time() + delay
                    self._schedule_l2_flush(key, source="max-interval", **context)
                else:
                    self._schedule_l2_flush(key, source="delay-after-l1", **context)
            self._persist_scheduler_state(key)

    def flush_session(self, session_ref: int | str, *, run_l2: bool = False, **kwargs: Any) -> dict[str, Any]:
        """Flush one session without disturbing other sessions."""
        with self._scheduler_guard:
            state = self._scheduler_state.get(session_ref)
            if state is None:
                # No turn has reached the scheduler for this key.  Legacy callers
                # may still use the provider's explicit boundary extraction path.
                return {"success": True, "skipped": True, "scheduler_seen": False, "written": []}
            self._cancel_scheduler_timer("l1", session_ref)
        l1_result = self.flush_conversation(session_ref, **kwargs)
        if l1_result.get("success") is False:
            return {**l1_result, "scheduler_seen": True}
        with self._scheduler_guard:
            pending = state.get("l2_pending")
        if run_l2 and pending:
            l2_result = self.run_l2(session_ref, source="shutdown", **kwargs)
            return {
                **l1_result,
                "success": l2_result.get("success") is not False,
                "l2": l2_result,
                "scheduler_seen": True,
            }
        return {**l1_result, "scheduler_seen": True}
