"""Shared event ordering for local archives and one-hop neighbors."""
from __future__ import annotations

from datetime import datetime, timezone
import json

from kylinmemory.common.timestamps import event_calendar_date


def instant(value, zone=timezone.utc):
    parsed = datetime.fromisoformat(value)
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=zone)).timestamp()


def event_period(start, end, zone=timezone.utc):
    """Keep calendar precision. A year/month is a constraint, never a made-up day."""
    if not start:
        return None
    return event_calendar_date(start, zone)[:10], event_calendar_date(end or start, zone)[:10]


def compatible_periods(a, b):
    # Precise days already use the rolling proximity window. Partial dates
    # can only veto a pairing when the two stated ranges cannot overlap.
    if not a or not b or all(len(date) == 10 for date in (*a, *b)):
        return True
    return a[0] <= b[1] + '\uffff' and b[0] <= a[1] + '\uffff'


def _source_times(store, ids):
    """Use the first direct user observation, never a later confirmation."""
    if not ids:
        return {}
    db, l0 = store._conn, store.l0_db
    # Most stores share a file. Use the open L1 snapshot, including when
    # reading a persisted archive without a live capture component.
    if l0 is not None and getattr(l0, 'db_path', store.db_path) != store.db_path:
        pairs = db.execute("""
            SELECT r.id,s.message_id,r.team_id,r.user_id,r.agent_id,r.task_id
            FROM json_each(?) j CROSS JOIN l1_scoped_records r ON r.id=j.value
            CROSS JOIN l1_sources s ON s.atom_id=r.id WHERE s.link_kind IS NULL
        """, (json.dumps(ids),))
        return l0.source_times([tuple(row) for row in pairs])
    if not store._table_exists('messages'):
        return {}
    return dict(db.execute("""
        SELECT r.id,min(m.timestamp) FROM json_each(?) j
        CROSS JOIN l1_records r ON r.id=j.value
        CROSS JOIN l1_sources s ON s.atom_id=r.id AND s.link_kind IS NULL
        CROSS JOIN messages m ON m.id=s.message_id AND m.recorded_at_ms IS NOT NULL
        CROSS JOIN sessions c ON c.id=m.session_ref AND c.scope_id=r.scope_id
        WHERE m.role='user' GROUP BY r.id
    """, (json.dumps(ids),)))


def event_times(store, rows):
    """Resolve a batch in one lookup. No per-atom SQL or duplicated timestamps."""
    stamps = {}
    fallback = {}
    for row in rows:
        start = row['event_start']
        if start and len(start) >= 10:
            stamps[row['id']] = instant(start, store.calendar_zone)
        else:
            fallback[row['id']] = row['created_time']
    observed = _source_times(store, list(fallback))
    for uid, created in fallback.items():
        stamps[uid] = observed[uid] if uid in observed else instant(created)
    return stamps
