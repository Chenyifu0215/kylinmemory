"""Reconcile the encrypted evidence with committed L1 records, including after restart."""
from __future__ import annotations

from collections import defaultdict

from kylinmemory.common.timestamps import utc_iso

from .models import utc_now
from .schema import PROFILE_GROUPS


def _scope(atom):
    return atom.teamId, atom.userId, atom.agentId, atom.taskId


def reconcile(profile, atoms, *, writable, forgotten=(), changed=(), confirmed=None):
    """Queue surviving inputs before invalidating their old projection.

    The L1 replacement chain and the encrypted evidence are also the recovery
    record if a process exits between the SQLite and profile writes.
    """
    ids = {e.atom_id for entry in profile.entries.values() for e in entry.evidence if e.atom_id}
    if not ids:
        return False
    rows = {}
    while ids:
        found = atoms.get_many(ids, require_open=True)
        rows.update((a.id, a) for a in found)
        ids = {a.superseded_by for a in found if a.superseded_by} - rows.keys()

    now = utc_iso()

    def resolve(mid):
        original = row = rows.get(mid)
        seen = set()
        while row and row.superseded_by and row.id not in seen:
            seen.add(row.id)
            row = rows.get(row.superseded_by)
            if row and _scope(row) != _scope(original):
                return None
        if (row and row.userId == profile.user_id and not row.superseded_by
                and not row.is_ephemeral and row.source_message_ids and row.active_at(now)):
            return row
        return None

    pending = defaultdict(set)
    dirty = False
    for path, entry in list(profile.entries.items()):
        group = path.split(".", 1)[0]
        if group not in PROFILE_GROUPS:
            continue
        kept, active = [], {}
        invalid = False
        for item in entry.evidence:
            mid = item.atom_id
            if not mid:
                kept.append(item)
                continue
            target = resolve(mid)
            if target:
                active[target.id] = target
                if (mid not in changed and rows[mid].content == target.content
                        and item.quote in target.content):
                    if mid != target.id:
                        item = item.model_copy(update={"atom_id": target.id})
                        dirty = True
                    kept.append(item)
                    continue
            invalid = dirty = True

        if not invalid:
            if kept != entry.evidence:
                entry.evidence = list({(e.atom_id, e.quote): e for e in kept}.values())
            if confirmed in active and not entry.archived:
                entry.updated_at = utc_now()
                dirty = True
            continue

        if not entry.archived:
            for mid in active:
                pending[mid].add(group)
        # Ordinary expiry cannot revoke privacy rules. Explicit forgetting can.
        boundary = entry.lifecycle == "boundary" and not any(
            e.atom_id in forgotten for e in entry.evidence)
        if boundary or (kept and not entry.evidence[-1].atom_id):
            entry.evidence = kept
        else:
            # Never inject an aggregate containing a withdrawn fact while a
            # rebuild is waiting for the model, including across retries.
            del profile.entries[path]

    if dirty:
        if writable:
            atoms.queue_profile_rebuild([(rows[mid], groups) for mid, groups in pending.items()])
        profile.updated_at = utc_now()
    return dirty
