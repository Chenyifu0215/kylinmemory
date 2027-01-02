"""Local L2 directory. Bodies and keywords always come from current L1 rows."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

from kylinmemory.atom.models import keyword_key
from kylinmemory.common.timestamps import utc_iso
from kylinmemory.retrieval.tokenizer import search_terms, span_terms
from .matching import CandidateIndex, Evidence, Policy
from .timing import event_times


_LIVE = """r.superseded_by IS NULL AND coalesce(r.forgotten,0)=0
    AND julianday(coalesce(r.valid_from,r.created_time))<=julianday(:now)
    AND (r.valid_until IS NULL OR julianday(r.valid_until)>julianday(:now))"""
_MEMBERS = """FROM l2_events e JOIN l2_event_atoms l ON l.event_id=e.id
    JOIN l1_records r ON r.id=l.atom_id AND r.scope_id=e.scope_id
    WHERE e.scope_id=:scope AND """ + _LIVE


def _scope(db, owner):
    row = db.execute("""SELECT scope_id FROM l1_scopes
        WHERE team_id=? AND user_id=? AND agent_id=? AND task_id=?""", owner).fetchone()
    return row[0] if row else None


def _label(text):
    return ' '.join(text.replace('<', '').replace('>', '').split())[:80]


@dataclass(frozen=True)
class Event:
    filename: str
    name: str
    keywords: tuple
    updated: str

    @property
    def summary(self):
        return self.name + (' | ' + '、'.join(self.keywords) if self.keywords else '')

    def as_dict(self):
        return dict(filename=self.filename, name=self.name, keywords=list(self.keywords), updated=self.updated)


class EventArchive:
    def __init__(self, store, options):
        self.store = store
        self.policy = Policy(days=max(1, int(options.get('event_window_days', 7))))
        self._cache = None
        self._postings = None

    def consolidate(self, owner, session_id):
        store = self.store
        changed = {}
        with store._lock, store._conn as db:
            store._require_open()
            ids = store.session_atom_ids(session_id) if session_id else None
            db.execute('BEGIN IMMEDIATE')
            scope = _scope(db, owner)
            params = dict(scope=scope, now=utc_iso())
            restricted = ''
            if ids is not None:
                restricted = 'AND r.id IN (SELECT value FROM json_each(:ids))'
                params['ids'] = json.dumps(sorted(ids))
            # Membership is the checkpoint. Identical timestamps and retries are harmless.
            rows = db.execute(f"""SELECT r.* FROM l1_scoped_records r
                WHERE r.scope_id=:scope AND {_LIVE} {restricted}
                AND NOT EXISTS (SELECT 1 FROM l2_event_atoms WHERE atom_id=r.id)""", params).fetchall()
            if not rows:
                return dict(success=True, skipped=True, changed=[])
            times = event_times(store, rows)
            rows.sort(key=lambda r: (times[r['id']], r['created_time'], r['id']))
            pending = store._rows(rows)
            window = self.policy.days * 86400
            low, high = min(times.values()) - window, max(times.values()) + window
            members = db.execute(f"""SELECT l.event_id,r.id,r.event_start,r.created_time
                {_MEMBERS} ORDER BY l.event_id,r.id""", params).fetchall()
            times.update(event_times(store, members))
            nearby = [(r['event_id'], r['id']) for r in members if low <= times[r['id']] <= high]
            by_id = {a.id: Evidence.of(a, times[a.id], store.calendar_zone)
                     for a in store.get_many([uid for _, uid in nearby])}
            candidates = CandidateIndex(self.policy)
            for eid, uid in nearby:
                candidates.add(eid, by_id[uid])
            for atom in pending:
                new = Evidence.of(atom, times[atom.id], store.calendar_zone)
                eid = candidates.choose(new)
                if eid is None:
                    eid = db.execute('INSERT INTO l2_events(scope_id,name) VALUES (?,?)',
                                     (scope, atom.scene_name or 'general')).lastrowid
                db.execute('INSERT INTO l2_event_atoms VALUES (?,?)', (eid, atom.id))
                candidates.add(eid, new)
                changed[f'E{eid}'] = None
            if changed:
                store._changed(owner)
        return dict(success=True, skipped=False, changed=list(changed))

    def directory(self, owner, query=None, limit=None, linked_ids=()):
        store = self.store
        with store._lock, store._conn as db:
            store._require_open()
            now = utc_iso()
            version = owner, store.cache_version()
            cache = self._cache
            if cache and cache[0] == version and cache[1] <= now < cache[2]:
                entries = cache[3]
            else:
                db.execute('BEGIN')
                scope = _scope(db, owner)
                params = dict(scope=scope, now=now)
                boundary = db.execute("""SELECT min(t) FROM (
                    SELECT min(coalesce(valid_from,created_time)) t FROM l1_records
                    WHERE scope_id=:scope AND coalesce(valid_from,created_time)>:now
                    UNION ALL SELECT min(valid_until) FROM l1_records
                    WHERE scope_id=:scope AND valid_until>:now)""", params).fetchone()[0]
                entries = self._entries(db, params)
                self._cache = (version, now, boundary or '9999', entries)
                self._postings = None
            if query is None:
                return entries[:limit]
            if self._postings is None:
                postings = defaultdict(list)
                for pos, entry in enumerate(entries):
                    postings[entry.filename].append(pos)
                    for term in span_terms(search_terms(entry.summary)) | {entry.filename.lower()}:
                        postings[term].append(pos)
                self._postings = postings
            hits = Counter()
            for term in span_terms(search_terms(query)):
                hits.update(self._postings.get(term, ()))
            if linked_ids:
                # Horizontal L1 recall can locate an event even if the search
                # term did not fit in the four-keyword directory entry.
                ids = db.execute("""SELECT DISTINCT event_id FROM l2_event_atoms
                    WHERE atom_id IN (SELECT value FROM json_each(?))""", (json.dumps(linked_ids),))
                for (eid,) in ids:
                    hits.update(self._postings.get(f'E{eid}', ()))
            return [entries[i] for i in sorted(hits, key=lambda i: (-hits[i], i))[:limit]]

    def _entries(self, db, params):
        rows = db.execute(f"""SELECT e.id,e.name,r.scene_name,r.created_time,r.keywords_json,
            (SELECT json_group_array(entity) FROM l1_entities WHERE atom_id=r.id) AS entities
            {_MEMBERS} ORDER BY e.id,r.created_time,r.id""", params)
        entries = []
        for eid, group in groupby(rows, key=lambda row: row['id']):
            counts = Counter()
            labels = {}
            titles = []
            for row in group:
                titles.append(row['scene_name'] or 'general')
                for value in json.loads(row['entities']) + json.loads(row['keywords_json'] or '[]'):
                    key = keyword_key(value)
                    if key:
                        labels.setdefault(key, _label(value))
                        counts[key] += 1
                updated = row['created_time']
            name = row['name'] if row['name'] in titles else titles[0]
            normalized = keyword_key(name)
            words = [labels[k] for k, _ in counts.most_common() if k not in normalized]
            entries.append(Event(f'E{eid}', _label(name), tuple(words[:4]), updated))
        return sorted(entries, key=lambda e: (e.updated, int(e.filename[1:])), reverse=True)

    def read(self, owner, filename):
        if not re.fullmatch(r'E[1-9][0-9]{0,17}', filename):
            raise ValueError('invalid event identifier')
        store = self.store
        with store._lock, store._conn as db:
            store._require_open()
            db.execute('BEGIN')
            params = dict(scope=_scope(db, owner), now=utc_iso(), eid=int(filename[1:]))
            rows = db.execute(f"""SELECT r.id,e.name,r.event_start,r.created_time
                {_MEMBERS} AND e.id=:eid""", params).fetchall()
            if not rows:
                raise ValueError('event not found in current scope')
            times = event_times(store, rows)
            rows.sort(key=lambda r: (times[r['id']], r['created_time'], r['id']))
            atoms = {a.id: a for a in store.get_many([r[0] for r in rows])}
            ordered = [atoms[r[0]] for r in rows]
            titles = [a.scene_name or 'general' for a in ordered]
            name = rows[0][1] if rows[0][1] in titles else titles[0]
            lines = ['# ' + _label(name)]
            for atom in ordered:
                stamp = atom.event_start or datetime.fromtimestamp(
                    times[atom.id], store.calendar_zone).strftime('记录于 %Y-%m-%d')
                if atom.event_end:
                    stamp += ' 至 ' + atom.event_end
                lines.append(f'- {stamp} | {atom.content}')
            return '\n'.join(lines), ordered
