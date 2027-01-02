"""Bounded entity, topic and scene evidence for a single retrieval pass."""
from collections import defaultdict
from datetime import timezone
from math import log2
import json
import re

from kylinmemory.scene.timing import compatible_periods, event_period, event_times
from .graph import _relevance
from .tokenizer import build_fts_match, independent_terms, search_terms


INTERSECTION_WEIGHT = .85
_COLLECTION = re.compile(
    r"\b(?:both|how many|where (?:has|have)|what are|(?:what|which) (?!does\b)[a-z]{3,}s)\b"
    r"|哪些|哪几|分别|各自|列出|多少种|都(?:有|去过|做过|用过|参加过)", re.I)


def topic_terms(query, terms, matches, pool):
    """Keep the subject of a question even when its reply omits the speaker."""
    if len(matches) != 1:
        return 0, []
    mentions = next(iter(matches.values()))
    common = {name for degree, name in mentions if degree >= max(32, pool) and name in terms}
    if not common:
        return 0, []
    return len(common), independent_terms(query, terms, common)


def spread_scenes(ranked, query, size, calendar_zone=timezone.utc):
    """Let comparable evidence from distinct events compete for collection questions."""
    if size < 3 or len(ranked) < 3 or not _COLLECTION.search(query):
        return
    seen = {}
    distinct = 0
    repeats = []
    for pos, (atom, info) in enumerate(ranked):
        if not atom.scene_name or 'topic' not in info['channel_ranks']:
            continue
        scene = atom.teamId, atom.userId, atom.agentId, atom.taskId, atom.scene_name
        period = event_period(atom.event_start, atom.event_end, calendar_zone)
        # Different recorded dates can describe different outings under
        # one scene name. Without dates fall back to the scene itself.
        if scene not in seen or (period and seen[scene] and period not in seen[scene]):
            distinct += 1
        elif pos >= 2:
            repeats.append(info)
        dates = seen.setdefault(scene, set())
        if period:
            dates.add(period)
    if not repeats or distinct < 2:
        return
    for info in repeats:
        info['final_score'] *= .90
    ranked.sort(key=lambda pair: (-pair[1]['final_score'], pair[0].id))


def explicit_neighbors(conn, seeds, at, filters, limit):
    """Probe both edge indexes independently of entity matching."""
    where, args = filters
    rows = conn.execute(f"""
        WITH seeds AS (SELECT key AS pos,value AS id FROM json_each(?)),
        links AS (
            SELECT pos,dst_id AS target,relation FROM seeds CROSS JOIN l1_edges ON src_id=id
            WHERE created_time<=?
            UNION ALL
            SELECT pos,src_id,relation FROM seeds CROSS JOIN l1_edges ON dst_id=id
            WHERE created_time<=?
        )
        SELECT pos,r.id,relation FROM links CROSS JOIN l1_records r ON r.id=target
        WHERE {where}
        ORDER BY pos,relation='RELATES_TO',r.priority DESC,r.updated_time DESC,r.id LIMIT ?
    """, (json.dumps(seeds), at, at, *args, limit))
    return list(rows)


def shared_entity_neighbors(conn, seeds, filters, terms, cue, now, pool):
    """Discard hubs before joining their posting lists. Count at most 854 rows per scope."""
    where, args = filters
    limit = max(48, 2 * pool)
    rows = conn.execute(f"""
        WITH shared AS MATERIALIZED (
            SELECT e.entity,e.scope_id,c.mention_count AS degree,count(*) AS support
            FROM json_each(?) seed CROSS JOIN l1_entities e ON e.atom_id=seed.value
            CROSS JOIN l1_entity_counts c USING(entity,scope_id)
            WHERE c.mention_count BETWEEN 2 AND 128
            GROUP BY e.entity,e.scope_id
        ), bounds AS MATERIALIZED (
            SELECT s.scope_id, max(32,cast(0.15 * (SELECT count(*) FROM (
                SELECT 1 FROM l1_records WHERE scope_id=s.scope_id LIMIT 854
            )) AS integer)) AS max_degree
            FROM (SELECT DISTINCT scope_id FROM shared) s
        )
        SELECT r.id,r.content,r.priority,r.event_start,r.event_end,g.degree,g.support
        FROM shared g JOIN bounds b ON b.scope_id=g.scope_id AND g.degree<=b.max_degree
        CROSS JOIN l1_entities m ON m.entity=g.entity AND m.scope_id=g.scope_id
        CROSS JOIN l1_records r ON r.id=m.atom_id
        WHERE {where}
        ORDER BY g.degree,r.priority DESC,r.id LIMIT ?
    """, (json.dumps(seeds), *args, limit))
    chars = {ch for t in terms for ch in t if '\u3400' <= ch <= '\u9fff'}
    scores = defaultdict(float)
    for row in rows:
        if row['id'] not in seeds:
            weight = row['support'] / (1 + log2(row['degree']))
            scores[row['id']] += weight * _relevance(row, terms, chars, cue, now)
    return sorted(scores, key=lambda uid: (-scores[uid], uid))[:pool]


def entity_matches(conn, names, filters, scope):
    """Resolve exact entity names in one request, respecting time and session visibility."""
    where, args = filters
    matches = defaultdict(list)
    fields = [k for k in ('team_id', 'user_id', 'agent_id', 'task_id')
              if scope[k] or (scope['exact_scope'] and scope[k] is not None)]
    owners = ' AND '.join(f's.{k}=?' for k in fields) or '1'
    # The counts primary key starts with scope_id. Bind both columns per name.
    for name, sid, degree in conn.execute(f"""
        SELECT c.entity,c.scope_id,c.mention_count FROM l1_scopes s
        CROSS JOIN json_each(?) q
        CROSS JOIN l1_entity_counts c ON c.scope_id=s.scope_id AND c.entity=q.value
        WHERE {owners} AND EXISTS (
            SELECT 1 FROM l1_entities e CROSS JOIN l1_records r ON r.id=e.atom_id
            WHERE e.entity=c.entity AND e.scope_id=c.scope_id AND {where}
        )
    """, (json.dumps(names), *(scope[k] for k in fields), *args)):
        matches[sid].append((degree, name))
    return matches


def intersection(conn, matches, filters, terms, fts, pool):
    """Probe rarer lists first. Large intersections require independent lexical support."""
    where, args = filters
    scores = {}
    for sid, mentions in matches.items():
        if len(mentions) < 2:
            continue
        names = [name for _, name in sorted(mentions)]
        # At least one of any two matching entities is outside the largest list.
        # EXISTS probes the (atom_id, entity) key without aggregating all matches.
        params = (json.dumps(names[:-1]), sid, json.dumps(names))
        probe = """
            SELECT e.atom_id FROM json_each(?) q
            CROSS JOIN l1_entities e ON e.entity=q.value AND e.scope_id=?
            CROSS JOIN l1_records r ON r.id=e.atom_id
            WHERE EXISTS (SELECT 1 FROM l1_entities p WHERE p.atom_id=e.atom_id
                          AND p.entity IN (SELECT value FROM json_each(?)) AND p.entity!=e.entity)
        """
        candidates = set()
        # A LIMIT alone cannot bound a scan of two large disjoint lists.
        large = sum(n for n, _ in mentions) - max(n for n, _ in mentions) > 1024
        if not large:
            # One atom can appear once per driving list. Stop at the 65th unique ID.
            cap = 65 * (len(names) - 1)
            for (uid,) in conn.execute(probe + f" AND {where} LIMIT ?", (*params, *args, cap)):
                candidates.add(uid)
                if len(candidates) > 64:
                    large = True
                    break
        if large:
            entity_terms = {word for name in names for word in search_terms(name)}
            topic = [term for term in terms if term not in entity_terms and term not in names]
            if not topic or not fts:
                continue
            # Recheck all FTS finalists, never just an arbitrary prefix of the intersection.
            candidates = {row[0] for row in conn.execute("""
                SELECT r.id FROM json_each(?) f CROSS JOIN l1_records r ON r.id=f.value
                WHERE r.scope_id=? AND EXISTS (
                    SELECT 1 FROM l1_entities e WHERE e.atom_id=r.id
                    AND e.entity IN (SELECT value FROM json_each(?)) LIMIT 1 OFFSET 1
                ) AND EXISTS (SELECT 1 FROM l1_fts WHERE rowid=r.rowid AND l1_fts MATCH ?)
            """, (json.dumps(fts), sid, json.dumps(names), build_fts_match(topic)))}
        for uid in candidates:
            scores[uid] = fts.index(uid) if uid in fts else pool
    return sorted(scores, key=lambda uid: (scores[uid], uid))[:pool]


def scene_neighbors(store, seeds, filters):
    """Take two earlier and two later facts per seed using the archive clock."""
    where, args = filters
    rows = store._conn.execute(f"""
        WITH roots AS (
            SELECT s.key AS pos,l.event_id,a.scope_id
            FROM json_each(?) s CROSS JOIN l2_event_atoms l ON l.atom_id=s.value
            CROSS JOIN l1_records a ON a.id=l.atom_id
            WHERE NOT EXISTS (SELECT 1 FROM l2_event_atoms big WHERE big.event_id=l.event_id
                              LIMIT 1 OFFSET 64)
        )
        SELECT a.pos,r.id,r.event_start,r.event_end,r.created_time
        FROM roots a CROSS JOIN l2_event_atoms l ON l.event_id=a.event_id
        CROSS JOIN l1_records r ON r.id=l.atom_id AND r.scope_id=a.scope_id
        WHERE r.superseded_by IS NULL AND coalesce(r.forgotten,0)=0 AND {where}
    """, (json.dumps(seeds), *args)).fetchall()
    if not any(r['id'] != seeds[r['pos']] for r in rows):
        return []
    times = event_times(store, rows)
    periods = {r['id']: event_period(r['event_start'], r['event_end'], store.calendar_zone) for r in rows}
    sides = defaultdict(set)
    for row in rows:
        pos, uid = row['pos'], row['id']
        seed = seeds[pos]
        if uid == seed or seed not in times or not compatible_periods(periods[seed], periods[uid]):
            continue
        before = (times[uid], uid) < (times[seed], seed)
        sides[pos, before].add((abs(times[uid] - times[seed]), uid))
    ranked = [(rank, pos, distance, uid) for (pos, _), values in sides.items()
              for rank, (distance, uid) in enumerate(sorted(values)[:2])]
    return list(dict.fromkeys(item[-1] for item in sorted(ranked)))[:8]
