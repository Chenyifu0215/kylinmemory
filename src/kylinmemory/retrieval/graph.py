"""Bounded SQLite associations and personalized ranking for Atom retrieval."""
from collections import defaultdict
from math import log2
from types import SimpleNamespace

from .temporal import temporal_match_bonus


SCHEMA = """
CREATE TABLE IF NOT EXISTS l1_entities (
  atom_id TEXT NOT NULL, entity TEXT NOT NULL,
  scope_id INTEGER NOT NULL REFERENCES l1_scopes(scope_id),
  PRIMARY KEY(atom_id, entity)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS l1_entities_lookup ON l1_entities(entity,scope_id,atom_id);
CREATE TABLE IF NOT EXISTS l1_edges (
  src_id TEXT NOT NULL, dst_id TEXT NOT NULL, relation TEXT NOT NULL,
  weight REAL NOT NULL, created_time TEXT NOT NULL, PRIMARY KEY(src_id, dst_id, relation)
);
CREATE INDEX IF NOT EXISTS l1_edges_dst ON l1_edges(dst_id);
"""


_HOP_CANDIDATES = 512
RELATIONS = {"RELATES_TO", "CAUSES", "PART_OF"}


def backfill_entity_stats(conn):
    """Rebuild missing scoped counts from the entity index."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='l1_entity_counts'").fetchone():
        return
    conn.execute("""CREATE TABLE l1_entity_counts (
        scope_id INTEGER NOT NULL REFERENCES l1_scopes(scope_id),
        entity TEXT NOT NULL, mention_count INTEGER NOT NULL, PRIMARY KEY(scope_id,entity)
    ) WITHOUT ROWID""")
    conn.execute("""CREATE TRIGGER entity_added AFTER INSERT ON l1_entities BEGIN
        INSERT INTO l1_entity_counts VALUES(NEW.scope_id,NEW.entity,1)
        ON CONFLICT DO UPDATE SET mention_count=mention_count+1;
    END""")
    conn.execute("""CREATE TRIGGER entity_removed AFTER DELETE ON l1_entities BEGIN
        UPDATE l1_entity_counts SET mention_count=mention_count-1
            WHERE scope_id=OLD.scope_id AND entity=OLD.entity;
        DELETE FROM l1_entity_counts WHERE mention_count=0
            AND scope_id=OLD.scope_id AND entity=OLD.entity;
    END""")
    conn.execute("""INSERT INTO l1_entity_counts
        SELECT scope_id,entity,count(*) FROM l1_entities GROUP BY scope_id,entity""")


def associate(conn, atom, targets, scope_id):
    """Index mentions once. Only explicit relationships belong in the edge table."""
    conn.execute('DELETE FROM l1_entities WHERE atom_id=?', (atom.id,))
    conn.executemany("INSERT INTO l1_entities(atom_id,entity,scope_id) VALUES (?,?,?)",
                     ((atom.id, entity, scope_id) for entity in dict.fromkeys(atom.entities)))
    links = {(target, relation): 1.0 for target, relation in targets[:20] if relation in RELATIONS}
    if not links:
        return
    ids = sorted({target for target, _ in links})
    params = ",".join("?" for _ in ids)
    allowed = {row[0] for row in conn.execute(
        f"SELECT id FROM l1_records WHERE id IN ({params}) AND scope_id=?",
        (*ids, scope_id),
    )}
    allowed.discard(atom.id)
    conn.executemany(
        "INSERT OR IGNORE INTO l1_edges VALUES (?, ?, ?, ?, ?)",
        ((atom.id, target, relation, links[target, relation], atom.updatedAt)
         for target, relation in sorted(links) if target in allowed),
    )


def inherit_edges(conn, previous, current, at):
    """Copy only live same-scope links in their original direction on a true merge."""
    for endpoint, other in (("src_id", "dst_id"), ("dst_id", "src_id")):
        conn.execute(f"""
            INSERT OR IGNORE INTO l1_edges({endpoint},{other},relation,weight,created_time)
            SELECT n.id,p.id,e.relation,e.weight,?
            FROM l1_edges e JOIN l1_records p ON p.id=e.{other}
            JOIN l1_records n ON n.id=? AND n.scope_id=p.scope_id
            WHERE e.{endpoint}=? AND e.created_time<=? AND p.id NOT IN (?,?)
              AND p.superseded_by IS NULL AND p.forgotten IS NOT 1
              AND julianday(coalesce(p.valid_from,p.created_time))<=julianday(?)
              AND (p.valid_until IS NULL OR julianday(p.valid_until)>julianday(?))
        """, (at, current, previous, at, previous, current, at, at))


def _relevance(row, terms, characters, cue, now):
    text = row['content'].casefold()
    matches = sum(term in text for term in terms)
    priority = 100 if row['priority'] == -1 else row['priority']
    # A Chinese bigram may straddle a word boundary, e.g. 种猫 vs 橘猫.
    partial = min(4, sum(ch in text for ch in characters))
    bonus = 0
    if cue and cue.active:
        fact = SimpleNamespace(content=text, event_start=row['event_start'], event_end=row['event_end'])
        bonus = temporal_match_bonus(fact, cue, now)
    return 1 + min(matches, 4) * .25 + partial * .04 + priority / 100 + bonus


def neighbors(conn, frontier, valid_at, *, filters=('1', ()), terms=(), cue=None, now=None):
    """Batch a hop. Read each shared entity once even when many seeds mention it."""
    if not frontier:
        return
    where, args = filters
    characters = {ch for term in terms for ch in term if '\u3400' <= ch <= '\u9fff'}
    # A busy entity may exceed the entire hop budget. Give matching text a
    # chance before truncating equal-priority rows by ID.
    hints = list(terms[:8])
    matches = ['(instr(lower(r.content),?)>0)' for _ in hints]
    if cue:
        for date in cue.explicit_dates[:2]:
            matches.append("(coalesce(r.event_start,'') LIKE ?)")
            hints.append(date + '%')
    match = ' + '.join(matches)
    values = ','.join(f'({i},?)' for i in range(len(frontier)))

    def batch(source, limit, tie=''):
        return f"""
            SELECT r.id,r.team_id,r.user_id,r.agent_id,r.task_id,r.type,r.content,r.priority,
                   r.created_time,r.valid_from,r.valid_until,r.event_start,r.event_end,
                   a.positions,a.degree,a.explicit_weight
            FROM {source} a JOIN l1_scoped_records r ON r.id=a.neighbor
            WHERE {where}
            ORDER BY a.degree,{tie}(r.priority=-1) DESC,r.priority DESC,r.id
            LIMIT {limit}
        """

    # A zero LIMIT skips the entire next stage. Count filtered rows, not
    # mentions, and keep all equal-degree ties in one sort within this snapshot.
    budget = str(_HOP_CANDIDATES)
    after_links = budget + ' - (SELECT count(*) FROM links)'
    remaining = after_links + ' - (SELECT count(*) FROM small)'
    rows = conn.execute(f"""
        WITH anchors(pos,node) AS (VALUES {values}),
        direct(positions,neighbor,degree,explicit_weight) AS (
            SELECT pos,dst_id,0,weight FROM l1_edges JOIN anchors ON src_id=node WHERE created_time<=?
            UNION ALL
            SELECT pos,src_id,0,weight FROM l1_edges JOIN anchors ON dst_id=node WHERE created_time<=?
        ),
        links AS ({batch('direct', budget)}),
        shared AS (
            SELECT e.entity,e.scope_id,group_concat(a.pos) AS positions,c.mention_count AS degree
            FROM anchors a JOIN l1_entities e ON e.atom_id=a.node
            JOIN l1_entity_counts c USING(entity,scope_id)
            WHERE c.mention_count>1 GROUP BY e.entity,e.scope_id
        ),
        mentions AS (
            SELECT g.positions,m.atom_id AS neighbor,g.degree,0 AS explicit_weight
            FROM shared g CROSS JOIN l1_entities m USING(entity,scope_id)
            WHERE g.degree<={budget}
        ),
        small AS ({batch('mentions', after_links)}),
        hubs AS (
            SELECT g.positions,m.atom_id AS neighbor,g.degree,0 AS explicit_weight
            FROM shared g CROSS JOIN l1_entities m USING(entity,scope_id)
            WHERE g.degree>{budget}
        ),
        busy AS ({batch('hubs', remaining, match + ' DESC,' if match else '')})
        SELECT * FROM links UNION ALL SELECT * FROM small UNION ALL SELECT * FROM busy
    """, (*frontier, valid_at, valid_at, *args, *args, *args, *hints))
    # Aggregate distinct shared terms. A direct model link always takes precedence.
    scores = defaultdict(dict)
    records = {}
    relevance = {}
    for row in rows:
        key = row['id']
        if key not in records:
            records[key] = row
            relevance[key] = _relevance(row, terms, characters, cue, now)
        degree = row['degree']
        contribution = 1 / (1 + log2(degree)) if degree else row['explicit_weight']
        for pos in str(row['positions']).split(','):
            node = frontier[int(pos)]
            if node == key:
                continue
            scores[node][key] = min(1.0, scores[node].get(key, 0) + contribution)
    for node in frontier:
        weights = scores[node]
        ranked = sorted(weights, key=lambda k: (-weights[k] * relevance[k], k))
        yield node, [(records[k], weights[k] * relevance[k]) for k in ranked]


def expand(conn, seeds, allowed, valid_at, size=128, *, filters=("1", ()), terms=(), cue=None, now=None):
    """Expand two hops, filtering each endpoint before traversing it."""
    nodes = dict(seeds)
    edges = defaultdict(dict)
    frontier = list(nodes)
    for _ in range(2):
        if not frontier:
            break
        following = []
        for node, rows in neighbors(conn, frontier, valid_at, filters=filters, terms=terms, cue=cue, now=now):
            for row, weight in rows:
                key = row['id']
                if key not in nodes:
                    if len(nodes) >= size:
                        continue
                    atom = allowed(row)
                    if atom is None:
                        continue
                    nodes[key] = atom
                    following.append(key)
                # When the reverse hop is evaluated it receives its own query score.
                edges[node][key] = weight
                edges[key].setdefault(node, weight)
                if len(edges[node]) >= 12:
                    break
        frontier = following
    start = {key: 1 / len(seeds) for key in seeds}
    ranks = start
    for _ in range(12):
        result = defaultdict(float)
        dangling = sum(score for key, score in ranks.items() if not edges[key])
        for key, score in start.items():
            result[key] = (0.2 + 0.8 * dangling) * score
        for key, score in ranks.items():
            total = sum(edges[key].values())
            for target, weight in edges[key].items():
                result[target] += 0.8 * score * weight / total
        ranks = result
    return [(nodes[key], ranks[key]) for key in sorted(ranks, key=lambda key: (-ranks[key], key)) if key not in seeds]
