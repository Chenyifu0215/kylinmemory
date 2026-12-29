"""Bounded SQLite associations and personalized ranking for Atom retrieval."""
from collections import defaultdict
from math import log2


SCHEMA = """
CREATE TABLE IF NOT EXISTS l1_entities (
  atom_id TEXT NOT NULL, entity TEXT NOT NULL, entity_type TEXT NOT NULL,
  PRIMARY KEY(atom_id, entity, entity_type)
);
CREATE INDEX IF NOT EXISTS l1_entities_lookup ON l1_entities(entity, entity_type);
CREATE TABLE IF NOT EXISTS l1_edges (
  src_id TEXT NOT NULL, dst_id TEXT NOT NULL, relation TEXT NOT NULL,
  weight REAL NOT NULL, created_time TEXT NOT NULL, PRIMARY KEY(src_id, dst_id, relation)
);
CREATE INDEX IF NOT EXISTS l1_edges_dst ON l1_edges(dst_id);
"""


RELATIONS = {"RELATES_TO", "CAUSES", "PART_OF"}


def associate(conn, atom, targets):
    conn.execute('DELETE FROM l1_entities WHERE atom_id=?', (atom.id,))
    conn.execute('DELETE FROM l1_edges WHERE src_id=? AND relation=?', (atom.id, 'RELATES_TO'))
    scope = (atom.teamId, atom.userId, atom.agentId, atom.taskId)
    neighbors = defaultdict(float)
    entities = list(dict.fromkeys(atom.entities))
    for entity in entities:
        # A single window counts all scoped mentions before the top-12 limit.
        rows = conn.execute("""
            SELECT r.id, count(*) OVER ()
            FROM l1_entities e JOIN l1_records r ON r.id=e.atom_id
            WHERE e.entity=? AND r.team_id=? AND r.user_id=? AND r.agent_id=? AND r.task_id=?
            ORDER BY r.updated_time DESC, r.id LIMIT 12
        """, (entity, *scope))
        for target, degree in rows:
            neighbors[target] = max(neighbors[target], 1 / (1 + log2(1 + degree)))
    conn.executemany("INSERT INTO l1_entities VALUES (?, ?, 'mention')",
                     ((atom.id, entity) for entity in entities))
    neighbors.pop(atom.id, None)
    strongest = sorted(neighbors, key=lambda uid: (-neighbors[uid], uid))[:60]
    links = {(uid, 'RELATES_TO'): neighbors[uid] for uid in strongest}
    for target, relation in targets[:20]:
        if relation in RELATIONS:
            links[target, relation] = 1.0
    if not links:
        return
    ids = sorted({target for target, _ in links})
    params = ",".join("?" for _ in ids)
    allowed = {row[0] for row in conn.execute(
        f"SELECT id FROM l1_records WHERE id IN ({params}) AND team_id=? AND user_id=? AND agent_id=? AND task_id=?",
        (*ids, *scope),
    )}
    allowed.discard(atom.id)
    conn.executemany(
        "INSERT OR IGNORE INTO l1_edges VALUES (?, ?, ?, ?, ?)",
        ((atom.id, target, relation, links[target, relation], atom.updatedAt)
         for target, relation in sorted(links) if target in allowed),
    )


def _neighbors(conn, frontier, valid_at, *, lightweight=False):
    """Stream edges in original frontier order so the global node cap is stable."""
    from itertools import groupby

    columns = ("r.id,r.team_id,r.user_id,r.agent_id,r.task_id,r.session_id,r.type,"
               "r.created_time,r.valid_from,r.valid_until" if lightweight else "r.*")
    for offset in range(0, len(frontier), 200):
        part = frontier[offset:offset + 200]
        values = ",".join(f"({i},?)" for i in range(len(part)))
        rows = conn.execute(f"""
            WITH anchors(pos, node) AS (VALUES {values}),
            adjacent AS (
                SELECT pos, node, dst_id AS neighbor, weight
                FROM anchors JOIN l1_edges ON src_id=node WHERE created_time<=?
                UNION ALL
                SELECT pos, node, src_id, weight
                FROM anchors JOIN l1_edges ON dst_id=node WHERE created_time<=?
            )
            SELECT {columns}, a.weight, a.node AS anchor
            FROM adjacent a JOIN l1_records r ON r.id=a.neighbor
            ORDER BY a.pos, a.weight DESC, r.id
        """, (*part, valid_at, valid_at))
        yield from groupby(rows, key=lambda row: row["anchor"])


def expand(conn, seeds, allowed, valid_at, size=128, *, lightweight=False):
    """Expand two hops, filtering each endpoint before traversing it."""
    nodes = dict(seeds)
    edges = defaultdict(dict)
    frontier = list(nodes)
    for _ in range(2):
        following = []
        for node, rows in _neighbors(conn, frontier, valid_at, lightweight=lightweight):
            for row in rows:
                key = row['id']
                if key not in nodes:
                    if len(nodes) >= size:
                        continue
                    atom = allowed(row)
                    if atom is None:
                        continue
                    nodes[key] = atom
                    following.append(key)
                edges[node][key] = edges[key][node] = row['weight']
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
