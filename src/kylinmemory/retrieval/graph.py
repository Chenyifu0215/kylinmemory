"""Bounded SQLite associations and personalized ranking for Atom retrieval."""
from collections import defaultdict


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
    neighbors = set()
    for entity in dict.fromkeys(atom.entities):
        neighbors.update(row[0] for row in conn.execute('''
            SELECT r.id FROM l1_entities e JOIN l1_records r ON r.id=e.atom_id
            WHERE e.entity=? AND r.team_id=? AND r.user_id=? AND r.agent_id=? AND r.task_id=?
            ORDER BY r.updated_time DESC, r.id LIMIT 12
        ''', (entity, *scope)))
        conn.execute('INSERT INTO l1_entities VALUES (?, ?, ?)', (atom.id, entity, 'mention'))
    neighbors.discard(atom.id)
    links = {(target, 'RELATES_TO') for target in sorted(neighbors)[:60]}
    links.update((target, relation) for target, relation in targets[:20] if relation in RELATIONS)
    for target, relation in sorted(links):
        if target == atom.id:
            continue
        row = conn.execute('SELECT team_id,user_id,agent_id,task_id FROM l1_records WHERE id=?', (target,)).fetchone()
        if row and tuple(row) == scope:
            conn.execute('INSERT OR IGNORE INTO l1_edges VALUES (?, ?, ?, ?, ?)',
                         (atom.id, target, relation, 1.0, atom.updatedAt))


def expand(conn, seeds, allowed, valid_at, size=128):
    """Expand two hops, filtering each endpoint before traversing it."""
    nodes = dict(seeds)
    edges = defaultdict(dict)
    frontier = list(nodes)
    for _ in range(2):
        following = []
        for node in frontier:
            for row in conn.execute('''
                SELECT r.*, e.weight FROM (
                    SELECT dst_id AS neighbor, weight FROM l1_edges WHERE src_id=? AND created_time<=?
                    UNION ALL
                    SELECT src_id AS neighbor, weight FROM l1_edges WHERE dst_id=? AND created_time<=?
                ) e JOIN l1_records r ON r.id=e.neighbor
                ORDER BY e.weight DESC, r.id
            ''', (node, valid_at, node, valid_at)):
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
