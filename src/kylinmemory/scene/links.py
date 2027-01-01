"""Maintain L2 references inside the L1 write transaction."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS l2_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id INTEGER NOT NULL REFERENCES l1_scopes(scope_id),
    name TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS l2_scope ON l2_events(scope_id);
CREATE TABLE IF NOT EXISTS l2_event_atoms (
    event_id INTEGER NOT NULL REFERENCES l2_events(id) ON DELETE CASCADE,
    atom_id TEXT NOT NULL REFERENCES l1_records(id) DEFERRABLE INITIALLY DEFERRED,
    PRIMARY KEY(event_id, atom_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS l2_by_atom ON l2_event_atoms(atom_id,event_id);
"""


def relink(db, old, new=None):
    """A deferred FK preserves links across same-ID INSERT OR REPLACE writes."""
    events = db.execute('SELECT event_id FROM l2_event_atoms WHERE atom_id=?', (old,)).fetchall()
    for (eid,) in events:
        if new and old != new:
            db.execute("""INSERT OR IGNORE INTO l2_event_atoms
                SELECT e.id,r.id FROM l2_events e JOIN l1_records r USING(scope_id)
                WHERE e.id=? AND r.id=?""", (eid, new))
        if old != new:
            db.execute('DELETE FROM l2_event_atoms WHERE event_id=? AND atom_id=?', (eid, old))
        # Drop a withdrawn title when its last source disappears.
        titles = db.execute("""SELECT coalesce(nullif(r.scene_name,''),'general') AS title
            FROM l2_event_atoms l JOIN l1_records r ON r.id=l.atom_id
            JOIN l2_events e ON e.id=l.event_id AND e.scope_id=r.scope_id
            WHERE e.id=? ORDER BY (title=e.name) DESC,r.created_time,r.id LIMIT 1""", (eid,)).fetchone()
        if titles:
            db.execute('UPDATE l2_events SET name=? WHERE id=? AND name<>?', (titles[0], eid, titles[0]))
        else:
            db.execute('DELETE FROM l2_events WHERE id=?', (eid,))
