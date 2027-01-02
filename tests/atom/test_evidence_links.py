"""End-to-end source visibility on the three destructive conflict paths."""
from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.common.timestamps import utc_iso
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.pipeline.manager import MemoryPipelineManager

SCOPE = dict(team_id="team", user_id="owner", agent_id="bot", task_id="")


def record(content, mid, **kwargs):
    # Appointments are ongoing tasks with mergeable scheduling details.
    return Atom.from_mapping(dict(content=content, type="task", priority=80, source_message_ids=[mid],
                                  teamId="team", userId="owner", agentId="bot", **kwargs))


def save(manager, old, new, action, **kwargs):
    return manager._apply_decisions([(new, [old])], [
        dict(record_id=new.id, action=action, target_ids=[old.id], **kwargs)
    ])


def hidden(store):
    return store.engine.hidden_source_ids([101, 205, 309, 412], dict(SCOPE, exact_scope=True, valid_at=utc_iso()))


@pytest.fixture
def library(tmp_path):
    with closing(MemoryDB(tmp_path / "raw.db")) as db:
        for mid, text in [(101, "Counseling appointment with Melanie"), (205, "Counseling appointment on Friday"),
                          (309, "Confirmed again on Friday"), (412, "Changed to Saturday")]:
            sid = str(mid)
            db.capture_l0_records(sid, [dict(SCOPE, session_id=sid, role="user", id=mid,
                                            content=text, timestamp=1700000000000 + mid)])
        with closing(MemoryPipelineManager(tmp_path, l0_db=db)) as manager:
            yield manager, db


def test_merged_proof_survives_reconfirmation_cache_and_reopen(library, tmp_path):
    manager, db = library
    store = manager.atoms
    first = store.upsert(record("Caroline booked counseling appointment with Melanie", 101,
                                entities=["Melanie", "counseling", "oak", "elm", "cypress"],
                                keywords=["support", "friday"]))
    next_fact = record("Caroline booked counseling appointment on Friday", 205,
                       entities=["Friday", "Caroline"], keywords=["therapy", "oak"])
    combined = "Caroline booked counseling appointment with Melanie on Friday"
    merged, = save(manager, first, next_fact, "merge", merged_content=combined)
    assert merged.source_message_ids == [101, 205]
    assert merged.entities == ["caroline", "counseling", "cypress", "elm", "friday", "melanie", "oak"]
    assert merged.keywords == ["therapy", "support"]
    assert store.get(merged.id) == merged
    assert not hidden(store)
    assert [r["id"] for r in db.read_user_evidence(merged)] == [101, 205]
    assert not db.read_user_evidence(Atom.from_mapping(merged.as_dict()))
    assert not save(manager, merged, record(combined, 309), "skip")
    current = store.get(merged.id)
    assert current.source_message_ids == [101, 205, 309]
    assert not save(manager, current, record(combined, 309), "skip")
    assert store.get(merged.id) == current
    assert merged.id not in store.session_atom_ids("101") | store.session_atom_ids("205")
    assert not store.search("Melanie", session_id="101", **SCOPE)
    with closing(AtomStore(tmp_path, l0_db=db)) as other:
        for _ in range(2):
            hits, evidence = other.engine.qa_bundle("counseling", **SCOPE)
            assert hits[0][0].id == merged.id
            assert {h.message_id for h in evidence} == {101, 205, 309}
        assert other.search("cypress", **SCOPE)[0].id == merged.id
        assert other.expire(merged.id)
        assert hidden(other) == {101, 205, 309}
    assert not store.search_bundle("counseling", exact_scope=True, **SCOPE)[1]


def test_merge_chain_then_correction_does_not_revive_superseded_values(library):
    manager, db = library
    s = manager.atoms
    text = "Caroline booked counseling appointment on Friday"
    first = s.upsert(record(text, 101))
    second, = save(manager, first, record(text, 205), "merge", merged_content=text)
    third, = save(manager, second, record(text, 309), "merge", merged_content=text)
    assert [r["id"] for r in db.read_user_evidence(third)] == [101, 205, 309]
    assert not hidden(s)
    corrected, = save(manager, third, record(text.replace("Friday", "Saturday"), 412), "update")
    assert s.get(third.id).superseded_by == corrected.id
    assert corrected.source_message_ids == [412]
    assert hidden(s) == {101, 205, 309}
    assert [h.message_id for h in s.engine.qa_bundle("counseling", **SCOPE)[1]] == [412]
    assert s.get(first.id).source_message_ids == [101]


@pytest.mark.parametrize("method", ["expire", "delete"])
def test_forgotten_shared_source_wins_over_inherited_link(library, method):
    manager, _ = library
    s = manager.atoms
    text = "Caroline booked counseling appointment"
    first = s.upsert(record(text, 101))
    other = s.upsert(record("Sensitive detail about Melanie", 101))
    getattr(s, method)(other.id)
    merged, = save(manager, first, record(text, 205), "merge", merged_content=text)
    assert s.get(merged.id) and hidden(s) == {101}
    assert [h.message_id for h in s.engine.qa_bundle("counseling", **SCOPE)[1]] == [205]


def test_existing_source_does_not_prove_merge_or_cross_tenant_access(library):
    manager, db = library
    s = manager.atoms
    old = s.upsert(record("Caroline lives in Seattle", 101))
    current = s.upsert(record("Caroline lives in Denver", 101), replace_ids=[old.id])
    assert hidden(s) == {101}
    foreign = replace(record(current.content, 205), userId="someone")
    stored, = save(manager, current, foreign, "merge", merged_content=current.content)
    assert stored.source_message_ids == [205] and s.get(current.id) == current
    assert not db.read_user_evidence(stored)


def test_ambiguous_source_cannot_become_trusted_by_merging_or_confirming(library):
    manager, db = library
    text = "Caroline booked counseling appointment"
    old = manager.atoms.upsert(replace(record(text, 101), source_message_ids=[101, 205]))
    assert not db.read_user_evidence(old)
    new, = save(manager, old, record(text, 309), "merge", merged_content=text)
    assert new.source_message_ids == [309] and manager.atoms.get(old.id) == old
    assert not manager.atoms.confirm(new, source_message_ids=[101, 205])
    assert manager.atoms.get(new.id).source_message_ids == [309]


def test_primary_and_latest_proof_take_priority_with_a_tight_limit(library):
    manager, db = library
    text = "Caroline booked counseling appointment"
    current = manager.atoms.upsert(record(text, 101))
    for mid in (205, 309, 412):
        assert not save(manager, current, record(text, mid), "skip")
        current = manager.atoms.get(current.id)
    assert [r['id'] for r in db.read_user_evidence(current, limit=2)] == [101, 412]


def test_only_merge_preserves_both_edge_directions_and_historical_endpoints(library):
    manager, _ = library
    s = manager.atoms
    text = "Caroline booked counseling appointment"
    a, b = s.upsert_many([record("Office meeting", 11), record("Old address", 12)])
    old = s.upsert(record(text, 101), relations=[(a.id, "PART_OF"), (b.id, "RELATES_TO")])
    c = s.upsert(record("Call", 13), relations=[(old.id, "CAUSES")])
    s.expire(b.id)
    merged, = save(manager, old, record(text, 205), "merge", merged_content=text,
                   relations=[dict(target_id=old.id, relation="PART_OF")])
    edges = set(map(tuple, s._conn.execute("SELECT src_id,dst_id,relation FROM l1_edges")))
    assert (old.id, a.id, "PART_OF") in edges and (c.id, old.id, "CAUSES") in edges
    assert {e for e in edges if merged.id in e} == {
        (merged.id, a.id, "PART_OF"), (c.id, merged.id, "CAUSES")}
    updated, = save(manager, merged, record(text + " for Saturday", 412), "update")
    assert not s._conn.execute("SELECT 1 FROM l1_edges WHERE src_id=? OR dst_id=?",
                               (updated.id, updated.id)).fetchall()


def test_existing_source_schema_upgrade_does_not_trust_old_mixed_rows(tmp_path):
    with closing(sqlite3.connect(tmp_path / "memory.db")) as db:
        db.execute("CREATE TABLE l1_sources(atom_id TEXT,message_id INTEGER, PRIMARY KEY(atom_id,message_id)) WITHOUT ROWID")
        db.execute("INSERT INTO l1_sources VALUES('before',101)")
        db.commit()
    with closing(AtomStore(tmp_path)) as store:
        assert tuple(store._conn.execute("SELECT * FROM l1_sources").fetchone()) == ("before", 101, None)
