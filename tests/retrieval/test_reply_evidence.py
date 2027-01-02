"""Assistant statements are paired evidence, never assertions about the user."""
from contextlib import closing
from datetime import datetime, timezone

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.retrieval.packer import pack_context

TENANT = dict(team_id="t", user_id="alice", agent_id="bot", task_id="")
START = 1700000000000


def say(db, mid, role, text, sid="chat", delta=None, **scope):
    payload = dict(dict(TENANT, **scope), id=mid, role=role, content=text, session_id=sid,
                   timestamp=START + (delta if delta is not None else mid) * 1000)
    db.capture_l0_records(sid, [payload])


def fact(mid, text):
    return Atom.from_mapping(dict(content=text, type="fact", priority=90, teamId="t",
                                  userId="alice", agentId="bot", source_message_ids=[mid]))


def at(n):
    return datetime.fromtimestamp(START / 1000 + n, timezone.utc).isoformat()


@pytest.fixture
def store(tmp_path):
    with closing(MemoryDB(tmp_path / "raw.db")) as db, closing(AtomStore(tmp_path, l0_db=db)) as store:
        yield store


@pytest.mark.parametrize("query", ["ERR_319", "What did you recommend for Saturn?",
                                   "What was your previous answer on Saturn?", "你上次推荐的 Saturn 呢？",
                                   "上次你说了什么？", "What was your last reply?"])
def test_question_and_reply_stay_together_without_becoming_facts(store, query):
    db = store.l0_db
    say(db, 2, "user", "A Saturn deployment issue", delta=1)
    say(db, 4, "user", "ERR_319 OTHER SESSION", sid="parallel", delta=1)
    say(db, 6, "assistant", "ERR_319 OTHER TASK", task_id="other", delta=2)
    say(db, 8, "assistant", "Try ERR_319 on the target", delta=1)
    say(db, 10, "assistant", "ERR_319 FOREIGN", user_id="bob")
    hits, raw = store.engine.qa_bundle(query, **TENANT)
    assert not hits
    if query == "ERR_319":
        # A direct lookup prioritizes matching user text.
        assert [h.message_id for h in raw] == [4, 2, 8]
    else:
        assert [(h.message_id, h.role) for h in raw[:2]] == [(2, "user"), (8, "assistant")]
    assert all(h.message_id in (2, 4, 8) for h in raw)
    assert db.read_user_evidence(fact(8, "not a user statement")) == []
    packed = pack_context(hits, query=query, l0_hits=raw)
    assert "[assistant #8] Try ERR_319" in packed and "[user #2]" in packed
    assert "OTHER TASK" not in packed and "FOREIGN" not in packed
    assert not store.list_scoped(team_id="t", user_id="alice")


def test_user_hit_survives_competing_assistant_pair_and_l1_sources(store):
    db = store.l0_db
    say(db, 1, "user", "My Arbor discount was 10%")
    say(db, 2, "user", "Plan my trip")
    say(db, 3, "assistant", "Check the Arbor discount for hotels")
    for i in range(4, 8):
        say(db, i, "user", f"Reference number {i}")
    store.upsert(Atom.from_mapping(dict(fact(4, "Arbor discount information").as_dict(),
                                         source_message_ids=[4, 5, 6, 7])))
    q = "Arbor discount"
    for _ in range(2):
        # The runtime and QA use different budgets even for an identical query.
        opts = dict(TENANT, exact_scope=True, limit=10, l0_limit=5)
        assert [h.message_id for h in store.search_bundle(q, **opts)[1]] == [1, 2, 3]
        hits, rows = store.engine.qa_bundle(q, **TENANT)
        assert [h.message_id for h in rows] == [1, 4, 5, 6, 7]
        assert "10%" in pack_context(hits, query=q, l0_hits=rows)
    assert [h.message_id for h in store.search_bundle(q, **dict(opts, l0_limit=2))[1]] == [1]
    assert [h.message_id for h in store.search_bundle(q, **dict(opts, l0_limit=1))[1]] == [1]


def test_only_complete_reply_pairs_fill_spare_qa_slots(store):
    db = store.l0_db
    say(db, 1, "user", "A separate question")
    say(db, 2, "assistant", "The museum has a Saturn model")
    for i in range(3, 7):
        say(db, i, "user", f"Saturn telescope observation {i}")
    # Four directly relevant user messages leave no space for an unrelated pair.
    rows = store.engine.qa_bundle("Saturn", **TENANT)[1]
    assert {h.message_id for h in rows} == {3, 4, 5, 6}
    # Asking for the old reply reverses that allocation.
    rows = store.engine.qa_bundle("What did you say about Saturn?", **TENANT)[1]
    assert [h.message_id for h in rows[:2]] == [1, 2]
    assert len(rows) == 5


def test_never_match_the_reply_to_a_different_question(store):
    db = store.l0_db
    say(db, 3, "user", "Something about Neptune")
    say(db, 7, "user", "A different question")
    say(db, 11, "assistant", "Try Vesta")
    say(db, 17, "user", "Another question")
    assert db.read_qa_turns([3], **TENANT) == {}
    rows = db.read_qa_turns([7, 11, 17], **TENANT)
    assert set(rows) == {7, 11}
    assert [h.message_id for h in rows[11]] == [7, 11]
    assert not store.search_bundle("Vesta", **TENANT, exact_scope=True, session_id="else")[1]
    assert not any(h.role == "assistant" for h in store.engine.qa_bundle("Neptune", **TENANT)[1])
    assert not store.search_bundle("Vesta", **TENANT, exact_scope=True, as_of=at(8))[1]
    assert [h.message_id for h in store.search_bundle("Vesta", **TENANT, exact_scope=True, as_of=at(11))[1]] == [7, 11]
    assert not db.read_qa_turns([11], **dict(TENANT, agent_id="other"))


def test_uncaptured_user_turn_is_a_boundary(store):
    db = store.l0_db
    say(db, 2, "user", "first question")
    say(db, 3, "user", "not captured")
    say(db, 4, "assistant", "cobalt")
    with db._conn:
        db._conn.execute("UPDATE messages SET recorded_at_ms=NULL WHERE id=3")
    assert not db.read_qa_turns([2, 4], **TENANT)
    assert not store.engine.qa_bundle("cobalt", **TENANT)[1]


@pytest.mark.parametrize("action", ["expire", "delete", "replace"])
@pytest.mark.parametrize("hidden", [2, 7])
def test_forgetting_either_endpoint_blocks_the_reply_even_from_cache(store, action, hidden):
    db = store.l0_db
    say(db, 2, "user", "Where do I live?")
    say(db, 7, "assistant", "South Kensington")
    anchor = store.upsert(fact(hidden, "address"))
    assert store.engine.qa_bundle("South Kensington", **TENANT)[1]
    if action == "replace":
        store.upsert(fact(10, "current location"), replace_ids=[anchor.id])
    else:
        getattr(store, action)(anchor.id)
    for query in ("South Kensington", "What did you say last time?", "What did you say about Kensington?"):
        assert all(h.role != "assistant" for h in store.engine.qa_bundle(query, **TENANT)[1])
        assert all(h.role != "assistant" for h in store.search_bundle(query, **TENANT, exact_scope=True)[1])


def test_explicit_reply_request_overrides_saturation_and_preserves_caps(store):
    db = store.l0_db
    say(db, 2, "user", "Saturn deployment problem")
    say(db, 7, "assistant", "Use canary rollout")
    store.upsert_many([fact(20 + i, f"Saturn deployment number {i}") for i in range(15)])
    query = "What did you suggest for Saturn deployment?"
    hits, raw = store.engine.qa_bundle(query, **TENANT, limit=2)
    assert len(hits) == 2
    assert [h.message_id for h in raw] == [2, 7]
    assert [h.message_id for h in store.search_bundle(
        query, **TENANT, exact_scope=True, limit=2, l0_limit=1)[1]] == [7]
    assert not store.search_bundle(query, **TENANT, exact_scope=True, limit=2, l0_limit=0)[1]
    assert not store.search_bundle(query, **TENANT, exact_scope=True, types=["fact"])[1]
    assert not store.search_bundle(query, **TENANT, exact_scope=False)[1]
