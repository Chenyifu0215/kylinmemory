"""Assistant statements are paired evidence, never assertions about the user."""
from contextlib import closing
from datetime import datetime, timezone

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.common.timestamps import utc_iso
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.retrieval.channels import L0Hit
from kylinmemory.retrieval.packer import pack_context
from kylinmemory.retrieval.qa_evidence import attributed_text, has_quantity, question_anchors

TENANT = dict(team_id="t", user_id="alice", agent_id="bot", task_id="")
START = 1700000000000


def test_named_speaker_does_not_own_the_listeners_actions():
    assert not attributed_text("Riley: Did you try pottery?", "riley")
    assert not attributed_text("Sam: I tried pottery.", "riley")
    assert attributed_text("Riley: I did pottery. Did you hike?", "riley") == "Riley: I did pottery."
    assert attributed_text("小李：我去爬山了。你参加陶艺课吗？", "小李") == "小李：我去爬山了。"


def test_followups_prioritize_question_not_small_talk():
    groups = [[L0Hit(i, 's', 'user', text, i, 0.)] for i, text in enumerate((
        'Riley: Pottery sounds great! What did you eat?',
        'Sam: Really? Which pottery class?',
    ), 1)]
    assert question_anchors(groups, {'pottery'}) == [2, 1]
    assert question_anchors(groups, set()) == [1, 2]


def test_dates_alone_do_not_count_as_quantities():
    assert not has_quantity("The class started on 2026-07-01.")
    assert not has_quantity("她于2026年7月1日报名。")
    assert has_quantity("Three times since 2026-07-01.")
    assert has_quantity("每季度一到两次。")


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


@pytest.mark.parametrize('rank', [4, 5, 8, 10])
@pytest.mark.parametrize('question,detail', [
    ('When did Alex start pottery?', 'Alex: I started pottery yesterday.'),
    ('How often does Alex do pottery?', 'Alex: I do pottery twice a week.'),
    ('小明什么时候学陶艺？', '小明：我上周开始学陶艺。'),
    ('小明每月上几次陶艺课？', '小明：我每月上两次陶艺课。'),
    ('Which pottery workshop?', 'The pottery workshop is Oak.'),
])
def test_qa_protects_primary_evidence_and_finds_a_missing_detail_in_one_query(store, rank, question, detail):
    db = store.l0_db
    hits = []
    for i in range(1, 12):
        content = detail if i == rank else f'Alex: I did something else yesterday at {i}.'
        if i == 11:
            content = 'Alex: I started pottery at a workshop yesterday and go twice a week.'
        say(db, i, 'user', content, sid=str(i))
        hits.append((fact(i, 'Pottery 陶艺' if i in (rank, 11) else 'Unrelated'), {}))
    # A single leading record with many confirmations must not crowd out ranks 2 and 3.
    for i in range(12, 17):
        say(db, i, 'user', f'Other confirmation {i}', sid='1')
    hits[0][0].source_message_ids.extend(range(12, 17))
    trace = []
    db._conn.set_trace_callback(trace.append)
    try:
        rows = store.engine._qa_evidence(question, hits, [], {}, False,
                                         dict(TENANT, valid_at=utc_iso(), exact_scope=True), None, 5)
    finally:
        db._conn.set_trace_callback(None)
    assert [row.message_id for row in rows] == [1, 2, 3, rank, 12]
    assert sum('FROM l0_conversations' in statement for statement in trace) == 1


def test_batch_sources_do_not_share_permissions_and_cannot_leak_through_tail(store):
    db = store.l0_db
    for i in range(1, 10):
        say(db, i, 'user', f'Pottery yesterday {i}', sid=str(i), **({'user_id': 'bob'} if i == 7 else {}))
    merged, invalid = fact(1, 'Merged'), fact(1, 'Invalid')
    for item in (merged, invalid):
        item.source_message_ids.append(2)
    merged._source_links = ((2, 'merge'),)
    outside = fact(3, 'Out of scope')
    outside.userId = 'bob'
    groups = db.read_user_evidence_batch([merged, invalid, outside, fact(7, 'Private')], **TENANT)
    assert [[row['id'] for row in group] for group in groups] == [[1, 2], [], [], []]
    forgotten = store.upsert(fact(6, 'Withdrawn proof'))
    store.expire(forgotten.id)
    hits = [(fact(i, 'Pottery'), {}) for i in (1, 2, 3, 6, 7, 9, 8)]
    rows = store.engine._qa_evidence('When did I do pottery?', hits, [], {}, False,
                                    dict(TENANT, valid_at=utc_iso(), exact_scope=True), at(8), 5)
    assert [row.message_id for row in rows] == [1, 2, 3, 8]


def test_qa_does_not_trade_project_details_for_an_unrelated_keyword_match(store):
    for mid, text in enumerate(['Pottery project', 'The first bowl', 'My design was inspired by waves',
                                'Second attempt', 'Pottery class', 'Another project',
                                'The colors and patterns on the curtains were beautiful'], 1):
        say(store.l0_db, mid, 'user', text)
    primary = fact(1, 'Pottery project')
    primary.source_message_ids.extend([2, 3, 4])
    hits = [(primary, {}), (fact(5, 'Pottery class'), {}), (fact(6, 'Art project'), {}),
            (fact(7, 'My new curtains'), {})]
    rows = store.engine._qa_evidence('Why choose these colors and patterns for the pottery project?',
                                    hits, [], {}, False, dict(TENANT, valid_at=utc_iso()), None, 5)
    assert [row.message_id for row in rows] == [1, 2, 3, 4, 5]


def test_unrequested_reply_matches_leave_room_for_three_primary_sources():
    from kylinmemory.retrieval.engine import _select_evidence
    users = [L0Hit(i, 's', 'user', str(i), i, 0.) for i in range(1, 9)]
    reply = L0Hit(9, 's', 'assistant', 'a reply', 9, 0.)
    chosen = _select_evidence(users[:5], {5: (users[4], reply)}, 5, False, sources=users[5:])
    assert chosen == users[:2] + users[5:]


@pytest.mark.parametrize('query,raw', [
    ('study', 'I studied there.'), ('sunrise', 'I saw the sun-rise.'),
    ('alpha42', 'The project is Alpha_42.'), ('陶艺', '我昨天上了陶艺课。'),
])
def test_supplement_prefilter_keeps_inflections_and_joined_terms(query, raw):
    from kylinmemory.retrieval.qa_evidence import prioritize_sources
    atoms = [fact(i, 'A paraphrase') for i in range(4)]
    rows = [[L0Hit(i, 's', 'user', text, i, 0.)] for i, text in enumerate(['one', 'two', 'three', raw])]
    result = prioritize_sources(query, atoms, rows, calendar_zone=timezone.utc)
    assert [r.message_id for r in result] == [0, 1, 2, 3]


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


def test_spare_slots_prefer_followups_to_questions_even_at_rank_ten(store):
    db = store.l0_db
    hits = []
    for mid in range(1, 12):
        text = f"Riley: tell me more {mid}" + ({4: "?", 10: "？", 11: "?"}.get(mid, ""))
        say(db, mid, "user", text, sid=str(mid))
        hits.append((fact(mid, f"Telescope project {mid}"), {}))
    for mid in (1, 2, 4, 10, 11):
        say(db, mid+20, "user", f"Taylor: detail {mid}", sid=str(mid))
    trace = []
    db._conn.set_trace_callback(trace.append)
    try:
        rows = store.engine._qa_evidence("Telescope", hits, [], {}, False,
                                         dict(TENANT, valid_at=utc_iso(), exact_scope=True), None, 5)
    finally:
        db._conn.set_trace_callback(None)
    assert [row.message_id for row in rows] == [1, 2, 3, 24, 30]
    assert len([sql for sql in trace if 'l0_conversations' in sql]) == 2


@pytest.mark.parametrize('query,summary,first,source', [
    ('What book did Jo recommend?', 'Jo liked "Frost River".', 'Jo recommended a book.',
     'Jo: I loved "Frost River". Highly recommend it!'),
    ('小林推荐哪本书？', '小林读过《秋江》。', '小林推荐了一本书。', '小林：我读了《秋江》，特别推荐。'),
])
def test_spare_slot_can_link_a_title_to_a_relation_omitted_from_its_summary(
        store, query, summary, first, source):
    for mid, text in enumerate(['First', 'Second', 'Third', 'An unrelated title', source], 1):
        say(store.l0_db, mid, 'user', text, sid=str(mid))
    hits = [(fact(i, first if i <= 3 else summary), {}) for i in range(1, 6)]

    def selected():
        rows = store.engine._qa_evidence(query, hits, [], {}, False,
                                         dict(TENANT, valid_at=utc_iso(), exact_scope=True), None, 5)
        return [row.message_id for row in rows]

    assert selected() == [1, 2, 3, 5]
    stale = store.upsert(fact(5, summary))
    store.expire(stale.id)
    assert selected() == [1, 2, 3]


def test_user_followup_probe_obeys_turn_boundaries_scope_and_clock(store):
    db = store.l0_db
    say(db, 2, "user", "Where did you travel?")
    say(db, 3, "user", "foreign", user_id="bob")
    say(db, 4, "user", "elsewhere", sid="other")
    say(db, 7, "user", "Venice", delta=5)
    say(db, 8, "user", "Next stop?", delta=5)
    say(db, 10, "assistant", "Suggestion")
    say(db, 11, "user", "This is a new question")
    say(db, 12, "user", "Not captured")
    say(db, 14, "user", "Later message")
    with db._conn:
        db._conn.execute("UPDATE messages SET recorded_at_ms=NULL WHERE id=12")
    questions = [8, 11, 2, 7, 3, 4]
    rows = db.read_adjacent_user_evidence([], questions=questions, **TENANT)
    assert [r.message_id for r in rows] == [7, 8]
    assert not db.read_adjacent_user_evidence([], questions=questions, **TENANT, cutoff_ms=START+4000)
    assert not db.read_adjacent_user_evidence([], questions=questions, **dict(TENANT, task_id="other"))


@pytest.mark.parametrize('hidden', [4, 8])
@pytest.mark.parametrize('action', ['delete', 'expire', 'replace'])
def test_a_hidden_question_or_followup_cannot_supply_tail_evidence(store, hidden, action):
    for mid in (1, 2, 3):
        say(store.l0_db, mid, 'user', f'Proof {mid}', sid=str(mid))
    say(store.l0_db, 4, 'user', 'What instrument?')
    say(store.l0_db, 8, 'user', 'Cello')
    hits = [(fact(mid, f'Music project {mid}'), {}) for mid in (1, 2, 3, 4)]

    def selected():
        rows = store.engine._qa_evidence('Music', hits, [], {}, False,
                                         dict(TENANT, valid_at=utc_iso(), exact_scope=True), None, 5)
        return [row.message_id for row in rows]

    stale = store.upsert(fact(hidden, 'Old detail'))
    assert selected() == [1, 2, 3, 8]
    if action == 'replace':
        store.upsert(fact(10, 'New detail'), replace_ids=[stale.id])
    else:
        getattr(store, action)(stale.id)
    assert selected() == [1, 2, 3]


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


def test_saturated_question_can_add_one_independent_user_quote_without_votes(store):
    db = store.l0_db
    say(db, 1, 'user', 'Riley does pottery')
    say(db, 2, 'user', 'Riley likes pottery')
    say(db, 3, 'assistant', 'I joined pottery yesterday')
    say(db, 4, 'user', 'Riley: I joined pottery yesterday')
    say(db, 5, 'user', 'Riley: I joined pottery last month')
    store.upsert_many([fact(1, 'Riley studies pottery'), fact(2, 'Riley makes pottery')])
    query = 'When did Riley join pottery?'
    scope = dict(TENANT, exact_scope=True)
    facts, rows, quality = store.search_with_quality(query, **scope)
    assert len(facts) == 2
    assert len(rows) == 1 and rows[0].role == 'user' and rows[0].message_id in (4, 5)
    assert store.search_with_quality(query, **scope, l0_limit=0) == (facts, [], quality)
    assert not store.search_bundle(query, **scope, types=['fact'])[1]
    assert not store.search_bundle(query, **scope, multi_hop=True)[1]
    assert not store.search_bundle(query, **TENANT)[1]
    _, evidence = store.engine.qa_bundle(query, limit=2, **TENANT)
    assert rows[0] in evidence and len(evidence) <= 5


@pytest.mark.parametrize('operation', ['expire', 'delete', 'replace'])
def test_saturated_question_does_not_revive_hidden_sources(store, operation):
    say(store.l0_db, 1, 'user', 'Riley: I joined pottery yesterday')
    store.upsert_many([fact(5, 'Riley likes pottery'), fact(6, 'Riley studies pottery')])
    old = store.upsert(fact(1, 'An unrelated summary'))
    query = 'When did Riley join pottery?'
    assert store.search_bundle(query, **TENANT, exact_scope=True)[1]
    if operation == 'replace':
        store.upsert(fact(9, 'A corrected summary'), replace_ids=[old.id])
    else:
        getattr(store, operation)(old.id)
    assert store.search_bundle(query, **TENANT, exact_scope=True)[1] == []
    assert store.engine.qa_bundle(query, limit=2, **TENANT)[1] == []


def test_direct_supplement_requires_a_visible_topic_and_respects_session_and_as_of(store):
    for i in (1, 2):
        say(store.l0_db, i, 'user', 'Riley: pottery')
        atom = fact(i, f'Riley likes pottery style {i}')
        atom.valid_from = at(0)
        store.upsert(atom)
    body = 'Riley: I joined pottery yesterday'
    say(store.l0_db, 3, 'user', body, sid='other')
    say(store.l0_db, 4, 'user', body, user_id='bob')
    say(store.l0_db, 5, 'user', body, task_id='other')
    say(store.l0_db, 6, 'user', 'Riley: I sang yesterday')
    say(store.l0_db, 7, 'user', body)
    opts = dict(TENANT, exact_scope=True, session_id='chat')
    query = 'When did Riley join pottery?'
    hits, rows = store.search_bundle(query, as_of=at(6), **opts)
    assert len(hits) == 2 and rows == []
    assert [r.message_id for r in store.search_bundle(query, as_of=at(7), **opts)[1]] == [7]


def test_overbroad_topic_never_uses_a_truncated_prefix_or_limits_verbatim_evidence(store, monkeypatch):
    from kylinmemory.conversation import evidence
    monkeypatch.setattr(evidence, '_MAX_INDEPENDENT_MATCHES', 2)
    db = store.l0_db
    for mid in range(1, 4):
        say(db, mid, 'user', f'Pottery class {mid}')
    assert not db.search_l0_scoped('pottery', topics={'pottery'}, **TENANT)
    assert len(db.search_l0_scoped('pottery', **TENANT)) == 3
    assert len(db.search_l0_scoped('pottery', topics={'pottery'}, as_of=at(2), **TENANT)) == 2


def test_independent_supplement_protects_the_only_proof_of_a_leading_fact(store):
    for i in range(1, 6):
        say(store.l0_db, i, 'user', f'Proof {i}')
    primary = fact(1, 'Pottery workshop')
    primary.source_message_ids.extend([2, 3])
    independent = L0Hit(6, 'chat', 'user', 'Pottery workshop yesterday', START, 1.)
    hits = [(primary, {}), (fact(4, 'Workshop'), {}), (fact(5, 'Pottery'), {})]

    def selected():
        rows = store.engine._qa_evidence('Pottery', hits, [], {}, False,
                                         dict(TENANT, valid_at=utc_iso(), exact_scope=True), None, 5,
                                         independent=independent)
        return [r.message_id for r in rows]

    assert selected() == [1, 2, 3, 4, 5]
    hits.pop()
    primary.source_message_ids.append(5)
    assert set(selected()) >= {1, 4, 6}
