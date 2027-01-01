"""Regression coverage for local ranking, index upgrades and optional cue learning."""
from contextlib import closing
from math import log2
from unittest.mock import Mock

import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.retrieval import graph
from kylinmemory.retrieval.temporal import parse_temporal_cue, temporal_match_bonus
from kylinmemory.retrieval.tokenizer import query_terms
from kylinmemory.runtime import MemorySystem
from tests.helpers import config

TENANT = dict(team_id="team", user_id="person", agent_id="bot", task_id="")
SCOPE = dict(**TENANT, exact_scope=True, session_id=None)
ASSIST = {"llm_assist": {"enabled": True, "learn_keywords": True}}


def fact(content, **kwargs):
    fields = dict(type="fact", priority=80, teamId="team", userId="person", agentId="bot",
                  content=content)
    return Atom.from_mapping({**fields, **kwargs})


@pytest.mark.parametrize("multi", [False, True])
def test_rare_subject_beats_saturated_name(tmp_path, multi):
    with closing(AtomStore(tmp_path, retrieval={"candidate_k": 8})) as store:
        target = fact("Mira studies meteorites", priority=60, entities=["Mira"])
        others = [fact(f"Mira writes log {n}", entities=["Mira"]) for n in range(13)]
        store.upsert_many([target, *others])
        hits = store.search_scored("Mira meteorite", **SCOPE, limit=4, multi_hop=multi)
        assert hits[0][0].id == target.id
        assert hits[0][1]["lexical_rank"] == 1
        assert "entity" not in hits[0][1]["channel_ranks"]
        direct = store.search_scored("Mira", **SCOPE)
        assert direct[0][1]["final_score"] > 0.03


def test_graph_weights_use_scoped_degree_before_top_k(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        common = [fact(f"item {n}", entities=["room"]) for n in range(14)]
        special = fact("special", entities=["room", "telescope"])
        outside = fact("other", entities=["room", "telescope"], taskId="other")
        store.upsert_many([*common, special, outside])
        new = fact("observation", entities=["room", "telescope"])
        store.upsert(new, relations=[(common[-1].id, "RELATES_TO")])
        assert dict(store._conn.execute("SELECT dst_id,weight FROM l1_edges")) == {common[-1].id: 1.0}
        _, rows = next(graph.neighbors(store._conn, [new.id], "2099"))
        weights = {row['id']: score for row, score in rows}
        assert outside.id not in weights
        explicit = weights.pop(common[-1].id)
        assert weights.pop(special.id) == pytest.approx(explicit * (.5 + 1 / (1 + log2(16))))
        assert len(weights) == 13
        assert all(w == pytest.approx(explicit / (1 + log2(16))) for w in weights.values())


def test_old_fts_rebuilt_once_for_both_layers(tmp_path):
    path = tmp_path / "raw.db"
    with closing(AtomStore(tmp_path)) as db, closing(MemoryDB(path)) as raw:
        db.upsert(fact("painted"))
        raw.capture_l0_records("key", [dict(**TENANT, session_id="chat", id=1, role="user",
                                          timestamp=1700000000000, content="painted")])
        for store, table, column in [(db, "l1_fts", "content"), (raw, "l0_fts", "body")]:
            with store._conn as conn:
                conn.execute("DROP TABLE retrieval_versions")
                conn.execute(f"INSERT INTO {table}({table}) VALUES('delete-all')" if table == "l0_fts"
                             else "DELETE FROM l1_fts")
                conn.execute(f"INSERT INTO {table}(rowid,{column}) VALUES (1,'painted')")
    with closing(AtomStore(tmp_path)) as db, closing(MemoryDB(path)) as raw:
        assert db.search("painting")[0].content == "painted"
        assert raw.search_l0_scoped("paint", **TENANT)[0].message_id == 1
        for store, migrate in [(db, db._migrate_search), (raw, raw._init_schema)]:
            before = store._conn.total_changes
            migrate()
            assert store._conn.total_changes == before
    assert {"study", "studied", "studies", "run", "running", "box", "boxes"} <= set(
        query_terms("studied studies running boxes"))


def test_bare_month_ignores_update_time_without_event_timestamps():
    cue = parse_temporal_cue("12月发生了什么？")
    item = fact("发布计划已确认")
    item.updatedAt = "2026-12-15T10:00:00Z"
    assert temporal_match_bonus(item, cue) == 0

    item.content = "12月发布新版本"
    assert temporal_match_bonus(item, cue) == .35


def test_month_without_year_does_not_widen_exact_date(tmp_path):
    item = fact("Conference on 21 March 2024", event_start="2025-02-01")
    assert temporal_match_bonus(item, parse_temporal_cue("March 21, 2024")) == .5
    assert temporal_match_bonus(item, parse_temporal_cue("2024-03-20")) == 0
    assert temporal_match_bonus(item, parse_temporal_cue("三月的会议")) == .35
    assert not parse_temporal_cue("We may march tomorrow").active
    assert not parse_temporal_cue("31 February 2023").active
    assert parse_temporal_cue("十一月和12月").months == ("-11", "-12")
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many([fact("Conference on 14 July 2024"), item])
        assert store.search("Conference in March")[0].id == item.id


def test_learned_terms_persist_without_changing_fact_or_losing_existing_tags(tmp_path):
    rewrite = Mock(return_value=["bicycle"])
    with closing(AtomStore(tmp_path, retrieval=ASSIST, assist_fn=rewrite)) as store:
        item = fact("bicycle", keywords=["road"], source_message_ids=[7])
        store.upsert(item)
        assert store.search("commute downtown", **SCOPE)[0].id == item.id
    with closing(AtomStore(tmp_path, retrieval=ASSIST, assist_fn=rewrite)) as db:
        hit = db.search("commute downtown", **SCOPE)[0]
        assert rewrite.call_count == 1
        assert hit.keywords == ["road", "commute", "downtown"]
        assert (hit.updatedAt, hit.source_message_ids) == (item.updatedAt, [7])
        assert not db.append_keywords(hit.id, ["COMMUTE"])
        db.atomic_update(hit.id, {"content": "changed"})
        assert not db.append_keywords(hit.id, ["unrelated"], expected=hit)
        assert not db.search("unrelated", allow_assist=False)


@pytest.mark.parametrize("query, scope", [
    ("commute", {}), ("commute", dict(SCOPE, include_superseded=True)),
    ("commute", dict(SCOPE, as_of="2099-01-01T00:00:00Z")),
    ("commute", dict(SCOPE, allow_learning=False)), ("commute name@example.com", SCOPE),
])
def test_rewrite_without_learning(tmp_path, query, scope):
    with closing(AtomStore(tmp_path, retrieval=ASSIST, assist_fn=lambda *a, **kw: ["bicycle"])) as store:
        item = fact("bicycle")
        store.upsert(item)
        assert store.search(query, **scope)
        assert not store.get(item.id).keywords


def test_report_only_disallows_learning(tmp_path):
    settings = config()
    settings["memory"]["atom"]["retrieval"] = ASSIST
    with MemorySystem(tmp_path, config=settings, agent_context="report_only") as system:
        store = system.provider._pipeline.atoms
        item = fact("bicycle", teamId=system.team_id, userId=system.provider.user_key, agentId=system.agent_id)
        store.upsert(item)
        store.engine.assist_fn = lambda *a, **kw: ["bicycle"]
        assert system.recall("commute")
        assert not store.get(item.id).keywords


def test_l1_porter_rebuilds_revision_three_without_double_counting(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        item = store.upsert(fact("running happiness 天文观测", source_message_ids=[7]))
        with store._conn as db:
            db.execute("DROP TABLE l1_fts")
            db.execute("CREATE VIRTUAL TABLE l1_fts USING fts5(entities, keywords, scene_name, content)")
            db.execute("INSERT INTO l1_fts(rowid,content) VALUES (1,'running run happiness')")
            db.execute("UPDATE retrieval_versions SET tokenizer=3 WHERE layer='l1'")

    with closing(AtomStore(tmp_path)) as store:
        db = store._conn
        assert db.execute("SELECT tokenizer FROM retrieval_versions WHERE layer='l1'").fetchone()[0] == 4
        db.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(l1_fts, 'row')")
        assert db.execute("SELECT cnt FROM vocab WHERE term='run'").fetchone()[0] == 1
        assert store.get(item.id).source_message_ids == [7]
        for query in ("runs", "happy", "天文"):
            assert [hit.id for hit in store.search(query, **SCOPE, mode="fts")] == [item.id]
        before = db.total_changes
        store._migrate_search()
        assert db.total_changes == before
        assert store.delete(item.id)
        assert not store.search("happy", **SCOPE, mode="fts")


def test_l1_query_does_not_expand_manual_stems(tmp_path, monkeypatch):
    from kylinmemory.retrieval import engine

    match = Mock(wraps=engine.build_fts_match)
    monkeypatch.setattr(engine, "build_fts_match", match)
    with closing(AtomStore(tmp_path)) as store:
        store.upsert(fact("run outside"))
        assert store.search("running", **SCOPE, mode="fts")
        assert [call.args[0] for call in match.call_args_list] == [["running"]]
