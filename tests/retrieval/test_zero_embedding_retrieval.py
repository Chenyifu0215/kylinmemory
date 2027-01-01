"""Local retrieval invariants, including ambiguous IDs and multiple writers."""
from contextlib import closing
from datetime import datetime, timezone


from kylinmemory.atom.models import Atom
from kylinmemory.atom.storage import AtomStore
from kylinmemory.conversation.evidence import MemoryDB
from kylinmemory.retrieval.packer import pack_context
from kylinmemory.retrieval.temporal import parse_temporal_cue, temporal_match_bonus
from kylinmemory.runtime import MemorySystem


SCOPE = dict(team_id='team', agent_id='bot', user_id='owner', task_id='', session_id=None,
             exact_scope=True)


def fact(content, **kwargs):
    fields = dict(teamId='team', agentId='bot', userId='owner',
                  priority=75, type='fact', content=content)
    return Atom.from_mapping({**fields, **kwargs})


def capture(db, session, text, **overrides):
    key = f"{session}-{overrides}"
    values = {**SCOPE, 'session_id': session, **overrides}
    db.capture_l0_records(key, [dict(values, id=9, timestamp=1700000000000,
                                     role='user', content=text)])


def test_keywords_aliases_precedence_and_replacement(tmp_path):
    with closing(AtomStore(tmp_path, embedding={'mode': 'remote'})) as store:
        a = fact('早餐不加奶', aliases=['美式'], tags=['饮料'], keywords=['咖啡'], entities=['KylinMemory'])
        b = fact('例会提及 KylinMemory')
        store.upsert_many([b, a])
        assert store.search('kylinmemory')[0].id == a.id
        assert store.search('KylinMem')[0].id == a.id
        for term in ['美式', '饮料', '咖啡', '早餐']:
            assert store.search(term)[0].id == a.id
        store.atomic_update(a.id, {'content': '只喝乌龙茶', 'keywords': ['乌龙']})
        assert store.search('咖啡') == []
        assert store.search('乌龙')[0].id == a.id
        assert store.delete(a.id) and not store.search('乌龙')


def test_l0_upgrade_and_source_identity(tmp_path):
    with closing(MemoryDB(tmp_path/'raw.db')) as db:
        for changes in [{}, {'team_id': 'other'}, {'user_id': 'other'},
                        {'agent_id': 'other'}, {'task_id': 'other'}]:
            capture(db, 'chat', 'ERR_9042', **changes)
        db._conn.execute('DROP TABLE l0_fts')
    with closing(MemoryDB(tmp_path/'raw.db')) as db, closing(AtomStore(tmp_path, l0_db=db)) as store:
        a = fact('重启连接池', source_message_ids=[9])
        b = fact('等待复核', source_message_ids=[10])
        store.upsert_many([a, b])
        hits, raw = store.search_bundle('ERR_9042', **SCOPE)
        assert [record.id for record, _ in hits] == [a.id]
        assert len(raw) == 1 and raw[0].message_id == 9
        assert not store.search_bundle('ERR_9042')[1]
        assert not store.search_bundle('ERR_9042', **{**SCOPE, 'session_id': 'different'})[1]
        assert not store.search_bundle('ERR_9042', as_of='2020-01-01T00:00:00Z', **SCOPE)[1]
        assert 'ERR_9042' in pack_context(hits, l0_hits=raw)
        assert len(pack_context(hits, l0_hits=raw, max_context_chars=58)) <= 58
        store.expire(a.id)
        assert store.search_bundle('ERR_9042', **SCOPE) == ([], [])


def test_cache_does_not_leak_mutations_or_hide_other_connections(tmp_path):
    with closing(AtomStore(tmp_path)) as reader, closing(AtomStore(tmp_path)) as writer:
        writer.upsert(fact('细节已确认', keywords=['回归']))
        first = reader.search('回归')
        first[0].keywords.clear()
        assert reader.search('回归')[0].keywords == ['回归']
        assert not reader.search('可见性')
        writer.upsert(fact('可见性测试'))
        assert reader.search('可见性')
        for n in range(135):
            reader.search(f'nohit{n}')
        assert len(reader.engine._cache) <= 128


def test_raw_cache_and_runtime_context(tmp_path):
    cfg = {'memory': {'atom': {'enabled': True}}, 'user_profile': {'enabled': False}}
    with MemorySystem(tmp_path, config=cfg, session_id='chat', agent_context='capture_only') as mem:
        assert not mem.context('ERR_LIME_731')['recall']
        mem.observe('追踪 ERR_LIME_731')
        assert 'ERR_LIME_731' in mem.context('ERR_LIME_731')['recall']
        assert mem.recall('ERR_LIME_731') == []


def test_temporal_intent_and_no_broad_relative_channel(tmp_path):
    cue = parse_temporal_cue('2026年3月的路线')
    assert '2026-03' in cue.explicit_dates
    item = fact('京都', event_start='2026-03-02T00:00:00Z')
    assert temporal_match_bonus(item, parse_temporal_cue('昨天'),
                                datetime(2026, 3, 3, tzinfo=timezone.utc)) > 0
    with closing(AtomStore(tmp_path)) as store:
        store.upsert(item)
        assert store.search('2026-03')[0].id == item.id
        assert not store.search('最近有什么维修记录')


def test_p2_uses_only_current_hints_and_fails_open(tmp_path):
    seen = []

    def model(query, **hints):
        seen.append(hints)
        return ['茶叶']

    with closing(AtomStore(tmp_path, assist_fn=model)) as store:
        store.upsert_many([fact('茶叶储存', entities=['龙井'], scene_name='茶室'),
                           fact('隐藏实体', userId='second', entities=['密室'], scene_name='私人')])
        assert not store.search('泡饮', **SCOPE) and not seen
        store.retrieval['llm_assist'] = {'enabled': True}
        assert store.search('龙井', **SCOPE) and not seen
        assert store.search_scored('泡饮', **SCOPE)[0][1]['assist_triggered']
        assert seen == [dict(scene_hints=['茶室'], entity_hints=['龙井'])]
        store.engine.assist_fn = lambda *a, **k: (_ for _ in ()).throw(TimeoutError())
        assert store.search('无关', **SCOPE) == []


def test_external_channel_cannot_bypass_scope(tmp_path):
    class Misconfigured:
        name, weight = 'bad', 2

        def search(self, *args, **kwargs):
            return [(fact('其他用户', userId='other'), 1),
                    (fact('已失效', valid_until='2010-01-01T00:00:00Z'), 1)]

    with closing(AtomStore(tmp_path, extra_channels=[Misconfigured()])) as store:
        assert not store.search('示例', **SCOPE)


def test_local_dedup_preserves_numeric_changes(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        store.upsert_many([fact('桌面服务监听端口 8080'), fact('桌面服务监听端口 8080！'),
                           fact('桌面服务监听端口 8081')])
        assert len(store.search('桌面服务', limit=5)) == 2
        assert store.duplicate_candidates(team_id='team', user_id='owner', agent_id='bot',
                                          task_id='')['status'] == 'review'


def test_duplicate_review_scope_and_caps(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        items = [fact('同一条可供复核的记录') for _ in range(15)]
        store.upsert_many(items + [fact('无权限', userId='other'), fact('其他任务', taskId='t')])
        store.expire(items[0].id)
        filters = dict(team_id='team', agent_id='bot', user_id='owner', task_id='')
        report = store.duplicate_candidates(**filters)
        assert report['scanned'] == 14 and len(report['pairs']) == 91
        assert not report['truncated']
        store.upsert_many([fact('同一条可供复核的记录') for _ in range(245)])
        report = store.duplicate_candidates(**filters)
        assert report['truncated'] and report['scanned'] == 256 and len(report['pairs']) == 100
        assert store.get(items[0].id).valid_until


def test_assist_reuses_client_without_extra_extraction(tmp_path):
    calls = []

    def client(**kwargs):
        calls.append(kwargs)
        return {'choices': [{'message': {'content': '["车票"]'}}]}

    with closing(AtomStore(tmp_path, retrieval={'llm_assist': {'enabled': True}},
                           main_runtime={'call_llm': client})) as store:
        store.upsert(fact('车票改签'))
        assert store.search('乘车安排', **SCOPE)
        assert len(calls) == 1
        assert not store.search('乘车安排', mode='fts', **SCOPE)
        assert len(calls) == 1


def test_optional_keywords_do_not_reappear_after_reindex_or_learning(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        item = fact("KylinMemory supports backups", entities=["KylinMemory"],
                    keywords=[" KYLINMEMORY "], aliases=["ＫｙｌｉｎＭｅｍｏｒｙ"])
        assert not item.keywords
        store.upsert(item)
        assert store._conn.execute("SELECT keywords_json FROM l1_records").fetchone()[0] is None
        assert "keywords" not in store.get(item.id).as_dict()
        with store._conn as db:
            db.execute("DELETE FROM retrieval_versions WHERE layer='l1'")

    with closing(AtomStore(tmp_path)) as store:
        def keyword_hits():
            return store._conn.execute(
                "SELECT count(*) FROM l1_fts WHERE l1_fts MATCH 'keywords:backups'"
            ).fetchone()[0]

        assert keyword_hits() == 0
        assert store.search("backups")[0].id == item.id
        assert not store.append_keywords(item.id, ["kylinmemory"])
        assert store.append_keywords(item.id, ["ＫｙｌｉｎＭｅｍｏｒｙ", "recovery"])
        assert store.get(item.id).keywords == ["recovery"]
        assert keyword_hits() == 0
        assert store.search("recovery")[0].id == item.id


def test_keyword_dedup_keeps_body_terms_and_longer_phrases(tmp_path):
    with closing(AtomStore(tmp_path)) as store:
        item = fact("星桥支持增量备份", entities=["星桥"], keywords=["星桥", "增量备份"],
                    tags=["星桥备份"], aliases=["星桥", "恢复"])
        store.upsert(item)
        assert store.get(item.id).keywords == ["增量备份", "星桥备份", "恢复"]
        store.atomic_update(item.id, {"entities": ["星桥", "恢复"]})
        assert store.get(item.id).keywords == ["增量备份", "星桥备份"]
        store.atomic_update(item.id, {"keywords": []})
        assert store._conn.execute("SELECT keywords_json FROM l1_records").fetchone()[0] is None


def test_ambiguous_message_never_links_or_deletes_another_session(tmp_path):
    from kylinmemory.pipeline.manager import MemoryPipelineManager

    with closing(MemoryDB(tmp_path/'raw.db')) as db, closing(MemoryPipelineManager(tmp_path, l0_db=db)) as pipeline:
        store = pipeline.atoms
        capture(db, 'first', 'ERR_COBALT')
        atom = store.upsert(fact('连接池', source_message_ids=[9]))
        assert db.read_user_evidence(atom)[0]['session_id'] == 'first'
        assert store.search('连接池', session_id='first', include_l0=False)
        capture(db, 'second', 'ERR_BASALT')
        assert db.read_user_evidence(atom)[0]['session_id'] == 'first'
        assert store.search_bundle('ERR_BASALT', **SCOPE)[1][0].message_id != 9
        assert store.search('连接池', session_id='first', include_l0=False)
        assert not store.search_bundle('ERR_BASALT', **SCOPE)[0]
        assert pipeline.delete_session('second') == 0
        assert pipeline.delete_session('first') == 1
        assert not store.get(atom.id)


def test_session_deletion_requires_all_sources_and_matches_scope(tmp_path, l0_db, link_source):
    from kylinmemory.pipeline.manager import MemoryPipelineManager

    with closing(MemoryPipelineManager(tmp_path, l0_db=l0_db)) as pipeline:
        first = link_source(fact('第一条'), 'one')
        second = link_source(fact('第二条'), 'two')
        mixed = fact('混合来源', source_message_ids=[1, 2])
        missing = fact('无来源')
        store = pipeline.atoms
        store.upsert_many([first, second, mixed, missing])
        assert not l0_db.read_user_evidence(mixed)
        assert pipeline.delete_session('one', user_id='other') == 0
        assert pipeline.delete_session('one', user_id='owner') == 1
        assert not store.get(first.id)
        assert all(store.get(a.id) for a in (second, mixed, missing))


def test_skip_rewrite_only_for_sufficient_user_evidence(tmp_path):
    from unittest.mock import Mock
    from kylinmemory.retrieval.channels import L0Hit
    from kylinmemory.retrieval.engine import _answered_by_source

    def row(body, role='user'):
        return L0Hit(1, 'chat', role, body, 1, 1.)

    query = 'alpha beta gamma delta'
    assert _answered_by_source(query, [row('alpha beta gamma')])
    assert not _answered_by_source(query, [row('alpha beta'), row('gamma delta')])
    assert not _answered_by_source(query, [row(query, 'assistant')])

    rewrite = Mock(return_value=[])
    with closing(MemoryDB(tmp_path/'raw.db')) as db, closing(AtomStore(
        tmp_path, l0_db=db, assist_fn=rewrite, retrieval={'llm_assist': {'enabled': True}}
    )) as store:
        capture(db, 'chat', '压测结果是 412ms')
        assert store.search_bundle('压测 412ms', **SCOPE)[1]
        rewrite.assert_not_called()
        store.search_bundle('压测 987ms', **SCOPE)
        store.search_bundle('压测 412ms', **dict(SCOPE, user_id='other'))
        assert rewrite.call_count == 2
