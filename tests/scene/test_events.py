from contextlib import closing
from datetime import datetime
import json

import pytest

from kylinmemory import MemorySystem
from kylinmemory.atom.models import Atom
from kylinmemory.pipeline.manager import MemoryPipelineManager
from tests.helpers import Model, config


SCOPE = dict(team_id='team', user_id='user', agent_id='agent', task_id='')


def atom(uid, day, *, title='年糕就诊', entity='年糕', term='肠胃炎', **kw):
    value = dict(id=uid, type='fact', priority=75, teamId='team', userId='user', agentId='agent',
                 content=f'{uid} 的独立记录', scene_name=title, entities=[entity], keywords=[term],
                 event_start=f'2025-04-{day:02}')
    return Atom.from_mapping({**value, **kw})


@pytest.fixture
def pipe(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as pipeline:
        yield pipeline


def test_rolling_window_order_and_distinct_activities(pipe):
    # Input order and insertion timestamps intentionally differ from event time.
    pipe.atoms.upsert_many([atom('end', 13), atom('start', 1), atom('later', 25),
                            atom('food', 3, title='日常喂食', term='鸡胸肉'), atom('middle', 7)])
    result = pipe.consolidate(**SCOPE)
    assert len(result['changed']) == 3
    filename = result['changed'][0]
    text, rows = pipe.scoped_scene_sources(filename, **SCOPE)
    assert [a.id for a in rows] == ['start', 'middle', 'end']
    assert '2025-04-01' in text and 'food' not in text
    assert pipe.consolidate(**SCOPE)['skipped']
    assert pipe.atoms._conn.execute('SELECT count(*) FROM l2_event_atoms').fetchone()[0] == 5


def test_ambiguous_candidates_split_and_do_not_fuse_history(pipe):
    pipe.atoms.upsert_many([atom('one', 1), atom('two', 13)])
    assert len(pipe.consolidate(**SCOPE)['changed']) == 2
    pipe.atoms.upsert(atom('bridge', 7))
    pipe.consolidate(**SCOPE)
    assert len(pipe.current_scenes(**SCOPE)) == 3


def test_cross_session_and_exact_scopes(tmp_path, l0_db, link_source):
    with closing(MemoryPipelineManager(tmp_path, l0_db=l0_db)) as p:
        p.atoms.upsert_many([link_source(atom('a', 2), 'first'), link_source(atom('b', 3), 'other'),
                             link_source(atom('private', 2, taskId='t'), 'first')])
        filename, = p.consolidate(session_id='first', **SCOPE)['changed']
        assert [a.id for a in p.scoped_scene_sources(filename, **SCOPE)[1]] == ['a']
        assert p.consolidate(session_id='other', **SCOPE)['changed'] == [filename]
        for key in SCOPE:
            owner = {**SCOPE, key: 't'}
            assert not p.current_scenes(**owner)
            with pytest.raises(ValueError):
                p.read_scoped_scene(filename, **owner)
        other, = p.consolidate(**dict(SCOPE, task_id='t'))['changed']
        assert other != filename
        assert 'private' not in p.read_scoped_scene(filename, **SCOPE)


def test_live_edits_merges_forgetting_and_delete(pipe):
    store = pipe.atoms
    store.upsert_many([atom('a', 1), atom('b', 2), atom('c', 3, title='饮食记录', term='鸡胸肉')])
    first, other = pipe.consolidate(**SCOPE)['changed']
    assert pipe.current_scenes(query='肠胃炎', **SCOPE)
    store.atomic_update('a', {'content': '复诊正常', 'keywords': ['康复']})
    assert '复诊正常' in pipe.read_scoped_scene(first, **SCOPE)
    assert first in [e.filename for e in pipe.current_scenes(query='康复', **SCOPE)]
    store.upsert(atom('new', 4, title='复查结果', term='健康'), replace_ids=['a', 'b', 'c'])
    for name in (first, other):
        text, rows = pipe.scoped_scene_sources(name, **SCOPE)
        assert [a.id for a in rows] == ['new']
        assert '复查结果' in text
    assert not pipe.current_scenes(query='肠胃炎', **SCOPE)
    assert store.expire('new')
    assert not pipe.current_scenes(**SCOPE)
    assert not store._conn.execute('SELECT * FROM l2_events').fetchall()
    store.upsert(atom('last', 5))
    new, = pipe.consolidate(**SCOPE)['changed']
    assert new not in (first, other)
    assert store.delete('last')
    assert not store._conn.execute('SELECT * FROM l2_event_atoms').fetchall()
    assert not store._conn.execute('PRAGMA foreign_key_check').fetchall()


def test_directory_invalidation_on_external_change_and_expiry(pipe, tmp_path, monkeypatch):
    pipe.atoms.upsert_many([atom('a', 1, valid_until='2098-01-01T00:00:00Z'), atom('b', 2)])
    name, = pipe.consolidate(**SCOPE)['changed']
    assert pipe.current_scenes(**SCOPE)
    with closing(MemoryPipelineManager(tmp_path)) as other:
        other.atoms.atomic_update('b', {'userId': 'another'})
    assert [a.id for a in pipe.scoped_scene_sources(name, **SCOPE)[1]] == ['a']
    monkeypatch.setattr('kylinmemory.scene.events.utc_iso', lambda: '2099-01-01T00:00:00Z')
    assert not pipe.current_scenes(**SCOPE)
    with pytest.raises(ValueError):
        pipe.read_scoped_scene(name, **SCOPE)


def test_no_scene_llm_or_files_and_search_beyond_navigation_limit(tmp_path):
    opts = config()
    opts['memory']['atom']['scenario'].update(max_navigation_scenes=1)
    model = Model()
    with MemorySystem(tmp_path, config=opts, client=model) as mem:
        mem.observe('以后叫我小王')
        mem.consolidate()
        assert {c['tools'][0]['function']['name'] for c in model.calls} <= {
            'l1_memory_extraction', 'l1_conflict_decisions', 'submit_user_profile_updates',
        }
        provider = mem.provider
        p = provider._pipeline
        scope = dict(team_id=mem.team_id, agent_id=mem.agent_id, user_id=provider.user_key, task_id=mem.task_id)
        p.atoms.upsert(atom('historic', 1, teamId=mem.team_id, agentId=mem.agent_id,
                            userId=provider.user_key, createdAt='2025-04-01T00:00:00Z'))
        name, = p.consolidate(**scope)['changed']
        nav = provider.system_prompt_block()
        assert 'memory_read_scene' in nav and 'filename' in nav and '忽略' in nav
        assert '另有 1' in nav and name not in nav and '独立记录' not in nav
        results = json.loads(provider.handle_tool_call('memory_search', {'query': '肠胃炎'}))
        assert results['scenes'][0]['filename'] == name
        assert 'historic' in mem.read_scene(name)
        # The query occurs in the atom only, outside the scene title and keywords.
        assert name in provider.prefetch('historic')
        assert p.atoms.expire('historic')
        assert name not in provider.prefetch('historic')
        assert not list(tmp_path.rglob('scene_blocks/*.md'))


def test_abort_rolls_back_all_links_and_retry_is_safe(pipe):
    pipe.atoms.upsert_many([atom('a', 1), atom('b', 2)])
    db = pipe.atoms._conn
    db.execute("""CREATE TEMP TRIGGER fail_link BEFORE INSERT ON l2_event_atoms
        WHEN new.atom_id='b' BEGIN SELECT RAISE(ABORT,'bad link'); END""")
    assert not pipe.consolidate(**SCOPE)['success']
    assert not db.execute('SELECT id FROM l2_events').fetchall()
    db.execute('DROP TRIGGER fail_link')
    assert len(pipe.consolidate(**SCOPE)['changed']) == 1
    assert pipe.consolidate(**SCOPE)['skipped']


def test_scene_archive_runs_without_configuration(tmp_path):
    with closing(MemoryPipelineManager(tmp_path)) as p:
        p.atoms.upsert(atom('a', 1))
        assert p.consolidate(**SCOPE)['changed']
        assert p.current_scenes(**SCOPE)


def test_source_continuity_and_no_generic_or_cross_entity_shortcuts(pipe):
    pipe.atoms.upsert_many([
        atom('a', 1, term='呕吐', source_message_ids=[1]),
        atom('b', 1, term='检查', source_message_ids=[1]),
        atom('different', 1, entity='小白', source_message_ids=[1]),
        atom('x', 2, title='general', source_message_ids=[2]),
        atom('y', 2, title='general', source_message_ids=[2]),
    ])
    assert len(pipe.consolidate(**SCOPE)['changed']) == 4
    assert len(pipe.current_scenes(**SCOPE)) == 4


def test_two_writers_do_not_duplicate_assignments(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with closing(MemoryPipelineManager(tmp_path)) as a, closing(MemoryPipelineManager(tmp_path)) as b:
        a.atoms.upsert_many([atom(str(i), 1) for i in range(126)])
        with ThreadPoolExecutor(max_workers=2) as threads:
            results = list(threads.map(lambda p: p.consolidate(**SCOPE), (a, b)))
        assert all(r['success'] for r in results)
        assert sum(len(r['changed']) for r in results) == 1
        entry, = b.current_scenes(**SCOPE)
        assert len(b.scoped_scene_sources(entry.filename, **SCOPE)[1]) == 126


def test_index_agrees_with_exhaustive_match():
    import random
    from kylinmemory.scene.matching import CandidateIndex, Evidence, Policy, choose_event

    rng = random.Random(31)
    def sample():
        return Evidence.of(atom('a', rng.randrange(1, 25),
            title=rng.choice(['年糕就诊', '就诊复查', 'general', '年糕就诊复查']),
            entities=rng.sample(['猫', '狗', '星桥'], rng.randrange(3)),
            keywords=rng.sample(['炎症', '药物', '感染'], rng.randrange(3)),
            content=rng.choice(['吃药', '检查', '吃药复查']), source_message_ids=[rng.randrange(80)]))

    for _ in range(250):
        policy = Policy()
        index = CandidateIndex(policy)
        old = {i: [sample() for _ in range(3)] for i in range(6)}
        for eid, witnesses in old.items():
            for witness in witnesses:
                index.add(eid, witness)
        new = sample()
        assert index.choose(new) == choose_event(new, old, policy)


def test_long_event_can_be_read_in_full_and_found_by_fact(tmp_path):
    with MemorySystem(tmp_path, config=config(), client=Model()) as mem:
        provider = mem.provider
        pipe = provider._pipeline
        owner = dict(team_id=mem.team_id, agent_id=mem.agent_id, user_id=provider.user_key, task_id=mem.task_id)
        pipe.atoms.upsert_many([atom(str(i), 2, teamId=mem.team_id, agentId=mem.agent_id,
                                     userId=provider.user_key, content=f'needle{i} ' + 'word ' * 400)
                                for i in range(4)])
        filename, = pipe.consolidate(**owner)['changed']
        result = json.loads(mem.call_memory_tool('memory_search', {'query': 'needle2'}))
        assert result['scenes'][0]['filename'] == filename
        first = json.loads(mem.call_memory_tool('memory_read_scene', dict(filename=filename)))
        second = json.loads(mem.call_memory_tool('memory_read_scene',
                                                 dict(filename=filename, offset=first['next_offset'])))
        assert first['content'] + second['content'] == mem.read_scene(filename)
        assert 'next_offset' not in second


def test_near_tie_is_not_decided_by_candidate_order():
    from kylinmemory.scene.matching import Evidence, Policy, choose_event

    def record(text):
        return Evidence.of(atom(text, 2, content=text))

    new, close = record('first'), record('second')
    # Same title, entity and keyword. Only the 10% text signal separates them.
    for candidates in ({1: [new], 2: [close]}, {2: [close], 1: [new]}):
        assert choose_event(new, candidates, Policy()) is None
    assert choose_event(new, {1: [new, close]}, Policy()) == 1


def test_confirm_does_not_keep_an_old_event_open(tmp_path):
    with closing(MemoryPipelineManager(tmp_path, config={'scenario': {'event_window_days': 3}})) as p:
        a = atom('a', 1, event_start=None, createdAt='2025-04-01T00:00:00Z')
        p.atoms.upsert(a)
        p.consolidate(**SCOPE)
        assert p.atoms.confirm(p.atoms.get('a'))
        p.atoms.upsert(atom('b', 5, event_start=None, createdAt='2025-04-05T00:00:00Z'))
        p.consolidate(**SCOPE)
        assert len(p.current_scenes(**SCOPE)) == 2


def _observed(db, uid, date, *, event=None, text=None, task=''):
    ms = int(datetime.fromisoformat(date).timestamp() * 1000)
    db.capture_l0_records('dialogue', [dict(id=uid, timestamp=ms, role='user', content=text or str(uid),
                                            **dict(SCOPE, task_id=task))])
    return atom(str(uid), 1, event_start=event, content=text or str(uid),
                source_message_ids=[uid], createdAt='2026-01-01T00:00:00Z')


@pytest.mark.parametrize('shared', [True, False])
def test_backfill_uses_original_time_in_archive_read_and_neighbors(tmp_path, shared):
    from kylinmemory.conversation.evidence import MemoryDB

    path = tmp_path / ('memory.db' if shared else 'history.db')
    with closing(MemoryDB(path)) as db, closing(MemoryPipelineManager(tmp_path, l0_db=db)) as p:
        # Import out of order, with all L1 creation times identical.
        dates = [4, 7, 2, 1, 6, 5, 3]
        atoms = [_observed(db, i, f'2023-05-{day:02}T12:00:00Z', text='quasar' if i == 1 else f'visit {day}')
                 for i, day in enumerate(dates, 1)]
        p.atoms.upsert_many(atoms)
        name, = p.consolidate(**SCOPE)['changed']
        body, ordered = p.scoped_scene_sources(name, **SCOPE)
        assert [a.id for a in ordered] == ['4', '3', '7', '1', '6', '5', '2']
        assert '记录于 2023-05-04' in body and '2026-01' not in body
        hits = p.atoms.search_scored('quasar', **SCOPE, exact_scope=True, limit=6)
        assert {a.id for a, info in hits if 'scene' in info['channel_ranks']} == {'3', '7', '6', '5'}
        late = _observed(db, 8, '2023-10-22T09:55:00Z')
        assert p.atoms.confirm(p.atoms.get('1'), source_message_ids=[8])
        p.atoms.upsert(late)
        assert name not in p.consolidate(**SCOPE)['changed']
        assert len(p.current_scenes(**SCOPE)) == 2


@pytest.mark.parametrize('first,second,expected', [
    ('2022', '2023', 2), ('2023-05', '2023-06', 2), ('2022', '2023-05-01', 2),
    ('2023-05', '2023-05-02', 1), ('2023', '2023-05', 1),
])
def test_coarse_dates_only_veto_disjoint_ranges(tmp_path, l0_db, first, second, expected):
    with closing(MemoryPipelineManager(tmp_path, l0_db=l0_db)) as p:
        p.atoms.upsert_many([_observed(l0_db, 1, '2023-05-02T00:00:00Z', event=first),
                             _observed(l0_db, 2, '2023-05-03T00:00:00Z', event=second)])
        changed = p.consolidate(**SCOPE)['changed']
        assert len(changed) == expected
        assert any(f'- {first} |' in p.read_scoped_scene(name, **SCOPE) for name in changed)


def test_same_year_is_not_evidence_of_proximity(tmp_path, l0_db):
    with closing(MemoryPipelineManager(tmp_path, l0_db=l0_db)) as p:
        p.atoms.upsert_many([_observed(l0_db, 1, '2023-02-01T00:00:00Z', event='2022'),
                             _observed(l0_db, 2, '2023-11-01T00:00:00Z', event='2022')])
        assert len(p.consolidate(**SCOPE)['changed']) == 2


def test_event_clock_respects_scope_and_user_calendar(tmp_path, l0_db):
    with closing(MemoryPipelineManager(tmp_path, l0_db=l0_db, config={'timezone':'Asia/Shanghai'})) as p:
        before = _observed(l0_db, 1, '2023-04-30T17:00:00Z')
        wrong = _observed(l0_db, 2, '2023-04-30T18:00:00Z', task='other')
        explicit = _observed(l0_db, 3, '2024-01-01T12:00:00Z', event='2023-05-02')
        p.atoms.upsert_many([before, wrong, explicit])
        a, b = p.consolidate(**SCOPE)['changed']
        text, group = p.scoped_scene_sources(a, **SCOPE)
        assert '记录于 2023-05-01' in text and [x.id for x in group] == ['1', '3']
        assert '记录于 2026-01-01' in p.read_scoped_scene(b, **SCOPE)


def test_numbered_projects_do_not_collapse_with_shared_metadata(pipe):
    pipe.atoms.upsert_many([atom(str(i), 1, title=f'Project{i} update', entity='shared',
                                 term='release', content='update release status') for i in range(120)])
    assert len(pipe.consolidate(**SCOPE)['changed']) == 120
    assert len(pipe.current_scenes(**SCOPE)) == 120


def test_distinct_project_names_with_shared_release_template(pipe):
    pipe.atoms.upsert_many([atom(name, 1, title=f'{name} update', entity='shared',
                                 term='release', content='update release status')
                            for name in ('Orion', 'Apollo', 'Artemis')])
    assert len(pipe.consolidate(**SCOPE)['changed']) == 3


def test_retrieval_supplements_only_nearby_members_after_consolidation(pipe):
    store = pipe.atoms
    store.upsert_many([atom(str(day), day, content='quasar' if day == 4 else f'visit {day}')
                       for day in (1, 2, 3, 4, 5, 6, 7, 25)])
    options = dict(**SCOPE, exact_scope=True, limit=6)
    assert [a.id for a in store.search('quasar', **options)] == ['4']
    pipe.consolidate(**SCOPE)
    hits = store.search_scored('quasar', **options)
    assert hits[0][0].id == '4'
    assert {a.id for a, info in hits if 'scene' in info['channel_ranks']} == {'2', '3', '5', '6'}
    store.expire('5')
    assert '5' not in {a.id for a in store.search('quasar', **options)}


def test_scene_preserves_first_hit_and_strict_full_results(pipe):
    store = pipe.atoms
    store.upsert_many([atom('seed', 1, content='quasar telescope', priority=95),
                       atom('near', 2, content='purple observatory'),
                       atom('far', 25, content='quasar telescope database')])
    opts = dict(**SCOPE, exact_scope=True, limit=2)
    initial = [a.id for a in store.search('quasar telescope', **opts)]
    assert initial == ['seed', 'far']
    pipe.consolidate(**SCOPE)
    assert [a.id for a in store.search('quasar telescope', **opts)] == initial
    assert [a.id for a in store.search('quasar spectrum', **opts)] == ['seed', 'near']
    local, _ = store.engine.search_local('quasar spectrum', _supplement=False, **opts)
    assert [a.id for a, _ in local] == initial
