import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.scene.storage import ScenarioStore
from kylinmemory.pipeline.manager import MemoryPipelineManager


def atom():
    return Atom.from_mapping({'content': '记录火星观测项目', 'type': 'fact',
                              'priority': 70, 'scene_name': '火星观测'})


def test_legacy_scene_metadata_is_slimmed_only_on_rewrite(tmp_path):
    store = ScenarioStore(tmp_path)
    try:
        legacy = ('-----META-START-----\ncreated: 1\nupdated: 2\nsummary: Mars\n'
                  'heat: 3\nrevision: abc123\n-----META-END-----\n\nOld body')
        store.write('mars.md', legacy)
        assert store.rebuild_index()[0].heat == 3
        assert store.read_listed('mars.md') == legacy
        store.apply_action([atom()], action='update', scene_name='mars',
                           target_files=['mars.md'], body='Updated body')
        assert 'revision:' not in store.read_listed('mars.md')
        assert 'created:' not in store.read_listed('mars.md')
        assert store.index()[0].heat == 4
        store.consolidate([atom()], scene_name='new', body='New body')
        assert 'revision:' not in store.read_listed('new.md')
    finally:
        store.close()


def test_sixteenth_scene_is_archived_and_can_return(tmp_path):
    store = ScenarioStore(tmp_path)
    evidence = [atom()]
    store.apply_action(evidence, action='create', scene_name='火星观测', body='旧观测数据')
    original = (store.scene_dir / '火星观测.md').read_bytes()
    for i in range(14):
        name = f'project-{i}'
        store.apply_action(evidence, action='create', scene_name=name, body=name)
        store.apply_action(evidence, action='update', scene_name=name,
                           target_files=[name + '.md'], body=name)
    store.apply_action(evidence, action='create', scene_name='new-project', body='新项目')
    assert len(store.index()) == 15
    assert (store.archive_dir / '火星观测.md').read_bytes() == original
    assert '火星观测' not in store.navigation()
    warm = store.search_summaries('火星观测')[0].filename
    assert warm == 'archive/火星观测.md'
    assert '旧观测数据' in store.read_listed(warm)
    store.apply_action(evidence, action='update', scene_name='火星观测',
                       target_files=[warm], body='新观测数据')
    assert not (store.scene_dir / warm).exists()
    assert '新观测数据' in store.read_listed('火星观测.md')
    assert len(store.index()) == 15


def test_failed_consolidation_restores_scene_bytes_and_cursor(tmp_path, monkeypatch):
    pipeline = MemoryPipelineManager(tmp_path, config={'scenario': {'max_scenes': 1}})
    try:
        store = pipeline.scene_store()
        evidence = atom()
        pipeline.atoms.upsert(evidence)
        store.max_scenes = 1
        store.apply_action([evidence], action='create', scene_name='first', body='archived')
        store.apply_action([evidence], action='create', scene_name='second', body='hot')
        snapshot = {path: path.read_bytes() for path in pipeline._scene_files(store)}
        assert len(snapshot) == 3
        original_write = store.write

        def failing_write(filename, body, **kwargs):
            original_write(filename, body, **kwargs)
            raise OSError('simulated failure after scene write')

        monkeypatch.setattr(store, 'write', failing_write)
        result = pipeline.consolidate(scene_name='third', body='not committed')
        assert result['reason'] == 'l2_write_failed'
        assert result['latestCursor'] == ''
        assert pipeline._load_cursor(f'{store.scope}|session:') == ''
        assert {p: p.read_bytes() for p in pipeline._scene_files(store)} == snapshot
    finally:
        pipeline.close(flush=False)


def test_scene_provenance_tracks_revisions_not_names_or_archive_moves(tmp_path, l0_db, link_source):
    pipeline = MemoryPipelineManager(tmp_path, l0_db=l0_db, config={'scenario': {'max_scenes': 2}})
    scope = dict(team_id='team', agent_id='agent', user_id='user', task_id='task')
    shared = {k: scope[k] for k in ('team_id', 'agent_id', 'user_id')}
    store = pipeline.scene_store(**shared)
    store.max_scenes = 2

    def write(group, *, action='create', name=None, targets=(), task='task'):
        item = Atom.from_mapping(dict(content=group, scene_name=group, type='fact', priority=70,
                                      teamId='team', agentId='agent', userId='user', taskId=task))
        pipeline.atoms.upsert(link_source(item, group))
        pipeline.consolidator = lambda *a, **kw: dict(action=action, scene_name=name or group,
                                                       target_files=targets, body=group)
        assert pipeline.consolidate(session_id=group, **shared)['success']
        return item.id

    def sources(filename):
        return pipeline._scene_source_ids(pipeline._scene_atom_provenance(store.scope),
                                          filename, store.read_listed(filename))

    try:
        first = write('first')
        second = write('second')
        # Increase the second scene's heat so first is deterministically evicted.
        second_update = write('second-update', action='update', name='second', targets=['second.md'])
        write('third')
        assert sources('archive/first.md') == {first}
        assert 'first' in pipeline.read_scoped_scene('archive/first.md', **scope)
        revived = write('revived', action='update', targets=['archive/first.md'])
        assert sources('first.md') == {first, revived}
        renamed = write('renamed', action='update', targets=['first.md'])
        assert sources('renamed.md') == {first, revived, renamed}
        merged = write('merged', action='merge', targets=['renamed.md', 'second.md'], task='other')
        assert sources('merged.md') == {first, revived, renamed, second, second_update, merged}
        for caller in (scope, {**scope, 'task_id': 'other'}, {**scope, 'user_id': 'other'}):
            with pytest.raises(ValueError, match='provenance'):
                pipeline.read_scoped_scene('merged.md', **caller)
            assert not pipeline.recall_scene_summaries('merged', **caller)
        store.apply_action([atom()], action='create', scene_name='renamed', body='untracked replacement')
        with pytest.raises(ValueError, match='provenance'):
            pipeline.read_scoped_scene('renamed.md', **scope)
        write('legacy-update', action='update', targets=['renamed.md'])
        with pytest.raises(ValueError, match='provenance'):
            pipeline.read_scoped_scene('legacy-update.md', **scope)
    finally:
        pipeline.close(flush=False)


def test_incomplete_grouped_synthesis_retries_without_consuming_cursor(tmp_path):
    settings = {'embedding': {'mode': 'disabled'}}
    pipeline = MemoryPipelineManager(tmp_path, config=settings)
    written = {}

    def txn(group):
        return dict(action='create', scene_name=group, body=group, _original_scene_name=group)

    try:
        for group in ('first', 'second'):
            item = Atom.from_mapping(dict(content=group, type='fact', priority=70, scene_name=group))
            pipeline.atoms.upsert(item)
            written[group] = item.id
        store = pipeline.scene_store()
        pipeline.consolidator = lambda *a, **kw: [txn('first')]
        result = pipeline.consolidate()
        assert result['reason'] == 'l2_consolidation_failed'
        assert result['latestCursor'] == ''
        assert not store.index()
        assert not pipeline._scene_atom_provenance(store.scope)

        pipeline.consolidator = lambda *a, **kw: [txn('first'), txn('second')]
        assert pipeline.consolidate()['success']
    finally:
        pipeline.close(flush=False)

    reopened = MemoryPipelineManager(tmp_path, config=settings)
    try:
        store = reopened.scene_store()
        provenance = reopened._scene_atom_provenance(store.scope)
        scope = dict(team_id='', agent_id='', user_id='', task_id='')
        for group, atom_id in written.items():
            filename = f'{group}.md'
            content = store.read_listed(filename)
            assert reopened._scene_source_ids(provenance, filename, content) == {atom_id}
            assert reopened.read_scoped_scene(filename, **scope) == content
        store.write('first.md', store.read_listed('first.md') + '\nUntracked edit\n')
        with pytest.raises(ValueError, match='provenance'):
            reopened.read_scoped_scene('first.md', **scope)
    finally:
        reopened.close(flush=False)


def test_l2_prompt_limits_full_documents(tmp_path, monkeypatch):
    import json
    from kylinmemory.llm import client as auxiliary_client
    from kylinmemory.scene.consolidation import OpenAICompatibleSceneConsolidator

    store = ScenarioStore(tmp_path, candidate_fulltext_k=2)
    try:
        for i in range(5):
            name = f'project-{i}'
            store.apply_action([atom()], action='create', scene_name=name, summary=f'unique summary {i}', body=name)
        prompts = []
        monkeypatch.setattr(auxiliary_client, 'call_llm', lambda **kw: prompts.extend(kw['messages']))
        monkeypatch.setattr(auxiliary_client, 'extract_tool_call_arguments', lambda *_: {
            'action': 'create', 'scene_name': 'new-project', 'summary': 'summary', 'body': '## Overview\nNew project.'
        })
        OpenAICompatibleSceneConsolidator()._process_single_scene(
            [{'content': 'project-1'}], store=store, scene_name='project-1')
        prompt = prompts[-1]['content']
        docs = json.loads(prompt.split('<existing_scene_documents>', 1)[1].split('</existing_scene_documents>', 1)[0])
        assert len(docs) == 2
        assert prompt.count('### ') == 4
        assert 'Existing Scene Files' not in prompt
        assert 'Current Timestamp:' in prompt.split('### 2.')[0]
        assert all(prompt.count(doc['filename']) == 2 for doc in docs)
        assert all(prompt.count(f'unique summary {i}') == 1 for i in range(5))
        assert all(set(doc) == {'filename', 'document'} for doc in docs)
        assert '-----META-START-----' not in prompt
        names = {doc['filename'] for doc in docs}
        excluded = next(entry.filename for entry in store.index() if entry.filename not in names)
        monkeypatch.setattr(auxiliary_client, 'extract_tool_call_arguments', lambda *_: {
            'action': 'update', 'target_files': [excluded], 'body': '## Overview\nInvalid target.'
        })
        with pytest.raises(ValueError, match='unknown scene file'):
            OpenAICompatibleSceneConsolidator()._process_single_scene(
                [{'content': 'project-1'}], store=store, scene_name='project-1')
    finally:
        store.close()


def test_listed_scene_rejects_symlinks(tmp_path):
    store = ScenarioStore(tmp_path / 'memory')
    store.apply_action([atom()], action='create', scene_name='scene', body='original')
    scene = store.scene_dir / 'scene.md'
    outside = tmp_path / 'outside.md'
    scene.rename(outside)
    scene.symlink_to(outside)
    with pytest.raises((ValueError, OSError)):
        store.read_listed('scene.md')
    assert not store.rebuild_index()
    store.archive_dir.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match='directory'):
        store.read_listed('archive/outside.md')


def test_unavailable_consolidator_preserves_pending_work_across_restart(tmp_path, l0_db, link_source):
    config = {'scenario': {'l2_max_interval_seconds': 0,
                           'l2_delay_after_l1_seconds': 3600}}
    pipeline = MemoryPipelineManager(tmp_path, config=config, l0_db=l0_db)
    item = link_source(atom(), 'mars')
    try:
        pipeline.atoms.upsert(item)
        store = pipeline.scene_store()
        cursor = f'{store.scope}|session:mars'
        result = pipeline.run_l2('mars')
        assert result['deferred'] and result['reason'] == 'l2_consolidator_unavailable'
        assert result['changed'] == [] and not store.index()
        assert pipeline._load_cursor(cursor) == ''
        assert pipeline._scheduler_state['mars']['l2_pending'] == 1
        assert not pipeline._scene_atom_provenance(store.scope)
        with pytest.raises(ValueError, match='body'):
            store.consolidate([item], scene_name='mars')
    finally:
        pipeline.close()

    seen = []

    def consolidate(atoms, **kwargs):
        seen.extend(a.id for a in atoms)
        return {'action': 'create', 'scene_name': 'mars', 'body': '## 火星观测\n整理后的计划'}

    restored = MemoryPipelineManager(tmp_path, config=config, consolidator=consolidate, l0_db=l0_db)
    try:
        restored.resume_scheduled_work('mars')
        assert restored._scheduler_state['mars']['l2_pending'] == 1
        assert restored.run_l2('mars')['changed'] == ['mars.md']
        assert restored._load_cursor(cursor) == item.updatedAt
        assert restored._scheduler_state['mars']['l2_pending'] == 0
        assert restored.run_l2('mars')['skipped']
        assert seen == [item.id]
    finally:
        restored.close()


@pytest.mark.parametrize('proposal', [None, [], {}, {'body': '  '}, [{'body': 'valid'}, None]])
def test_empty_model_output_never_falls_back_to_fact_list(tmp_path, proposal):
    pipeline = MemoryPipelineManager(tmp_path, consolidator=lambda *args, **kwargs: proposal)
    try:
        pipeline.atoms.upsert(atom())
        result = pipeline.consolidate()
        assert not result['success'] and result['reason'] == 'l2_consolidation_failed'
        assert not pipeline.scene_store().index()
        assert result['latestCursor'] == ''
        assert pipeline.consolidate(scene_name='mars', body='手动整理的场景')['success']
        assert '手动整理的场景' in pipeline.scene_store().read('mars.md')
    finally:
        pipeline.close(flush=False)


def test_same_document_with_different_sources_rolls_back_and_retries(tmp_path, monkeypatch, l0_db, link_source):
    monkeypatch.setattr('kylinmemory.scene.storage._scene_iso', lambda: '2026-01-01T10:00:00Z')
    pipeline = MemoryPipelineManager(tmp_path)
    try:
        store = pipeline.scene_store()
        first, second = atom(), atom()
        pipeline.atoms.l0_db = l0_db
        link_source(first, 'one')
        link_source(second, 'two')
        pipeline.atoms.upsert_many([first, second])
        assert pipeline.consolidate(session_id='one', scene_name='mars', body='Mars')['success']
        original = store.read('mars.md')
        assert [line.split(':')[0] for line in original.splitlines()[1:4]] == ['updated', 'summary', 'heat']
        (store.scene_dir / 'mars.md').unlink()
        store.rebuild_index()

        result = pipeline.consolidate(session_id='two', scene_name='mars', body='Mars')
        assert result['reason'] == 'l2_write_failed'
        assert not store.index() and not (store.scene_dir / 'mars.md').exists()
        assert pipeline._load_cursor(f'{store.scope}|session:two') == ''
        monkeypatch.setattr('kylinmemory.scene.storage._scene_iso', lambda: '2026-01-01T10:00:01Z')
        assert pipeline.consolidate(session_id='two', scene_name='mars', body='Mars')['success']
        sources = pipeline._scene_atom_provenance(store.scope)
        assert pipeline._scene_source_ids(sources, 'mars.md', original) == {first.id}
        assert pipeline._scene_source_ids(sources, 'mars.md', store.read('mars.md')) == {second.id}
    finally:
        pipeline.close(flush=False)


def test_l2_prompt_keeps_archived_candidate_metadata(tmp_path, monkeypatch):
    import json
    from kylinmemory.llm import client
    from kylinmemory.scene.consolidation import OpenAICompatibleSceneConsolidator

    store = ScenarioStore(tmp_path, max_scenes=1, candidate_fulltext_k=1)
    try:
        store.apply_action([atom()], action='create', scene_name='mars', summary='Mars survey', body='Old plan')
        store.apply_action([atom()], action='create', scene_name='venus', summary='Venus survey', body='Other plan')
        archived, = store.archived()
        messages = []
        monkeypatch.setattr(client, 'call_llm', lambda **kw: messages.extend(kw['messages']))
        monkeypatch.setattr(client, 'extract_tool_call_arguments', lambda *_: {
            'action': 'update', 'target_files': [archived.filename], 'body': '## Overview\nNew plan.'
        })
        result = OpenAICompatibleSceneConsolidator()._process_single_scene(
            [{'content': 'mars'}], store=store, scene_name='mars')
        prompt = messages[-1]['content']
        docs = json.loads(prompt.split('<existing_scene_documents>')[1].split('</existing_scene_documents>')[0])
        assert docs == [{**archived.as_dict(), 'document': 'Old plan'}]
        assert prompt.count('Mars survey') == prompt.count('Venus survey') == 1
        assert result['target_files'] == [archived.filename]
    finally:
        store.close()
