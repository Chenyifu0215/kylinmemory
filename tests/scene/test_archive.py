import pytest

from kylinmemory.atom.models import Atom
from kylinmemory.scene.storage import ScenarioStore
from kylinmemory.pipeline.manager import MemoryPipelineManager


def atom():
    return Atom.from_mapping({'content': '记录火星观测项目', 'type': 'episodic',
                              'priority': 70, 'scene_name': '火星观测'})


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


def test_scene_provenance_tracks_revisions_not_names_or_archive_moves(tmp_path):
    pipeline = MemoryPipelineManager(tmp_path, config={'scenario': {'max_scenes': 2}})
    scope = dict(team_id='team', agent_id='agent', user_id='user', task_id='task')
    shared = {k: scope[k] for k in ('team_id', 'agent_id', 'user_id')}
    store = pipeline.scene_store(**shared)
    store.max_scenes = 2

    def write(group, *, action='create', name=None, targets=(), task='task'):
        item = Atom.from_mapping(dict(content=group, scene_name=group, type='episodic', priority=70,
                                      sessionId=group, teamId='team', agentId='agent', userId='user', taskId=task))
        pipeline.atoms.upsert(item)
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
            item = Atom.from_mapping(dict(content=group, type='episodic', priority=70, scene_name=group))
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
        assert all(f'unique summary {i}' in prompt for i in range(5))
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
