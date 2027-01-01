import json

from kylinmemory import MemorySystem
from kylinmemory.atom.models import Atom
from kylinmemory.interfaces.plugin import LayeredMemoryProvider
from kylinmemory.memory.manager import MemoryManager
from tests.helpers import Model, config, fake_host


def test_plugin_active_tools_after_registration(tmp_path, monkeypatch):
    settings = fake_host(monkeypatch, tmp_path, Model())
    settings['plugins'] = {'layered_memory': {'expose_tools': True}}
    import yaml
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(settings))
    manager = MemoryManager()
    plugin = LayeredMemoryProvider()
    manager.add_provider(plugin)
    assert not manager.get_all_tool_names()
    manager.initialize_all('tools', hermes_home=str(tmp_path), user_id='tool-user')

    def invoke(name, **args):
        return json.loads(manager.handle_tool_call('memory_' + name, args))

    try:
        assert manager.get_all_tool_names() == {
            'memory_search', 'memory_read_scene', 'memory_trace_evidence', 'memory_manage',
        }
        assert all(tool['parameters']['type'] == 'object' for tool in manager.get_all_tool_schemas())
        system = plugin.system
        system.observe('以后请叫我小王。')
        assert system.consolidate()['success']
        atom = invoke('search', query='小王')['atoms'][0]
        assert invoke('trace_evidence', atom_id=atom['id'])['evidence'][0]['content'] == '以后请叫我小王。'
        filename = system.scenes()[0]['filename']
        assert '小王' in invoke('read_scene', filename=filename)['content']
        assert 'error' in invoke('read_scene', filename='../etc/passwd')
        args = {'action': 'forget', 'atom_id': atom['id']}
        assert invoke('manage', **args, user_authorized=True)['error'] == 'authorization_required'
        assert json.loads(manager.handle_tool_call('memory_manage', args, user_authorized=True))['ok']
        assert not system.recall('小王')
        assert invoke('trace_evidence', atom_id=atom['id'])['evidence'] == []
        assert system.recall('小王', include_superseded=True)
        system.config['plugins']['layered_memory']['expose_tools'] = False
        assert not manager.has_tool('memory_search')
    finally:
        plugin.shutdown()


def test_correction_requires_current_user_evidence(tmp_path):
    settings = config()
    settings['user_profile']['enabled'] = False
    with MemorySystem(tmp_path, config=settings, client=Model()) as system:
        provider = system.provider
        original = Atom.from_mapping(dict(content='Preferred label is amber', type='fact', priority=75,
            teamId=system.team_id, agentId=system.agent_id, userId=provider.user_key))
        provider._pipeline.atoms.upsert(original)
        support, assistant = system.observe('Correction: preferred label is cobalt.', 'Acknowledged.')['message_ids']
        args = dict(action='correct', atom_id=original.id, content='Preferred label is cobalt')
        for evidence in (None, assistant):
            denied = provider.handle_tool_call('memory_manage', args, user_authorized=True,
                                               correction_message_id=evidence)
            assert json.loads(denied)['error'] == 'correction_evidence_required'
        assert system.recall('amber')
        result = json.loads(provider.handle_tool_call('memory_manage', args, user_authorized=True,
                                                      correction_message_id=support))
        assert result['ok'] and result['superseded'] == original.id
        assert not system.recall('amber')
        assert system.recall('cobalt')[0]['source_message_ids'] == [support]


def test_request_router_skips_recall_and_scopes_scene_summaries(tmp_path, monkeypatch):
    with MemorySystem(tmp_path, config=config(), client=Model(), user_id='router-user') as system:
        system.observe('以后请叫我小王。')
        assert system.consolidate()['success']
        provider = system.provider
        pipeline = provider._pipeline
        calls = []
        monkeypatch.setattr(pipeline.atoms, 'search_bundle',
                            lambda query, **scope: calls.append(query) or ([], []))
        provider.queue_prefetch('谢谢！')
        assert system.context('谢谢！')['request_context'] == ''
        assert not calls
        query = '帮我回顾称呼'
        event, = system.scenes()
        assert event['name'] == '称呼'
        assert f"{event['filename']}: 称呼" in system.context(query)['request_context']
        scope = dict(team_id=system.team_id, agent_id=system.agent_id,
                     user_id=provider.user_key, task_id=system.task_id)
        assert pipeline.recall_scene_summaries(query, **scope)
        assert not pipeline.recall_scene_summaries(query, **{**scope, 'user_id': 'other'})
        assert not pipeline.recall_scene_summaries(query, **{**scope, 'task_id': 'other'})


def test_temporal_recall_and_profile_exclusion(tmp_path):
    cfg = config()
    cfg['user_profile']['enabled'] = False
    with MemorySystem(tmp_path, config=cfg, client=Model()) as system:
        provider = system.provider
        pipeline = provider._pipeline

        def make(content, start, **fields):
            return Atom.from_mapping(dict(content=content, type='fact', priority=70,
                                          teamId=system.team_id, userId=provider.user_key,
                                          agentId=system.agent_id, valid_from=start, **fields))

        old = make('用户居住在上海', '2024-01-01T00:00:00Z')
        new = make('用户居住在杭州', '2025-02-01T00:00:00Z')
        expired = make('用户临时出差', '2025-01-01T00:00:00Z',
                       valid_until='2025-01-08T00:00:00Z', is_ephemeral=True)
        temporary = make('用户临时休假', '2025-01-01T00:00:00Z',
                         valid_until='2099-01-01T00:00:00Z', is_ephemeral=True)
        pipeline.atoms.upsert(old)
        pipeline.atoms.upsert(new, replace_ids=[old.id])
        pipeline.atoms.upsert_many([expired, temporary])
        assert [a['id'] for a in system.recall('上海 杭州')] == [new.id]
        assert [a['id'] for a in system.recall('上海 杭州', as_of='2025-01-01T00:00:00Z')] == [old.id]
        assert not system.recall('出差')
        assert system.recall('出差', as_of='2025-01-01T00:00:00Z')
        assert not system.recall('出差', as_of='2025-01-08T00:00:00Z')
        assert system.recall('休假')
        projection = pipeline.prepare_profile_sources(team_id=system.team_id, agent_id=system.agent_id,
                                                      user_id=provider.user_key)
        assert '临时' not in json.dumps(projection, ensure_ascii=False)
