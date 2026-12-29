import importlib.util
import sys
from types import SimpleNamespace

from kylinmemory.common.config import runtime_context
from kylinmemory.conversation.storage import SessionDB
from kylinmemory.interfaces.cli import install_plugin
from kylinmemory.interfaces.plugin import LayeredMemoryProvider, attach
from tests.helpers import Model, config, fake_host


def test_installed_directory_plugin_drives_all_four_layers(tmp_path, monkeypatch):
    model = Model()
    fake_host(monkeypatch, tmp_path / 'home', model)
    directory = tmp_path / 'plugin'
    install_plugin(directory)
    spec = importlib.util.spec_from_file_location('installed_memory_plugin', directory / '__init__.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    collected = []
    module.register(SimpleNamespace(register_memory_provider=collected.append))
    provider = collected[0]
    assert provider.name == 'kylinmemory'
    assert isinstance(provider, LayeredMemoryProvider)
    assert provider.local_layered_memory is True
    assert provider.is_available()
    provider.initialize('s1', hermes_home=str(tmp_path / 'home'), platform='cli', agent_workspace='hermes', agent_identity='default')
    system = provider.system
    # Real host behavior: persist first, then capture snapshot and emit sync.
    system.session_db.append_message('s1', 'user', '以后请叫我小王。', timestamp=(system.provider._l0_recorder.plugin_start_ms + 1) / 1000)
    messages = system.session_db.get_messages('s1')
    provider.capture_l0_messages(messages, session_id='s1')
    provider.sync_turn('以后请叫我小王。', '', session_id='s1')
    # Match the actual host signature; it does NOT supply model=.
    provider.on_turn_start(1, 'test')
    # Source host owns L3: commit via its MemoryManager projection hooks,
    # and refresh profile at every turn independently of cached L2 navigation.
    from kylinmemory.memory.manager import MemoryManager
    from kylinmemory.user_profile.runtime import (
        build_user_profile_prompt,
        commit_user_profile_session,
        initialize_user_profile,
    )
    host_manager = MemoryManager()
    host_manager.add_provider(provider)
    host_agent = SimpleNamespace(session_id='s1', platform='cli', _user_id=None,
        client=model, model='memory-test', api_mode='chat_completions',
        _memory_manager=host_manager, _user_profile_committed_sessions={})
    with runtime_context(system.home, system.config):
        host_agent._user_profile_runtime = initialize_user_profile(host_agent, config()['user_profile'])
        assert commit_user_profile_session(host_agent, messages)['status'] == 'success'
        assert '小王' in build_user_profile_prompt(host_agent)
    assert system.agent._user_profile_runtime is None
    system.consolidate()
    assert '小王' in provider.prefetch('小王')
    assert '<scene-navigation>' in provider.system_prompt_block()
    assert '<user_profile_data>' not in provider.system_prompt_block()
    assert all(call['model'] == 'memory-test' for call in model.calls)
    provider.on_session_switch('s2')
    assert system.session_id == 's2'
    provider.shutdown()
    assert list((system.home / 'user_profile/profiles').glob('*.profile.enc'))


def test_installed_plugin_initializes_without_host(tmp_path, monkeypatch):
    for name in ('agent', 'kylin_agent_runtime_cli', 'kylin_agent_runtime_constants'):
        monkeypatch.setitem(sys.modules, name, None)
    directory = tmp_path / 'plugin'
    install_plugin(directory)
    spec = importlib.util.spec_from_file_location('standalone_memory_plugin', directory / '__init__.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    providers = []
    module.register(SimpleNamespace(register_memory_provider=providers.append))
    provider = providers[0]
    assert provider.name == 'kylinmemory'
    assert provider.is_available()
    provider.initialize('standalone', hermes_home=str(tmp_path / 'home'))
    try:
        assert provider.system.status()['l0'] == 0
        assert provider.prefetch('谢谢') == ''
        assert provider.get_tool_schemas() == []
    finally:
        provider.shutdown()


def test_attach_keeps_host_message_store_and_live_l3_client(tmp_path, monkeypatch):
    model = Model()
    fake_host(monkeypatch, tmp_path / 'home', model)
    db = SessionDB(tmp_path / 'home/state.db')
    agent = SimpleNamespace(_memory_manager=None, session_id='s1', client=model, model='first',
        api_mode='chat_completions', platform='cli', _user_id=None, _session_db=db,
        _current_main_runtime=lambda: {'model': agent.model, 'client': agent.client})
    system = attach(agent, config=config())
    assert system.session_db is db
    assert agent._user_profile_runtime is system.agent._user_profile_runtime
    system.observe('以后请叫我小王。')
    agent.model = 'second'
    from kylinmemory.user_profile.runtime import commit_user_profile_session
    result = commit_user_profile_session(agent, db.get_messages('s1'))
    assert result['status'] == 'success'
    assert all(call['model'] == 'second' for call in model.calls)
    assert agent._memory_manager.prefetch_all('小王', session_id='s1')
    agent._memory_manager.shutdown_all()
    assert db.get_messages('s1')  # Host still owns its database connection.
    db.close()


def test_cron_context_does_not_write_memory(tmp_path, monkeypatch):
    model = Model()
    fake_host(monkeypatch, tmp_path, model)
    provider = LayeredMemoryProvider()
    provider.initialize('cron-session', hermes_home=str(tmp_path), agent_context='cron')
    try:
        system = provider.system
        system.observe('以后请叫我小王。')
        messages = system.session_db.get_messages('cron-session')
        assert messages
        assert provider.on_pre_compress(messages) == ''
        assert provider.commit_session(messages)['status'] == 'skipped'
        assert system.status()['l0'] == system.status()['l1'] == 0
        assert model.calls == []
    finally:
        provider.shutdown()


def test_prefetch_reuses_completed_job_and_invalidates_on_switch(tmp_path, monkeypatch):
    model = Model()
    fake_host(monkeypatch, tmp_path, model)
    provider = LayeredMemoryProvider()
    provider.initialize('s1', hermes_home=str(tmp_path))
    calls = []

    def bundle(query, **scope):
        calls.append(query)
        return [], []

    try:
        atom_provider = provider.system.provider
        monkeypatch.setattr(atom_provider._pipeline.atoms, 'search_bundle', bundle)
        provider.queue_prefetch('  小王  ', session_id='s1')
        atom_provider._prefetch_slot[1].result(timeout=2)
        assert provider.prefetch('小王', session_id='s1') == ''
        assert calls == ['小王']
        provider.on_session_switch('s2')
        assert provider.prefetch('小王', session_id='s2') == ''
        assert calls == ['小王', '小王']
    finally:
        provider.shutdown()


def test_precompress_persists_pending_user_evidence(tmp_path, monkeypatch):
    model = Model()
    fake_host(monkeypatch, tmp_path, model)
    provider = LayeredMemoryProvider()
    provider.initialize('s1', hermes_home=str(tmp_path))
    try:
        system = provider.system
        system.observe('以后请叫我小王。')
        messages = system.session_db.get_messages('s1')
        assert system.status()['l1'] == 0
        assert '小王' in provider.on_pre_compress(messages)
        assert system.recall('小王')[0]['source_message_ids'] == [messages[0]['id']]
        assert provider.on_pre_compress(messages) == ''
        assert system.status()['l1'] == 1
    finally:
        provider.shutdown()


def test_legacy_plugin_entry_uses_current_provider():
    from kylinmemory.integration.plugin import LayeredMemoryProvider as legacy
    from kylinmemory.interfaces.plugin import LayeredMemoryProvider

    assert legacy is LayeredMemoryProvider
