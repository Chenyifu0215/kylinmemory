"""Shared deterministic model and host fixtures."""
import json
import sys
from types import ModuleType, SimpleNamespace


def response(name, arguments):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[
        SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
    ]))])


class Model:
    """Deterministic model output; real extraction, stores and lifecycle run."""
    base_url = 'https://memory.test/v1'

    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        name = kwargs['tools'][0]['function']['name']
        if name == 'l1_memory_extraction':
            # Inspect the exact structured prompt to retain true L0 ids.
            import re
            ids = [int(x) for x in re.findall(r'^\[(\d+)\] \[', kwargs['messages'][-1]['content'], re.MULTILINE)]
            assert ids, kwargs['messages'][-1]['content']
            return response(name, {'scenes': [{'scene_name': '称呼', 'message_ids': ids,
                'memories': [{'content': '用户希望被称呼为小王。', 'type': 'persona', 'priority': 80,
                              'source_message_ids': [ids[0]], 'metadata': {}}]}]})
        if name == 'l1_conflict_decisions':
            return response(name, {'decisions': []})
        if name == 'l2_scene_transaction':
            return response(name, {'action': 'create', 'target_files': [], 'scene_name': '称呼',
                'summary': '用户称呼', 'body': '## 称呼\n- 用户希望被称呼为小王。', 'delete_files': []})
        if name == 'user_profile_precheck':
            return response(name, {'has_profile_update': True})
        return response(name, {'updates': [{'path': 'basic.preferred_name', 'value': '小王',
            'action': 'upsert', 'confidence': 1.0, 'explicit': True, 'evidence_quote': '用户希望被称呼为小王。'}]})


def config():
    return {'model': {'model': 'memory-test', 'base_url': 'https://memory.test/v1'},
        'memory': {'atom': {'embedding': {'mode': 'disabled'}, 'every_n_conversations': 2,
            'enable_warmup': False, 'l1_idle_timeout_seconds': 0,
            'scenario': {'l2_delay_after_l1_seconds': 9999, 'l2_max_interval_seconds': 0}}},
        'user_profile': {'precheck_enabled': False, 'retry_base_delay_seconds': 0}}


def fake_host(monkeypatch, home, model):
    """Supply only the host boundary; the plugin uses its real packaged core."""
    import yaml
    host_config = config()
    host_config['memory']['atom']['enabled'] = False
    host_config['user_profile']['enabled'] = True
    home.mkdir(parents=True, exist_ok=True)
    (home / 'config.yaml').write_text(yaml.safe_dump(host_config))
    for name in ('agent', 'agent.auxiliary_client', 'kylin_agent_runtime_constants',
                 'kylin_agent_runtime_cli', 'kylin_agent_runtime_cli.config', 'kylin_agent_runtime_cli.profiles'):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    auxiliary = sys.modules['agent.auxiliary_client']
    def route(**kwargs):
        kwargs['model'] = kwargs.get('model') or kwargs['main_runtime']['model']
        allowed = {'model', 'messages', 'tools', 'tool_choice', 'temperature', 'max_tokens', 'timeout', 'extra_body'}
        return model.create(**{k: v for k, v in kwargs.items() if k in allowed})
    auxiliary.call_llm = route
    auxiliary._get_cached_client = lambda *args, **kwargs: (model, args[1] or 'memory-test')
    sys.modules['kylin_agent_runtime_constants'].get_hermes_home = lambda: home
    sys.modules['kylin_agent_runtime_cli.config'].load_config = lambda: host_config
    sys.modules['kylin_agent_runtime_cli.profiles'].get_active_profile_name = lambda: 'default'
    return host_config
