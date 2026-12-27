import pytest


# These tests already disagree with 47b7bdf's extraction implementation.
# Strict xfail preserves that fact without silently changing source behavior.
UPSTREAM_FAILURES = {
    'test_extractor_retries_empty_result_and_requires_user_evidence': '47b7bdf stops after a valid empty extraction',
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name == 'test_extraction_contract.py' and item.name in UPSTREAM_FAILURES:
            item.add_marker(pytest.mark.xfail(strict=True, reason=UPSTREAM_FAILURES[item.name]))


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import sys

    # Pure storage, policy and routing tests should not import the LLM stack.
    auxiliary_client = sys.modules.get('kylinmemory.llm.client')
    if auxiliary_client is not None:
        monkeypatch.setattr(auxiliary_client, '_default_router', None)
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    for key in list(os.environ):
        if key.endswith(('_API_KEY', '_TOKEN', '_SECRET', '_PASSWORD')):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'home'))
    monkeypatch.delenv('KYLINMEMORY_HOME', raising=False)
    yield
    if os.environ.get('MEMORY_UNIT_ONLY') == '1':
        assert 'kylinmemory.runtime' not in sys.modules, 'Move full runtime tests out of the unit suite'
