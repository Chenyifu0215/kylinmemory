import pytest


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


@pytest.fixture
def l0_db(tmp_path):
    from kylinmemory.conversation.evidence import MemoryDB

    db = MemoryDB(tmp_path / 'sources.db')
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def link_source(l0_db):
    from itertools import count

    ids = count(1)

    def link(atom, session, *, db=l0_db, message_id=None):
        key = next(ids)
        mid = key if message_id is None else message_id
        atom.teamId = atom.teamId or 'default'
        atom.userId = atom.userId or 'default'
        atom.agentId = atom.agentId or 'default'
        atom.source_message_ids = [mid]
        db.capture_l0_records(session, [dict(
            id=mid, timestamp=1700000000000 + key, role='user',
            session_id=session, content=atom.content, team_id=atom.teamId, user_id=atom.userId,
            agent_id=atom.agentId, task_id=atom.taskId)])
        return atom

    return link


@pytest.fixture
def session_db_with_source(l0_db):
    def capture(session='s1', message_id=1, content='This project uses Python.'):
        l0_db.capture_l0_records(session, [dict(
            id=message_id, timestamp=1700000000000 + message_id,
            role='user', session_id=session, content=content, team_id='team',
            user_id='user', agent_id='agent', task_id='')])
        return l0_db

    return capture
