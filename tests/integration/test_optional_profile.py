"""L1 identities stay stable when the optional profile backend is installed later."""
from kylinmemory.user_profile.models import UserProfile
import sys

import pytest

from kylinmemory.runtime import MemorySystem
from kylinmemory.user_profile.storage import (
    EncryptedFileProfileStore, FileKeyProvider, ProfileDependencyError,
)
from tests.helpers import Model, config


def test_missing_profile_dependency_keeps_scoped_memory(tmp_path, monkeypatch, caplog):
    settings = config()
    settings['memory']['atom']['scenario']['llm_enabled'] = False
    key_path = tmp_path / 'user_profile' / 'profile.key'
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, 'cryptography', None)
        patch.setitem(sys.modules, 'cryptography.fernet', None)
        with MemorySystem(tmp_path, config=settings, user_id='a', client=Model()) as memory:
            assert not memory.status()['profile_enabled']
            identity = memory.provider.user_key
            memory.observe('请记住，以后叫我小王。')
            memory.commit()
            assert memory.status()['l0'] == 1
            assert memory.recall('小王')
            assert memory.consolidate()['success']
        with MemorySystem(tmp_path, config=settings, user_id='b', agent_context='report_only') as other:
            assert other.provider.user_key != identity
            assert not other.recall('小王')
        assert 'kylinmemory[crypto]' in caplog.text
        key = key_path.read_bytes()
        store = EncryptedFileProfileStore(key_path.parent / 'profiles', FileKeyProvider(key_path))
        with pytest.raises(ProfileDependencyError, match='crypto'):
            store.save(UserProfile(user_id=identity))
        assert not list(store.directory.iterdir())
    with MemorySystem(tmp_path, config=settings, user_id='a', agent_context='report_only') as restored:
        assert restored.provider.user_key == identity
        assert key_path.read_bytes() == key
        assert restored.recall('小王')
