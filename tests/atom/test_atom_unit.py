import pytest

from kylinmemory.atom.models import Atom


def test_validity_interval_includes_start_and_excludes_end():
    atom = Atom('a', 'release', 'episodic', 70, valid_from='2026-05-01T00:00:00Z',
                valid_until='2026-05-02T00:00:00Z')
    assert not atom.active_at('2026-04-30T23:59:59Z')
    assert atom.active_at('2026-05-01T08:00:00+08:00')
    assert not atom.active_at('2026-05-02T00:00:00Z')


def test_work_method_requires_code_mode_and_keeps_evidence():
    record = dict(type='work_method', content='Run checks before release.', priority=80,
                  source_message_ids=[3, 7])
    with pytest.raises(ValueError, match='unsupported atom type'):
        Atom.from_mapping(record, mode='chat')
    assert Atom.from_mapping(record, mode='code').as_dict()['source_message_ids'] == [3, 7]
