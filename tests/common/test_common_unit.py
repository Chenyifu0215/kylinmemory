import os

import pytest

from kylinmemory.common.files import atomic_write_text
from kylinmemory.common.scope import safe_scope
from kylinmemory.common.timestamps import normalize_validity_time


def test_failed_replace_preserves_checkpoint_and_cleans_temp_file(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'state.json'
    atomic_write_text(checkpoint, 'previous')

    def fail_replace(source, destination):
        raise OSError('disk full')

    monkeypatch.setattr(os, 'replace', fail_replace)
    with pytest.raises(OSError, match='disk full'):
        atomic_write_text(checkpoint, 'new')
    assert checkpoint.read_text() == 'previous'
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_long_scope_names_preserve_distinct_suffixes():
    prefix = '团队/助手' * 50
    names = [safe_scope(prefix + suffix) for suffix in ('a', 'b')]
    assert names[0] != names[1]
    assert all('/' not in name and len(name) <= 180 for name in names)


def test_validity_time_requires_explicit_zone():
    assert normalize_validity_time('2026-01-01T08:00:00+08:00') == '2026-01-01T00:00:00Z'
    with pytest.raises(ValueError, match='timezone'):
        normalize_validity_time('2026-01-01T08:00:00')
