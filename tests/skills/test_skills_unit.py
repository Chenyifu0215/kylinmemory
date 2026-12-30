from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kylinmemory.skills.export import export_skill, skill_version


def test_confirmations_are_bound_to_scene_revision():
    method = SimpleNamespace(id='a', type='method', content='review checklist',
                             superseded_by=None, active_at=lambda now: True)
    version = skill_version(method, 'original')
    rows = [dict(session_id=str(i), id=i, content=f'CONFIRM SKILL SUCCESS {version} run{i}')
            for i in (1, 2)]
    db = Mock()
    db.read_user_evidence.return_value = [{'id': 10, 'session_id': 's'}]
    db.read_skill_confirmations.return_value = rows
    refs = [dict(session_id=str(i), message_id=i) for i in (1, 2)]
    assert export_skill(db, 'a.md', 'original', [method], 'a', refs)['version'] == version
    with pytest.raises(ValueError, match='independent'):
        export_skill(db, 'a.md', 'revised', [method], 'a', refs)
    method.content = 'revised checklist'
    with pytest.raises(ValueError, match='independent'):
        export_skill(db, 'a.md', 'original', [method], 'a', refs)
