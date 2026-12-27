from io import StringIO
import json
from unittest.mock import Mock

from kylinmemory.interfaces.jsonl import serve


def test_jsonl_rejects_unknown_methods_and_continues(monkeypatch, capsys):
    system = Mock()
    system.status.return_value = {'l0': 2}
    requests = ['{"id":1,"method":"close"}', '{broken', '{"id":3,"method":"status"}']
    monkeypatch.setattr('sys.stdin', StringIO('\n'.join(requests)))
    serve(system)
    first, second, third = map(json.loads, capsys.readouterr().out.splitlines())
    system.close.assert_not_called()
    assert first['id'] == 1 and first['error']['type'] == 'ValueError'
    assert second['id'] is None and second['error']['type'] == 'JSONDecodeError'
    assert third == {'id': 3, 'result': {'l0': 2}}


def test_help_and_version_do_not_create_data_files(tmp_path, monkeypatch, capsys):
    import pytest
    from kylinmemory import __version__
    from kylinmemory.interfaces.cli import main

    home = tmp_path / 'unused'
    monkeypatch.setenv('KYLINMEMORY_HOME', str(home))
    for args, expected in [
        (['--version'], __version__),
        (['--help'], 'scripts/run_tests.sh'),
        (['observe', '--help'], '--no-flush'),
        (['commit', '--help'], 'pending turns'),
    ]:
        with pytest.raises(SystemExit) as exit_info:
            main(args)
        assert exit_info.value.code == 0
        assert expected in capsys.readouterr().out
    assert not home.exists()
