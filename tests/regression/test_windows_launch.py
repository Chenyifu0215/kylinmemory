"""Exercise the checkout bootstrap without downloading packages or using a real profile."""
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


launch = runpy.run_path(str(Path(__file__).parents[2] / "windows" / "launch.py"))


def test_environment_tracks_python_and_requirements(tmp_path):
    location = launch["environment"]
    env = location(tmp_path, "python.exe", b"one")
    assert env == location(tmp_path, "python.exe", b"one")
    assert env != location(tmp_path, "another.exe", b"one")
    assert env != location(tmp_path, "python.exe", b"two")


def test_setup_retries_and_reuses_only_verified_environment(tmp_path, monkeypatch):
    env = tmp_path / "envs" / "test"
    calls = []
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_NBLCK=1, locking=lambda *args: None))
    monkeypatch.setenv("PIP_TARGET", "unrelated")

    def run(command, **options):
        calls.append(command)
        assert "PIP_TARGET" not in options["env"]
        assert options["stdout"] is sys.stderr
        if "venv" in command:
            (env / "Scripts").mkdir(parents=True, exist_ok=True)
            (env / "Scripts" / "python.exe").touch()
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit, match="setup failed"):
        launch["install"](env)
    assert not (env / ".ready").exists()
    launch["install"](env)
    assert (env / ".ready").is_file()
    assert "--require-hashes" in calls[3]
    assert "-c" in calls[4]
    launch["install"](env)
    assert len(calls) == 5
