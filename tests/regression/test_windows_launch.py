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


def old_environment(base, requirements=b"locked"):
    exe = base / "previous" / "python.exe"
    env = launch["environment"](base, str(exe), requirements, "cpython-311")
    (env / "Scripts").mkdir(parents=True)
    (env / "Scripts/python.exe").touch()
    (env / ".ready").touch()
    (env / "pyvenv.cfg").write_text(f"executable = {exe}\nversion = 3.11.2\n", encoding="utf-8")
    return env, exe


def test_only_recognizes_matching_complete_environments(tmp_path):
    old, exe = old_environment(tmp_path)
    old_environment(tmp_path, b"different")
    find = launch["previous_environments"]
    current = tmp_path / "new"
    assert list(find(current, b"locked")) == [(old, exe)]
    assert not list(find(old, b"locked"))
    (old / ".ready").unlink()
    assert not list(find(current, b"locked"))
    (old / ".ready").touch()
    (old / "pyvenv.cfg").write_text("not a Python environment")
    assert not list(find(current, b"locked"))


def test_reuse_forwards_arguments_and_never_replays_a_failed_command(tmp_path, monkeypatch):
    old, exe = old_environment(tmp_path)
    exe.parent.mkdir()
    exe.touch()
    calls = []

    def run(command, **options):
        calls.append(command)
        return SimpleNamespace(returncode=0 if len(calls) == 1 else 9)

    monkeypatch.setattr(sys, "argv", ["worker.py", "data directory"])
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit) as error:
        launch["prepare"](tmp_path / "new", b"locked")
    assert error.value.code == 9
    assert len(calls) == 2
    assert calls[1][0] == str(exe)
    assert calls[1][-2:] == sys.argv


def test_retire_only_after_successful_switch(tmp_path, monkeypatch):
    old, exe = old_environment(tmp_path)
    current = tmp_path / "new"
    prepare = launch["prepare"]
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(LK_NBLCK=1, locking=lambda *args: None))

    def fail(env, requirements):
        raise SystemExit("no network")

    monkeypatch.setitem(prepare.__globals__, "install", fail)
    with pytest.raises(SystemExit, match="no network"):
        prepare(current, b"locked")
    assert old.exists()

    def succeed(env, requirements):
        env.mkdir()
        (env / ".ready").touch()
        return True

    monkeypatch.setitem(prepare.__globals__, "install", succeed)
    monkeypatch.setattr(prepare.__globals__["atexit"], "register", lambda close: close())
    prepare(current, b"locked")
    assert not old.exists()
    assert current.exists()


def test_uv_lock_formatting_is_not_an_update():
    before = (b"# generated\r\na==1 \\\r\n   --hash=sha256:b \\\r\n   --hash=sha256:a\r\n"
              b"   # via b\r\nb==2 ; sys_platform == 'win32' --hash=sha256:c\r\n")
    after = (b"b==2 ; sys_platform == 'win32' --hash=sha256:c # note\n\n"
             b"a==1 --hash=sha256:a --hash=sha256:b\n")
    changes = launch["changes"]
    assert changes(before, after) == []
    assert changes(before, after.replace(b"sha256:c", b"sha256:d")) == [
        "b==2 ; sys_platform == 'win32' --hash=sha256:d"]
    assert changes(before, after.replace(b"win32", b"linux"))


def test_incremental_add_upgrade_remove_and_restore(tmp_path, monkeypatch):
    install = launch["install"]
    calls = []

    def setup(env, delta=None):
        calls.append(delta)
        (env / "Scripts").mkdir(parents=True, exist_ok=True)
        (env / "Scripts/python.exe").touch()

    monkeypatch.setitem(install.__globals__, "run_setup", setup)
    env = tmp_path / "test"
    assert install(env, b"a==1\nb==1")
    assert install(env, b"# reordered\nb==1\na==1")
    assert install(env, b"a==1\nb==1\nc==1")
    assert install(env, b"a==2\nc==1")
    assert install(env, b"a==2")
    assert install(env, b"b==1\na==2\nc==1")
    assert install(env, b"a==1")
    assert calls == [None, ["c==1"], ["a==2"], ["a==1"]]


def test_download_failure_keeps_verified_snapshot(tmp_path, monkeypatch):
    old, _ = old_environment(tmp_path)
    (old / ".ready").write_bytes(b"a==1")
    commands = []

    def unavailable(command, **kwargs):
        commands.append(command)
        assert Path(command[command.index("-r") + 1]).read_text().strip() == "b==1"
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", unavailable)
    with pytest.raises(SystemExit, match="setup failed"):
        launch["install"](old, b"a==1\nb==1")
    assert len(commands) == 1
    assert {"download", "--no-deps", "--require-hashes"} <= set(commands[0])
    assert (old / ".ready").read_bytes() == b"a==1"


def test_busy_environment_is_not_modified(tmp_path, monkeypatch):
    old, _ = old_environment(tmp_path)
    (old / ".ready").write_bytes(b"a==1")

    def busy(*args):
        raise PermissionError

    monkeypatch.setattr(Path, "rename", busy)
    assert not launch["install"](old, b"a==2")
    assert (old / ".ready").read_bytes() == b"a==1"
