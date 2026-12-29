"""Windows checkout entry point. Keep stdout reserved for CLI and JSONL traffic."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"


def environment(base, executable, requirements):
    # A different interpreter or dependency set must never mutate a running worker.
    digest = hashlib.sha256(os.fsencode(executable) + b"\0" + requirements).hexdigest()
    return base / f"{sys.implementation.cache_tag}-{digest[:16]}"


def install(env):
    python = env / "Scripts" / "python.exe"
    marker = env / ".ready"
    if marker.is_file() and python.is_file():
        return

    import msvcrt

    env.parent.mkdir(parents=True, exist_ok=True)
    # The OS releases the lock even if DSH terminates during the download.
    with env.with_suffix(".lock").open("a+b") as lock:
        deadline = time.monotonic() + 600
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise SystemExit("Timed out waiting for KylinMemory dependencies.")
                time.sleep(0.25)
        if marker.is_file() and python.is_file():
            return
        marker.unlink(missing_ok=True)
        print("Preparing KylinMemory dependencies (first run or update)...",
              file=sys.stderr, flush=True)
        commands = [
            [sys.executable, "-I", "-m", "venv", str(env)],
            [str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check",
             "--no-input", "--timeout=60", "--require-hashes", "--only-binary=:all:", "--force-reinstall",
             "-r", str(REQUIREMENTS)],
            [str(python), "-I", "-c",
             "import anthropic, openai, win32api, yaml, pydantic_core;"
             "from cryptography.fernet import Fernet; from mcp.server.fastmcp import FastMCP"],
        ]
        # An inherited pip destination must not redirect installs outside the venv.
        child_env = os.environ.copy()
        for name in ("PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER"):
            child_env.pop(name, None)
        child_env["PIP_REQUIRE_VIRTUALENV"] = "1"
        try:
            for command in commands:
                subprocess.run(command, check=True, stdin=subprocess.DEVNULL,
                               stdout=sys.stderr, env=child_env)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Dependency setup failed. Check Python, network and permissions, "
                             f"then retry: {exc}") from exc
        marker.touch()


def activate():
    if (sys.implementation.name != "cpython" or sys.version_info < (3, 11)
            or sysconfig.get_platform() != "win-amd64"
            or sysconfig.get_config_var("Py_GIL_DISABLED") or hasattr(sys, "gettotalrefcount")):
        raise SystemExit("Install standard CPython 3.11+ for Windows x64.")
    base = Path(os.environ["LOCALAPPDATA"]) / "KylinMemory" / "envs"
    env = environment(base, sys.executable, REQUIREMENTS.read_bytes())
    install(env)
    # -I -S excludes global packages. Process the private pywin32 .pth in this
    # process so DSH can supervise the actual worker and its original pipes.
    import site
    sys.path.insert(0, str(ROOT.parent / "src"))
    site.addsitedir(str(env / "Lib" / "site-packages"))


def self_test():
    import sqlite3
    from contextlib import closing

    import anthropic
    import openai
    import win32api
    import yaml
    from cryptography.fernet import Fernet
    from kylinmemory.interfaces.mcp import require_fastmcp

    require_fastmcp()
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(content)")
    cipher = Fernet(Fernet.generate_key())
    if cipher.decrypt(cipher.encrypt(b"ok")) != b"ok":
        raise RuntimeError("Encryption self-test failed")
    print(f"Windows self-test passed (Python {sys.version.split()[0]}, "
          f"OpenAI {openai.__version__}, Anthropic {anthropic.__version__}, "
          f"PyYAML {yaml.__version__}, win32 {win32api.GetVersion()}, MCP, FTS5, crypto)")


if __name__ == "__main__":
    activate()
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        sys.exit(0)
    if sys.argv[1:2] == ["--profile-cli"]:
        del sys.argv[1]
        from kylinmemory.user_profile.cli import main
    else:
        from kylinmemory.interfaces.cli import main
    sys.exit(main())
