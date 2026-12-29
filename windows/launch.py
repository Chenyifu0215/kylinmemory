"""Isolated Windows entry point for the repository checkout."""
import sys
import sysconfig
from pathlib import Path


def activate():
    if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 13)
            or sysconfig.get_platform() != "win-amd64"
            or sysconfig.get_config_var("Py_GIL_DISABLED") or hasattr(sys, "gettotalrefcount")):
        raise SystemExit("Install standard CPython 3.13.x for Windows x64.")
    root = Path(__file__).resolve().parent
    deps = root / "runtime"
    if not (deps / "pywin32.pth").is_file():
        raise SystemExit("Missing windows/runtime. Download the entire repository.")
    sys.path.insert(0, str(root.parent / "src"))
    # -S skips system site-packages. Process only the bundled pywin32 paths.
    import site
    site.addsitedir(str(deps))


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
