"""Windows checkout entry point. Keep stdout reserved for CLI and JSONL traffic."""
import atexit
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "requirements.txt"


def environment(base, executable, requirements, tag=sys.implementation.cache_tag):
    # The original lock identifies the directory even after an in-place update.
    digest = hashlib.sha256(os.fsencode(executable) + b"\0" + requirements).hexdigest()
    return base / f"{tag}-{digest[:16]}"


def ready(env):
    return (env / ".ready").is_file() and (env / "Scripts" / "python.exe").is_file()


def entries(data):
    """Canonical logical lines from uv export, including markers and wheel hashes."""
    lines = data.decode("utf-8-sig").splitlines()
    logical = "\n".join(line.partition("#")[0].rstrip() for line in lines)
    for line in logical.replace("\\\n", " ").splitlines():
        pin, *hashes = line.strip().split("--hash=")
        if pin.strip():
            yield " ".join([pin.strip(), *sorted("--hash=" + h.strip() for h in hashes)])


def changes(installed, requested):
    # The lock includes transitive dependencies. A removed pin is left installed.
    existing = set(entries(installed))
    return sorted(set(entries(requested)) - existing)


def snapshot(env, requirements):
    # Empty markers predate incremental updates. Only accept a verified legacy path.
    marker = (env / ".ready").read_bytes()
    origin = env / ".kylin-origin"
    return marker or (origin.read_bytes() if origin.is_file() else requirements)


def updated_snapshot(installed, requested):
    # Keep removed distributions for rollback, never claim two versions of a pin.
    def name(line):
        return re.sub(r"[-_.]+", "-", line.partition("==")[0].strip().lower())

    pins = list(entries(requested))
    replaced = {name(line) for line in pins}
    pins.extend(line for line in entries(installed) if name(line) not in replaced)
    return ("\n".join(pins) + "\n").encode()


def original_lock(env, exe, tag, requirements):
    origin = env / ".kylin-origin"
    if origin.is_file():
        options = [origin.read_bytes()]
    else:
        # Legacy versions hashed the exact checkout bytes (including CRLF).
        lf = requirements.replace(b"\r\n", b"\n")
        options = [lf, lf.replace(b"\n", b"\r\n")]
    for original in options:
        if env in (environment(env.parent, str(exe), original, tag),
                   environment(env.parent, str(exe), b"busy\0" + original, tag)):
            return original
    return None


def candidates(current, requirements):
    # pyvenv.cfg is also available in environments created before reuse was added.
    matches = []
    for env in current.parent.glob("cpython-3*-*"):
        if not ready(env):
            continue
        try:
            if env.is_symlink() or (getattr(env.lstat(), "st_file_attributes", 0)
                                    & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                continue
            config = (env / "pyvenv.cfg").read_text(encoding="utf-8")
            fields = dict(line.split(" = ", 1) for line in config.splitlines() if " = " in line)
            exe = Path(fields["executable"])
            major, minor, *_ = fields["version"].split(".")
            if major != "3" or int(minor) < 11 or not exe.is_absolute():
                continue
            if exe.name.lower() != "python.exe" or exe.drive.startswith("\\\\"):
                continue
            if original_lock(env, exe, f"cpython-3{minor}", requirements) is not None:
                matches.append(((env / ".ready").stat().st_mtime, env, exe))
        except (OSError, ValueError, KeyError):
            continue
    for _, env, exe in sorted(matches, reverse=True):
        yield env, exe


def previous_environments(current, requirements):
    for env, exe in candidates(current, requirements):
        try:
            compatible = not changes(snapshot(env, requirements), requirements)
        except (OSError, UnicodeError):
            continue  # Another checkout may have just claimed the marker.
        if env != current and compatible:
            yield env, exe


def reuse(env, exe):
    # Probe before dispatch. Never retry a user command once it has started.
    flags = [str(exe), "-I", "-S", "-B", "-u", "-X", "utf8"]
    probe = ("import sys,site; "
             "assert sys.implementation.cache_tag == sys.argv[1]; "
             "site.addsitedir(sys.argv[2]); "
             "import pydantic_core, yaml, win32api; from cryptography.fernet import Fernet")
    try:
        result = subprocess.run(
            [*flags, "-c", probe, env.name.rsplit("-", 1)[0], str(env / "Lib/site-packages")],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=15)
        if result.returncode:
            return
        result = subprocess.run([*flags, "-X", "kylin_reuse", *sys.argv])
    except (OSError, subprocess.TimeoutExpired):
        return
    raise SystemExit(result.returncode)


def retire(env, exe):
    # On Windows a live worker holds .ready open without delete sharing.
    # Claim the marker before detaching the directory. Never delete in place.
    import msvcrt

    marker = env / ".ready"
    claimed = env / ".retiring"
    detached = env.with_name(f".retired-{os.getpid()}-{time.time_ns()}")
    try:
        with env.with_suffix(".lock").open("a+b") as lock:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                exe.stat()
                return
            except FileNotFoundError:
                pass
            marker.rename(claimed)
            try:
                env.rename(detached)
            except OSError:
                claimed.rename(marker)
                raise
        shutil.rmtree(detached)
    except OSError:
        # An active worker, antivirus or permissions must never block startup.
        return


@contextmanager
def locked(env):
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
        yield


def run_setup(env, delta=None):
    python = str(env / "Scripts" / "python.exe")
    pip = [python, "-I", "-m", "pip"]
    options = ["--disable-pip-version-check", "--no-input", "--timeout=60",
               "--require-hashes", "--only-binary=:all:"]
    # An inherited pip destination must not redirect installs outside the venv.
    child_env = os.environ.copy()
    for name in ("PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_USER"):
        child_env.pop(name, None)
    child_env["PIP_REQUIRE_VIRTUALENV"] = "1"

    def run(command):
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL,
                       stdout=sys.stderr, env=child_env)

    try:
        if delta is None:
            run([sys.executable, "-I", "-m", "venv", str(env)])
            run([*pip, "install", *options, "--force-reinstall", "-r", str(REQUIREMENTS)])
        else:
            with tempfile.TemporaryDirectory(dir=env.parent) as temp:
                patch = Path(temp) / "changes.txt"
                patch.write_text("\n".join(delta) + "\n", encoding="utf-8")
                # The export already pins transitive dependencies. Verify all changed
                # wheels before invalidating the previous installation.
                args = [*options, "--no-deps", "-r", str(patch)]
                run([*pip, "download", *args, "--dest", temp])
                (env / ".ready").rename(env / ".updating")
                run([*pip, "install", *args, "--no-index", "--find-links", temp,
                     "--force-reinstall"])
        run([python, "-I", "-c",
             "import anthropic, openai, win32api, yaml, pydantic_core;"
             "from cryptography.fernet import Fernet; from mcp.server.fastmcp import FastMCP"])
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Dependency setup failed. Check Python, network and permissions, "
                         f"then retry: {exc}") from exc


def install(env, requirements=None):
    """Return False if another worker holds this environment open."""
    if requirements is None:
        requirements = REQUIREMENTS.read_bytes()
    marker = env / ".ready"
    origin = env / ".kylin-origin"
    installed = b""
    if ready(env):
        installed = snapshot(env, requirements)
        if not origin.exists():
            origin.write_bytes(original_lock(env, sys.executable, sys.implementation.cache_tag,
                                             requirements) or requirements)
        delta = changes(installed, requirements)
        if not delta:
            return True
        # The interpreter lock prevents new leases while checking existing readers.
        try:
            marker.rename(env / ".checking")
        except PermissionError:
            return False
        (env / ".checking").rename(marker)
        run_setup(env, delta)
    else:
        marker.unlink(missing_ok=True)
        print("Preparing KylinMemory dependencies (first run or update)...",
              file=sys.stderr, flush=True)
        run_setup(env)
        origin.write_bytes(requirements)
    pending = env / ".updating"
    pending.write_bytes(updated_snapshot(installed, requirements))
    pending.replace(marker)
    return True


def prepare(env, requirements):
    obsolete = None
    if not ready(env) and "kylin_reuse" not in sys._xoptions:
        for previous, exe in previous_environments(env, requirements):
            if exe == Path(sys.executable):
                break
            if exe.is_file():
                reuse(previous, exe)
            elif obsolete is None:
                obsolete = previous, exe

    # Serialize selection, updates and lease acquisition across checkouts. The
    # interpreter lock stays outside the environment even when the lockfile changes.
    base = env.parent
    with locked(environment(base, sys.executable, b"setup")):
        local = [old for old, exe in candidates(env, requirements)
                 if exe == Path(sys.executable)
                 and old.name.startswith(sys.implementation.cache_tag + "-")]
        local.sort(key=lambda old: len(changes(snapshot(old, requirements), requirements)))
        if env not in local:
            local.append(env)
        else:
            local.append(environment(base, sys.executable, b"busy\0" + requirements))
        for candidate in local:
            if install(candidate, requirements):
                lease = (candidate / ".ready").open("rb")
                atexit.register(lease.close)
                break
        else:
            raise SystemExit("KylinMemory environments busy. Retry when another worker exits.")
    if obsolete:
        retire(*obsolete)
    return candidate


def activate():
    if (sys.implementation.name != "cpython" or sys.version_info < (3, 11)
            or sysconfig.get_platform() != "win-amd64"
            or sysconfig.get_config_var("Py_GIL_DISABLED") or hasattr(sys, "gettotalrefcount")):
        raise SystemExit("Install standard CPython 3.11+ for Windows x64.")
    base = Path(os.environ["LOCALAPPDATA"]) / "KylinMemory" / "envs"
    requirements = REQUIREMENTS.read_bytes()
    env = environment(base, sys.executable, requirements)
    env = prepare(env, requirements)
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
