"""Maintainers only. Stage Windows dependencies from uv.lock in a fresh directory."""
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    target = ROOT / "build" / "windows-runtime"
    if target.exists():
        raise SystemExit(f"Move the previous build out of {target} first.")
    with tempfile.TemporaryDirectory() as temp:
        req = Path(temp) / "requirements.txt"
        deps = Path(temp) / "runtime"
        subprocess.run(["uv", "export", "--locked", "--extra", "full", "--no-emit-project",
                        "-o", str(req)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["uv", "pip", "install", "--target", str(deps), "--no-deps",
                        "--only-binary", ":all:", "--python-version", "3.13",
                        "--python-platform", "x86_64-pc-windows-msvc", "--require-hashes",
                        "-r", str(req)], cwd=ROOT, check=True)
        # Exclude host-specific console scripts and their generated metadata.
        for record in deps.glob("*.dist-info/RECORD"):
            with record.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            with record.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(
                    row for row in rows if not row[0].startswith(("bin/", "Scripts/")))
        shutil.copytree(deps, target, ignore=shutil.ignore_patterns(
            "bin", "Scripts", ".lock", "__pycache__", "*.pyc"))
    print(target)


if __name__ == "__main__":
    main()
