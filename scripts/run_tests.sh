#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TZ=UTC LANG=C.UTF-8 PYTHONHASHSEED=0
if [[ -z ${MEMORY_PYTHON:-} ]]; then
  MEMORY_PYTHON=python3
  if [[ -x .venv/bin/python ]]; then MEMORY_PYTHON=.venv/bin/python; fi
fi
python_args=(-B)
if [[ ${MEMORY_TEST_INSTALLED:-0} == 1 ]]; then
  unset PYTHONPATH
  python_args+=(-I)
else
  # CLI tests launch subprocesses from temporary working directories.
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
fi

# Keep ordinary pytest arguments and explicit paths working as before.
case ${1:-} in
  --unit|--module|--list|--help|-h) mode=$1 ;;
  --) shift; exec "$MEMORY_PYTHON" "${python_args[@]}" -m pytest "$@" ;;
  *) exec "$MEMORY_PYTHON" "${python_args[@]}" -m pytest "$@" ;;
esac
# The legacy plugin import and registration template are covered by interfaces.
modules=()
for package in src/kylinmemory/*/__init__.py; do
  directory=${package%/*}
  name=${directory##*/}
  case $name in _vendor|integration|plugin_template) continue ;; esac
  modules+=("$name")
done
extra_suites=(integration regression vendor)
case $mode in
  --help|-h)
    cat <<'HELP'
Usage: bash scripts/run_tests.sh [pytest options or paths]
       bash scripts/run_tests.sh --unit NAME|all [pytest options]
       bash scripts/run_tests.sh --module NAME|all [pytest options]
       bash scripts/run_tests.sh --list

  --unit    Run focused tests without loading the full memory runtime.
  --module  Run every test in a module directory, including integration cases.
  all       Run each selected suite in a fresh process and report failures.

Examples:
  bash scripts/run_tests.sh --unit retrieval -q
  bash scripts/run_tests.sh --module interfaces -q
  bash scripts/run_tests.sh --module all -q
  bash scripts/run_tests.sh -q
  bash scripts/run_tests.sh -- --help    # pytest help
HELP
    exit 0 ;;
  --list)
    printf 'Unit and module suites: %s\n' "${modules[*]}"
    printf 'Additional module suites: %s\n' "${extra_suites[*]}"
    exit 0 ;;
esac
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 $mode NAME|all [pytest options]" >&2
  exit 2
fi
selection=$2
shift 2
if [[ $mode == --module ]]; then
  modules+=("${extra_suites[@]}")
else
  export MEMORY_UNIT_ONLY=1
fi

# Each suite gets fresh imports, router caches and pytest fixtures.
failed=()
ran=0
for name in "${modules[@]}"; do
  if [[ $selection != all && $selection != "$name" ]]; then continue; fi
  ran=1
  target="tests/$name"
  if [[ $mode == --unit ]]; then target+="/test_${name}_unit.py"; fi
  echo "=== $target ==="
  if ! "$MEMORY_PYTHON" "${python_args[@]}" -m pytest "$target" "$@"; then
    failed+=("$name")
  fi
done
if [[ $ran == 0 ]]; then
  echo "Unknown suite '$selection'. Choose all or one of: ${modules[*]}" >&2
  exit 2
fi
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Failed suites: ${failed[*]}" >&2
  exit 1
fi
