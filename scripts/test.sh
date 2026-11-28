#!/usr/bin/env bash
# All tests in one command: synthetic data only, no network, no recordings.
# 全部测试：scripts/test.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
step() { printf '\n\033[1m==> %s\033[0m\n' "$1"; }

step "pytest (tests/)"
uv run --frozen pytest -q

step "shell scripts parse (bash -n)"
for f in $(git ls-files '*.sh'); do bash -n "$f"; done

step "python files compile"
uv run --frozen python -c "import sys, py_compile; [py_compile.compile(f, doraise=True) for f in sys.argv[1:]]" $(git ls-files '*.py')

step "json files parse"
uv run --frozen python -c "import sys, json; [json.load(open(f)) for f in sys.argv[1:]]" $(git ls-files '*.json')

step "privacy check (git-tracked files)"
uv run --frozen python scripts/check_privacy.py

printf '\n\033[1;32mall passed\033[0m\n'
