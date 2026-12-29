#!/usr/bin/env bash
# 无 pytest 环境下的单测自检入口（CI 仍用 pytest）
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
fail=0
for f in tests/unit/test_*.py; do
  echo "===== $f ====="
  if ! "$PY" "$f"; then fail=1; fi
  echo
done
exit $fail
