#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="/app/src:${PYTHONPATH:-}"

if [ "${AUTO_INDEX_KB_ON_START:-true}" = "true" ]; then
  echo "[entrypoint] Ensuring hospital DB is seeded and medical KB is indexed..."
  python /app/src/scripts/seed_and_index.py || echo "[entrypoint] Warning: seed_and_index exited non-zero; continuing server boot."
fi

exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"
