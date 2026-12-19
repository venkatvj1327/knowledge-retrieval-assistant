#!/usr/bin/env bash
# Live demo: simulate each failure and show the fallback that fires. Project root:  bash demo/fallback.sh
set -euo pipefail
PY=".venv/bin/python"
Q="Has anyone fixed E-4071 on a NetHub before, and what was the fix?"   # complex query, so it routes to Sonnet
for F in none retriever_timeout reranker_error generator_timeout generator_error; do
  echo "== inject: $F"
  if [ "$F" = none ]; then INJ=""; else INJ="--inject $F"; fi
  $PY -m app.cli ask "$Q" --pipeline v2 --llm stub $INJ --no-log | sed -n '1p;/Fallbacks used/p' || true
  echo
done
