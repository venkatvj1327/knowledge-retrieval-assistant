#!/usr/bin/env bash
# Live demo: roll back from v2 to v1 and show that retrieval changes, then roll forward again.
# Run from the project root:  bash demo/rollback.sh
set -euo pipefail
PY=".venv/bin/python"
Q="What does error E-4071 mean on the NetHub R7?"

echo "== 1. Active version and v2 answer"
$PY -m app.cli rollback --to v2 >/dev/null
$PY -m app.cli ask "$Q" --pipeline v2 --llm stub --json | $PY -c '
import json,sys; a=json.load(sys.stdin)
print("version:", a["pipeline_version"], "| route:", a["route_rule"])
print("context:", a["context_ids"])
print("answer :", a["text"].splitlines()[0][:150])'

echo; echo "== 2. Roll back to v1 (live)"
$PY -m app.cli rollback --to v1

echo; echo "== 3. Same question on v1 (active version is now v1)"
$PY -m app.cli ask "$Q" --llm stub --json | $PY -c '
import json,sys; a=json.load(sys.stdin)
print("version:", a["pipeline_version"], "| route:", a["route_rule"])
print("context:", a["context_ids"])
print("answer :", a["text"].splitlines()[0][:150])'

echo; echo "== 4. Roll forward to v2"
$PY -m app.cli rollback --to v2
