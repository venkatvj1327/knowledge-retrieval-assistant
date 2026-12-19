# Reproduce everything from a clean clone. Python 3.12 is required (see README).
PY := .venv/bin/python

.PHONY: setup corpus profile golden index test eval sweep redteam demo-rollback demo-fallback demo-router ui llm-check all

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python $(PY) -r requirements.txt

corpus:            ## synthetic manuals (PDF), wiki (md), tickets (jsonl), manifest
	$(PY) -m corpus.generate

profile:           ## corpus/profile.md with counts, token lengths, literal identifiers
	$(PY) -m app.cli profile

golden:            ## eval/golden_set.jsonl (103 items, deterministic)
	$(PY) -m eval.build_golden

index:             ## build the v1 and v2 indexes (cached under index/)
	$(PY) -m app.cli build --pipeline v1
	$(PY) -m app.cli build --pipeline v2

test:              ## unit and integration tests
	$(PY) -m pytest tests -q

eval: index        ## KPI runs for v1 and v2 with the stub generator
	$(PY) -m eval.run --pipeline v1 --llm stub
	$(PY) -m eval.run --pipeline v2 --llm stub

sweep:             ## threshold, context, ablation, chunking and embedder sweeps (about 30 min on CPU)
	$(PY) -m eval.sweep

redteam:           ## R1-R4 red-team run, writes redteam/LOG.md
	$(PY) -m redteam.run

demo-rollback:     ## live rollback v2 -> v1 -> v2
	bash demo/rollback.sh

demo-fallback:     ## live fault injection, one per failure mode
	bash demo/fallback.sh

demo-router:       ## routing table for 20 queries, with a cost ceiling that forces a downgrade
	$(PY) -m app.cli route-batch demo/router_batch.jsonl --pipeline v2 --budget 12

ui:                ## Streamlit UI
	$(PY) -m streamlit run app/ui.py

llm-check:         ## one live OpenRouter call per model (needs OPENROUTER_API_KEY in .env)
	$(PY) -m app.cli llm-check

all: corpus profile golden index test eval redteam
