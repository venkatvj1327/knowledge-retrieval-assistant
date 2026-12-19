"""LLM-judge for hallucination: is each answer claim supported by the text it cites?

Calls the judge model through OpenRouter (needs OPENROUTER_API_KEY in .env or the environment).
Reads an eval results file, judges every non-refused answer, and writes <name>.judge.json next to it.
The lexical grounding check in eval/run.py is a proxy; this is the measure to report once a key is available.

  python -m eval.judge eval/results/v2.json [--limit 30]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from app.config import SONNET, load_config
from app.defenses import split_sentences

JUDGE_SYSTEM = (
    "You audit answers from a support assistant. For each numbered claim, decide whether the cited source text "
    "supports it. A claim is supported only if the source states it (paraphrase is fine). "
    "Reply with JSON only: {\"claims\": [{\"claim\": \"...\", \"supported\": true|false}]}."
)


def _claims(answer_text: str) -> list[str]:
    return [s for s in split_sentences(answer_text)
            if not s.startswith("Note:") and not s.startswith("I don't know")]


def build_judge_prompt(answer_text: str, cited_texts: dict[str, str]) -> str:
    srcs = "\n".join(f'<source id="{sid}">\n{txt}\n</source>' for sid, txt in cited_texts.items())
    return f"Sources:\n{srcs}\n\nAnswer to audit:\n{answer_text}"


def parse_judge_reply(text: str) -> list[dict]:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return []
    data = json.loads(m.group(0))
    return [c for c in data.get("claims", []) if isinstance(c, dict) and "supported" in c]


def judge_row(client, model: str, row: dict, chunk_text: dict[str, str]) -> dict:
    """Judge one result row. `row['citations']` must map sids to chunk ids (added by eval/run.py).

    `client` is any object with `complete(model, system, user, max_tokens, temperature) -> str`,
    e.g. app.generation.OpenRouterLLM.
    """
    sid_to_chunk = {c["sid"]: c["chunk_id"] for c in row.get("citations", [])}
    cited = {sid: chunk_text[cid] for sid, cid in sid_to_chunk.items() if cid in chunk_text}
    reply = client.complete(model=model, system=JUDGE_SYSTEM,
                            user=build_judge_prompt(row["answer"], cited), max_tokens=800, temperature=0.0)
    claims = parse_judge_reply(reply)
    supported = sum(1 for c in claims if c["supported"])
    return {"id": row["id"], "claims": len(claims), "supported": supported, "judge_reply": reply}


def run(results_path: Path, limit: int | None = None, client=None, model: str = SONNET) -> dict:
    from app.ingest import load_corpus
    res = json.loads(results_path.read_text())
    cfg = load_config(res["pipeline_version"], res.get("overrides") or None)
    chunks = load_corpus(cfg.chunking, cfg.stale_after_days, cfg.reference_date)
    chunk_text = {c.id: c.text for c in chunks}
    if client is None:
        from app.generation import OpenRouterLLM
        client = OpenRouterLLM(timeout_s=60, max_tokens=800, temperature=0.0)
    rows = [r for r in res["rows"] if not r["refused"]]
    if limit:
        rows = rows[:limit]
    judged = [judge_row(client, model, r, chunk_text) for r in rows]
    total = sum(j["claims"] for j in judged)
    ok = sum(j["supported"] for j in judged)
    out = {"model": model, "answers": len(judged), "claims": total, "supported": ok,
           "unsupported_rate": round(1 - ok / total, 3) if total else None, "rows": judged}
    results_path.with_suffix(".judge.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set: the LLM judge needs a key (see README, "
                         "'Using your OpenRouter key'). The stub run is unaffected.")
    out = run(Path(args.results), args.limit)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
