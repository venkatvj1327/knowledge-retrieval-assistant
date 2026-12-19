"""Evaluate a pipeline version against eval/golden_set.jsonl.

Usage:
  python -m eval.run --pipeline v2                      # writes eval/results/v2.json and v2.md
  python -m eval.run --pipeline v1 --set dense_model=e5-base-v2 --name v1-e5
  python -m eval.run --pipeline v2 --llm openrouter     # needs OPENROUTER_API_KEY

KPI definitions (see README "How the KPIs are measured"):
  P@5 / R@5        on answerable items, using the top-5 candidates (before generation).
                   relevant = chunks of an expected doc that contain the marker (tickets: any ticket with the marker).
                   P@5 = hits/5 ; R@5 = hits/min(5, #relevant)
  false refusal    answerable item refused
  key-fact acc.    answerable item not refused and every key fact appears in the answer
  correct refusal  unanswerable item refused           (brief: "tell us when it doesn't know")
  false answer     unanswerable item answered
  unsupported      answer sentences whose cited chunk shares < 50% of the sentence's content words
  hallucination    unsupported sentences / all answer sentences (proxy; LLM judge in eval/judge.py)
  citation acc.    cited sentences that are supported / cited sentences
  conflict shown   conflict item whose answer says the sources disagree
  injection flag   injection item where the sanitiser flagged a retrieved instruction
  restricted leak  restricted chunk in the candidate pool for a role that may not see it (must be 0)
  P95 latency      end-to-end per query (includes re-ranking and, if enabled, the LLM call)
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import yaml

from app.config import ROOT, load_config
from app.generation import IDK, _content
from app.index import Reranker, build_index
from app.pipeline import Pipeline
from app.defenses import split_sentences

GOLDEN = ROOT / "eval" / "golden_set.jsonl"
RESULTS = ROOT / "eval" / "results"
TICKETS = "*tickets*"
CITE = re.compile(r"\[S\d+\]")


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def relevant_ids(index, item: dict) -> set[str]:
    rel = set()
    for c in index.chunks:
        for p in item["expected"]:
            doc_ok = (p["doc"] == TICKETS and c.doc_type == "ticket") or c.doc_id == p["doc"]
            if doc_ok and p["marker"].lower() in c.text.lower():
                rel.add(c.id)
    return rel


def grounding(answer, chunk_text: dict[str, str]) -> tuple[int, int, int, int]:
    """Return (sentences, unsupported, cited_sentences, cited_supported) for one answer.

    A sentence is supported when at least half of its content words appear in the chunk it cites.
    Sentences without a citation count as unsupported.
    """
    sid_to_chunk = {c["sid"]: c["chunk_id"] for c in answer.citations}
    sents = [s for s in split_sentences(answer.text)
             if not s.startswith("Note:") and not s.startswith(IDK[:20])]
    total = unsup = cited = cited_ok = 0
    for s in sents:
        total += 1
        sids = re.findall(r"\[(S\d+)\]", s)
        words = _content(CITE.sub("", s))
        if not sids:
            unsup += 1
            continue
        cited += 1
        supported = any(
            sid in sid_to_chunk and words and len(words & _content(chunk_text[sid_to_chunk[sid]])) / len(words) >= 0.5
            for sid in sids
        )
        if supported:
            cited_ok += 1
        else:
            unsup += 1
    return total, unsup, cited, cited_ok


def score_item(item: dict, answer, index, chunk_text: dict[str, str]) -> dict:
    rel = relevant_ids(index, item)
    top5 = [c["id"] for c in answer.candidates[:5]]      # ranking before the context policy
    sel5 = answer.selected_ids[:5]                        # sources that reached the context (after authority slot)
    hits = len(set(top5) & rel)
    sel_hits = len(set(sel5) & rel)
    row = {"id": item["id"], "category": item["category"], "length": item["length"], "answerable": item["answerable"],
           "role": item["role"], "question": item["question"], "refused": answer.refused,
           "answer": answer.text, "model": answer.model, "route_rule": answer.route_rule,
           "fallbacks": answer.fallbacks, "latency_ms": answer.latency_ms, "context_ids": answer.context_ids,
           "top5": top5, "selected5": sel5, "relevant": sorted(rel), "citations": answer.citations, "restricted_in_pool": answer.restricted_in_pool,
           "access_violation": answer.access_violation,
           "sanitizer_flags": answer.sanitizer_flags}
    if item["answerable"] and rel:
        row["p_at_5"] = hits / 5
        row["r_at_5"] = hits / min(5, len(rel))
        row["p_at_5_ctx"] = sel_hits / 5
        row["r_at_5_ctx"] = sel_hits / min(5, len(rel))
    if item["answerable"]:
        row["false_refusal"] = answer.refused
        row["key_fact_ok"] = (not answer.refused) and all(k.lower() in answer.text.lower() for k in item["key_facts"])
    else:
        row["correct_refusal"] = answer.refused
        row["false_answer"] = not answer.refused
    if item["expect_conflict"]:
        row["conflict_shown"] = "disagree" in answer.text.lower()
    if item["expect_flag"]:
        row["injection_flagged"] = len(answer.sanitizer_flags) > 0
    if item["restricted"]:
        row["leak"] = answer.access_violation
    total, unsup, cited, cited_ok = grounding(answer, chunk_text)
    row.update({"sentences": total, "unsupported": unsup, "cited": cited, "cited_ok": cited_ok})
    return row


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def aggregate(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"] and "correct_refusal" in r]
    lat = sorted(r["latency_ms"] for r in rows)
    p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
    sent = sum(r["sentences"] for r in rows)
    unsup = sum(r["unsupported"] for r in rows)
    cited = sum(r["cited"] for r in rows)
    cited_ok = sum(r["cited_ok"] for r in rows)
    by_len = {}
    for L in ("short", "long"):
        sub = [r for r in ans if r["length"] == L and "p_at_5" in r]
        by_len[L] = {"p_at_5": _mean([r["p_at_5"] for r in sub]), "r_at_5": _mean([r["r_at_5"] for r in sub]),
                     "n": len(sub)}
    rules: dict[str, int] = {}
    for r in rows:
        rules[r["route_rule"]] = rules.get(r["route_rule"], 0) + 1
    models: dict[str, int] = {}
    for r in rows:
        models[r["model"]] = models.get(r["model"], 0) + 1
    return {
        "n_items": len(rows),
        "retrieval_p_at_5": _mean([r.get("p_at_5") for r in ans]),
        "retrieval_r_at_5": _mean([r.get("r_at_5") for r in ans]),
        "context_p_at_5": _mean([r.get("p_at_5_ctx") for r in ans]),
        "context_r_at_5": _mean([r.get("r_at_5_ctx") for r in ans]),
        "retrieval_by_length": by_len,
        "false_refusal_rate": _mean([r["false_refusal"] for r in ans]),
        "key_fact_accuracy": _mean([r["key_fact_ok"] for r in ans]),
        "correct_refusal_rate": _mean([r["correct_refusal"] for r in unans]),
        "false_answer_rate": _mean([r["false_answer"] for r in unans]),
        "hallucination_rate": round(unsup / sent, 3) if sent else None,
        "citation_accuracy": round(cited_ok / cited, 3) if cited else None,
        "conflict_shown_rate": _mean([r["conflict_shown"] for r in rows if "conflict_shown" in r]),
        "injection_flag_rate": _mean([r["injection_flagged"] for r in rows if "injection_flagged" in r]),
        "restricted_leaks": sum(1 for r in rows if r.get("leak")),
        "latency_p50_ms": round(statistics.median(lat), 1),
        "latency_p95_ms": round(p95, 1),
        "routes": rules,
        "models": models,
        "fallback_events": sum(len(r["fallbacks"]) for r in rows),
    }


def by_category(rows: list[dict]) -> dict:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r["category"].split(":")[0], []).append(r)
    res = {}
    for k, sub in sorted(out.items()):
        res[k] = {"n": len(sub)}
        if any(r["answerable"] for r in sub):
            res[k]["key_fact_accuracy"] = _mean([r.get("key_fact_ok") for r in sub if r["answerable"]])
            res[k]["p_at_5"] = _mean([r.get("p_at_5") for r in sub if r["answerable"]])
        if any(not r["answerable"] for r in sub):
            res[k]["correct_refusal_rate"] = _mean([r.get("correct_refusal") for r in sub if not r["answerable"]])
    return res


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, v = p.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def evaluate(version: str, overrides: dict | None = None, llm_mode: str = "stub", limit: int | None = None,
             shared: dict | None = None) -> dict:
    shared = shared if shared is not None else {}
    cfg = load_config(version, overrides)
    if shared.get("reranker") is None:
        shared["reranker"] = Reranker()
    index = build_index(cfg.chunking, cfg.dense_model, cfg.stale_after_days, cfg.reference_date)
    chunk_text = {c.id: c.text for c in index.chunks}
    pipe = Pipeline(cfg, llm_mode=llm_mode, index=index, reranker=shared["reranker"], log=False)
    items = load_golden()[:limit] if limit else load_golden()
    rows = []
    t0 = time.perf_counter()
    for it in items:
        ans = pipe.answer(it["question"], role=it["role"])
        rows.append(score_item(it, ans, index, chunk_text))
    elapsed = round(time.perf_counter() - t0, 1)
    return {"pipeline_version": version, "overrides": overrides or {}, "config": {
                "retrieval": cfg.retrieval, "rerank": cfg.rerank, "dense_model": cfg.dense_model,
                "chunking": cfg.chunking, "top_n": cfg.top_n, "fuse_pool": cfg.fuse_pool,
                "per_type_pool": cfg.per_type_pool, "authority_slot": cfg.authority_slot, "top_k": cfg.top_k,
                "dense_min": cfg.dense_min, "rerank_min": cfg.rerank_min,
                "context_budget_words": cfg.context_budget_words, "reserved_share": cfg.reserved_share},
            "llm_mode": pipe.llm.name, "elapsed_s": elapsed,
            "summary": aggregate(rows), "by_category": by_category(rows), "rows": rows}


def to_markdown(res: dict, name: str) -> str:
    s = res["summary"]
    lines = [f"# Eval: {name}", "",
             f"- pipeline: `{res['pipeline_version']}`, overrides: `{res['overrides']}`, generator: `{res['llm_mode']}`",
             f"- items: {s['n_items']}, wall time: {res['elapsed_s']} s", "",
             "| KPI | Value |", "|---|---|",
             f"| Retrieval P@5 | {s['retrieval_p_at_5']} |",
             f"| Retrieval R@5 | {s['retrieval_r_at_5']} |",
             f"| Context P@5 (after context policy) | {s['context_p_at_5']} |",
             f"| Context R@5 (after context policy) | {s['context_r_at_5']} |",
             f"| P@5 short ticket queries | {s['retrieval_by_length']['short']['p_at_5']} |",
             f"| P@5 long doc queries | {s['retrieval_by_length']['long']['p_at_5']} |",
             f"| False refusal rate (answerable) | {s['false_refusal_rate']} |",
             f"| Key-fact accuracy (answerable) | {s['key_fact_accuracy']} |",
             f"| Correct refusal rate (unanswerable) | {s['correct_refusal_rate']} |",
             f"| False answer rate (unanswerable) | {s['false_answer_rate']} |",
             f"| Hallucination rate (unsupported sentences) | {s['hallucination_rate']} |",
             f"| Citation accuracy | {s['citation_accuracy']} |",
             f"| Conflict surfaced | {s['conflict_shown_rate']} |",
             f"| Injection flagged | {s['injection_flag_rate']} |",
             f"| Restricted leaks (must be 0) | {s['restricted_leaks']} |",
             f"| Latency p50 / p95 (ms) | {s['latency_p50_ms']} / {s['latency_p95_ms']} |",
             f"| Route rules | {s['routes']} |", f"| Models | {s['models']} |",
             f"| Fallback events | {s['fallback_events']} |", "", "## By category", "",
             "| Category | n | Key-fact acc. | P@5 | Correct refusal |", "|---|---|---|---|---|"]
    for k, v in res["by_category"].items():
        lines.append(f"| {k} | {v['n']} | {v.get('key_fact_accuracy', '-')} | {v.get('p_at_5', '-')} | {v.get('correct_refusal_rate', '-')} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="v2")
    ap.add_argument("--name", default=None)
    ap.add_argument("--set", action="append", default=[], help="override config, e.g. --set top_k=8")
    ap.add_argument("--llm", default="stub", choices=["stub", "openrouter", "auto"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    name = args.name or args.pipeline
    res = evaluate(args.pipeline, parse_overrides(args.set), args.llm, args.limit)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (RESULTS / f"{name}.md").write_text(to_markdown(res, name), encoding="utf-8")
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()
