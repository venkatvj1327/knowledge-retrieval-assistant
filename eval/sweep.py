"""Hyperparameter and architecture sweeps against the golden set (stub generator).

Writes eval/results/sweep.md and sweep.json. Each row is one full evaluation run.

  python -m eval.sweep                  # all sweeps (about 20-30 min on this CPU)
  python -m eval.sweep --only threshold # one sweep: threshold | context | ablation | chunking | embedder

Selection criterion for thresholds: behaviour accuracy = share of items handled correctly,
where answerable items are correct when answered with every key fact, and unanswerable items
are correct when refused. Ties go to the lower false-answer rate.
"""
from __future__ import annotations

import argparse
import json

from eval.run import RESULTS, evaluate
from app.index import Reranker

def behaviour_accuracy(s: dict, n_ans: int, n_unans: int) -> float:
    key = s["key_fact_accuracy"] or 0.0
    corr = s["correct_refusal_rate"] or 0.0
    return round((key * n_ans + corr * n_unans) / (n_ans + n_unans), 3)


def sweep_threshold(shared, n_ans, n_unans):
    out = []
    # Re-ranker scores are sigmoid-bounded in (0, 1); relevant sources sit near 1.0 (see README).
    for tau in [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995]:
        r = evaluate("v2", {"rerank_min": tau}, shared=shared)
        s = r["summary"]
        out.append({"setting": f"rerank_min={tau}", **_row(s, n_ans, n_unans)})
    return out


def sweep_context(shared, n_ans, n_unans):
    out = []
    for top_k in [3, 5, 8]:
        for reserved in [0.0, 0.4, 0.6]:
            for budget in [150, 300]:
                ov = {"top_k": top_k, "reserved_share": reserved, "context_budget_words": budget}
                r = evaluate("v2", ov, shared=shared)
                out.append({"setting": f"top_k={top_k} reserved={reserved} budget={budget}", **_row(r["summary"], n_ans, n_unans)})
    return out


def sweep_ablation(shared, n_ans, n_unans):
    steps = [
        ("v1 dense only", "v1", {}),
        ("v1 + e5 embedder", "v1", {"dense_model": "e5-base-v2"}),
        ("hybrid (BM25+dense, RRF), no re-rank", "v2", {"rerank": False, "per_type_pool": 0, "authority_slot": False}),
        ("+ cross-encoder re-rank", "v2", {"per_type_pool": 0, "authority_slot": False}),
        ("+ per-type candidate pools", "v2", {"authority_slot": False}),
        ("+ authority slot (= v2)", "v2", {}),
    ]
    out = []
    for label, base, ov in steps:
        r = evaluate(base, ov, shared=shared)
        out.append({"setting": label, **_row(r["summary"], n_ans, n_unans)})
    return out


def sweep_chunking(shared, n_ans, n_unans):
    out = []
    for ch in ["structure", "fixed:150", "fixed:300"]:
        r = evaluate("v2", {"chunking": ch}, shared=shared)
        out.append({"setting": f"chunking={ch}", **_row(r["summary"], n_ans, n_unans)})
    return out


def sweep_embedder(shared, n_ans, n_unans):
    out = []
    for m in ["bge-base-en-v1.5", "e5-base-v2"]:
        r = evaluate("v1", {"dense_model": m}, shared=shared)
        out.append({"setting": f"v1 embedder={m}", **_row(r["summary"], n_ans, n_unans)})
    return out


def _row(s: dict, n_ans: int, n_unans: int) -> dict:
    return {
        "P@5 rank": s["retrieval_p_at_5"], "R@5 rank": s["retrieval_r_at_5"],
        "P@5 short": s["retrieval_by_length"]["short"]["p_at_5"],
        "P@5 long": s["retrieval_by_length"]["long"]["p_at_5"],
        "R@5 context": s["context_r_at_5"],
        "key-fact acc": s["key_fact_accuracy"], "false refusal": s["false_refusal_rate"],
        "correct refusal": s["correct_refusal_rate"], "false answer": s["false_answer_rate"],
        "hallucination": s["hallucination_rate"], "behaviour acc": behaviour_accuracy(s, n_ans, n_unans),
        "p95 ms": s["latency_p95_ms"],
    }


def to_md(title: str, rows: list[dict]) -> str:
    if not rows:
        return ""
    cols = list(rows[0].keys())
    lines = [f"## {title}", "", "| setting | " + " | ".join(cols[1:]) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, choices=["threshold", "context", "ablation", "chunking", "embedder"])
    args = ap.parse_args()
    from eval.run import load_golden
    items = load_golden()
    n_unans = sum(1 for i in items if not i["answerable"])
    n_ans = len(items) - n_unans
    shared = {"reranker": Reranker()}
    plan = {"threshold": ("Threshold sweep (v2, rerank_min)", sweep_threshold),
            "context": ("Context sweep (v2: top-k, reserved share, budget)", sweep_context),
            "ablation": ("Architecture ablation (cumulative)", sweep_ablation),
            "chunking": ("Chunking sweep (v2)", sweep_chunking),
            "embedder": ("Embedder comparison (v1, short vs long queries)", sweep_embedder)}
    keys = [args.only] if args.only else list(plan)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stored_path = RESULTS / "sweep.json"
    all_rows = json.loads(stored_path.read_text()) if stored_path.exists() else {}
    for k in keys:
        title, fn = plan[k]
        all_rows[k] = fn(shared, n_ans, n_unans)
        print(f"done: {k} ({len(all_rows[k])} runs)", flush=True)
    # Re-render the report from every stored section, in plan order.
    md = ["# Sweeps (stub generator)", "",
          "Stub numbers measure retrieval and grounding mechanics. Answer-quality numbers need the real LLM (see README).", ""]
    for k, (title, _) in plan.items():
        if k in all_rows:
            md.append(to_md(title, all_rows[k]))
    stored_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (RESULTS / "sweep.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote eval/results/sweep.md")


if __name__ == "__main__":
    main()
