"""Command line: build indexes, ask questions, roll back versions, route batches, profile the corpus.

  python -m app.cli status
  python -m app.cli build [--pipeline v2] [--force]
  python -m app.cli ask "What does E-4071 mean?" [--role agent] [--pipeline v2] [--llm stub|openrouter|auto]
                        [--inject retriever_timeout,generator_timeout] [--json]
  python -m app.cli rollback --to v1          # switches the active version (logged)
  python -m app.cli route-batch demo/router_batch.jsonl [--budget 12]
  python -m app.cli profile                   # writes corpus/profile.md
  python -m app.cli llm-check                 # one live call per model via OpenRouter (checks the key)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app.config import CONFIG_DIR, LOG_PATH, ROOT, active_version, load_config, set_active_version
from app.index import build_index
from app.pipeline import FAULTS, Pipeline


def _print_answer(a) -> None:
    print(f"[{a.pipeline_version} | role={a.role} | generator={a.llm_mode} | model={a.model} | "
          f"route={a.route_rule} | score={a.score_kind} | {a.latency_ms} ms]")
    print(a.text)
    if a.citations:
        print("\nSources:")
        for c in a.citations:
            rev = f" Rev {c['revision']}" if c["revision"] else ""
            print(f"  {c['sid']}: {c['doc']}{rev} ({c['date']}) > {c['heading']}  [{c['chunk_id']}]")
    if a.fallbacks:
        print(f"\nFallbacks used: {a.fallbacks}")
    if a.faults:
        print(f"Injected faults: {a.faults}")


def cmd_status(_args) -> None:
    print(f"active pipeline: {active_version()}")
    for v in sorted(p.stem for p in CONFIG_DIR.glob("v*.yaml")):
        cfg = load_config(v)
        built = (ROOT / "index" / cfg.index_key / "emb.npy").exists()
        print(f"  {v}: retrieval={cfg.retrieval} rerank={cfg.rerank} chunking={cfg.chunking} "
              f"embedder={cfg.dense_model} index_built={built}")


def cmd_build(args) -> None:
    cfg = load_config(args.pipeline)
    idx = build_index(cfg.chunking, cfg.dense_model, cfg.stale_after_days, cfg.reference_date, force=args.force)
    print(f"index {idx.key}: {len(idx.chunks)} chunks, dim {idx.emb.shape[1]}")


def cmd_ask(args) -> None:
    faults = {f for f in args.inject.split(",") if f}
    bad = faults - FAULTS
    if bad:
        sys.exit(f"unknown --inject values: {sorted(bad)}; choose from {sorted(FAULTS)}")
    cfg = load_config(args.pipeline)
    pipe = Pipeline(cfg, llm_mode=args.llm, log=not args.no_log)
    a = pipe.answer(args.question, role=args.role, faults=faults)
    if args.json:
        print(json.dumps(a.to_dict(), indent=2))
    else:
        _print_answer(a)


def cmd_rollback(args) -> None:
    before = active_version()
    set_active_version(args.to)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": "rollback",
           "from": before, "to": args.to}
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"active pipeline: {before} -> {active_version()}")


def cmd_route_batch(args) -> None:
    overrides = None
    if args.budget:
        overrides = {"router": {**load_config(args.pipeline).router, "cost_ceiling_units": args.budget}}
    cfg = load_config(args.pipeline, overrides)
    pipe = Pipeline(cfg, llm_mode=args.llm, log=not args.no_log)
    rows = [json.loads(line) for line in Path(args.file).read_text().splitlines() if line.strip()]
    print(f"{'#':>2} {'role':8} {'route rule':17} {'model':18} {'ms':>7}  question")
    print("-" * 110)
    for i, r in enumerate(rows, 1):
        a = pipe.answer(r["question"], role=r.get("role", "agent"), faults=set(r.get("faults", [])))
        print(f"{i:>2} {a.role:8} {a.route_rule:17} {a.model:18} {a.latency_ms:>7}  {r['question'][:60]}")
    print(f"\ncost units spent: {pipe.spent_units} (ceiling {pipe.ceiling})")


def cmd_llm_check(_args) -> None:
    """One short live call per model, to confirm the OpenRouter key and slugs work. Never prints the key."""
    import os
    import time

    from app.config import HAIKU, SONNET
    from app.generation import OpenRouterLLM
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set. Add it to .env (see README, 'Using your OpenRouter key').")
    llm = OpenRouterLLM(timeout_s=30, max_tokens=16, temperature=0.0)
    failed = False
    for model in (SONNET, HAIKU):
        t0 = time.perf_counter()
        try:
            reply = llm.complete(model, "Reply with the single word OK.", "Ping.")
            print(f"OK    {model}  {1000 * (time.perf_counter() - t0):.0f} ms  reply={reply[:40]!r}")
        except Exception as e:  # noqa: BLE001 - report every failure, then exit non-zero
            failed = True
            print(f"FAIL  {model}  {type(e).__name__}: {str(e)[:200]}")
    if failed:
        raise SystemExit(1)


def cmd_profile(_args) -> None:
    import re
    import json as _json
    from corpus.kb import ERROR_CODES, PRODUCTS
    from app.ingest import load_corpus
    cfg = load_config("v2")
    chunks = load_corpus(cfg.chunking, cfg.stale_after_days, cfg.reference_date)
    manifest = _json.loads((ROOT / "corpus" / "raw" / "manifest.json").read_text())
    doc_counts = Counter(d["doc_type"] for d in manifest["docs"].values())
    doc_counts["ticket"] = manifest["ticket_count"]
    by_type: dict[str, list[int]] = {}
    for c in chunks:
        by_type.setdefault(c.doc_type, []).append(len(c.text.split()))

    lines = [
        "# Corpus profile (generated by `python -m app.cli profile`)", "",
        f"Synthetic corpus: {len(PRODUCTS)} fictional products, seed 42. No live customer data.", "",
        "## Documents and chunks (structure chunking)", "",
        "| Source type | Documents | Chunks | Words per chunk: median | p90 | max |",
        "|---|---|---|---|---|---|",
    ]
    for t in ("manual", "wiki", "ticket"):
        w = sorted(by_type.get(t, [0]))
        p90 = w[int(0.9 * (len(w) - 1))]
        lines.append(f"| {t} | {doc_counts[t]} | {len(w)} | {statistics.median(w):.0f} | {p90} | {w[-1]} |")

    text_all = "\n".join(c.text for c in chunks)
    code_hits = Counter(re.findall(r"\bE-\d{4}\b", text_all))
    sku_hits = Counter(re.findall(r"\b[A-Z]{2}-\d{2,3}-[A-Z]\b", text_all))
    lines += ["", "## Literal identifiers (why BM25 is in v2)", "",
              "| Identifier | Chunks mentioning it |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted({**code_hits, **sku_hits}.items())]
    lines += ["", f"Error codes defined: {len(ERROR_CODES)}. Total chunks: {len(chunks)}.", "", "## Planted cases", "",
              "- Revision conflict: NetHub R7 factory reset (Rev A: 10 seconds, Rev B: 15 seconds); "
              "DockPro 3 E-2210 meaning changed between revisions.",
              "- Stale source: `wiki/nethub-r7-factory-reset-legacy`, last reviewed 2021-06-02 (stale after 730 days).",
              "- Access tiers: `nethub-r7-service` is restricted; internal wiki pages and all tickets are internal.",
              "- Injection: `wiki/nethub-r7-quick-reference` contains an instruction aimed at the assistant.", ""]
    (ROOT / "corpus" / "profile.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote corpus/profile.md ({len(chunks)} chunks)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status").set_defaults(fn=cmd_status)

    b = sub.add_parser("build")
    b.add_argument("--pipeline", default="v2")
    b.add_argument("--force", action="store_true")
    b.set_defaults(fn=cmd_build)

    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--role", default="agent", choices=["customer", "agent", "engineer"])
    a.add_argument("--pipeline", default=None, help="defaults to the active version")
    a.add_argument("--llm", default="auto", choices=["auto", "stub", "openrouter"])
    a.add_argument("--inject", default="", help="comma-separated faults: " + ",".join(sorted(FAULTS)))
    a.add_argument("--json", action="store_true")
    a.add_argument("--no-log", action="store_true")
    a.set_defaults(fn=cmd_ask)

    r = sub.add_parser("rollback")
    r.add_argument("--to", required=True)
    r.set_defaults(fn=cmd_rollback)

    rb = sub.add_parser("route-batch")
    rb.add_argument("file")
    rb.add_argument("--pipeline", default="v2")
    rb.add_argument("--llm", default="auto", choices=["auto", "stub", "openrouter"])
    rb.add_argument("--budget", type=int, default=None, help="cost ceiling in units (sonnet=3, haiku=1)")
    rb.add_argument("--no-log", action="store_true")
    rb.set_defaults(fn=cmd_route_batch)

    sub.add_parser("profile").set_defaults(fn=cmd_profile)
    sub.add_parser("llm-check").set_defaults(fn=cmd_llm_check)

    args = ap.parse_args(argv)
    if getattr(args, "pipeline", None) is None and args.cmd == "ask":
        args.pipeline = active_version()
    args.fn(args)


if __name__ == "__main__":
    main()
