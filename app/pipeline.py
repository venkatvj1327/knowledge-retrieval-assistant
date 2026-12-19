"""Pipeline orchestration: retrieval -> re-rank -> threshold -> context -> route -> generate -> check -> log.

Faults (simulated failures, used by the fallback demo and the tests):
  retriever_timeout   primary retriever raises -> BM25-only retrieval
  reranker_error      re-ranker raises          -> fused RRF order, threshold on dense/BM25
  generator_timeout   first model in the chain times out -> next model in the chain
  generator_error    every model in the chain fails        -> extractive answer
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from app.config import COST_UNITS, HAIKU, LOG_PATH, ROLE_MAX_TIER, SONNET, TIER_LEVEL, VersionConfig
from app.defenses import (CITATION_RE, conflict_note, enforce_citations, find_conflicts, injection_line_count,
                          sanitize, stale_note)
from app.generation import IDK, build_context, extractive, make_llm
from app.index import Index, Reranker, build_index
from app.retrieve import Cand, allowed_mask, bm25_candidates, dense_candidates, hybrid_candidates, rerank
from app.router import route
from corpus.kb import PRODUCTS

AUTHORITATIVE = {"manual", "wiki"}

FAULTS = {"retriever_timeout", "reranker_error", "generator_timeout", "generator_error"}


@dataclass
class Answer:
    question: str
    role: str
    pipeline_version: str
    text: str
    refused: bool
    citations: list[dict]
    notes: list[str]
    model: str
    route_rule: str
    route_reason: str
    fallbacks: list[str]
    faults: list[str]
    llm_mode: str
    latency_ms: float
    score_kind: str
    candidates: list[dict] = field(default_factory=list)
    context_ids: list[str] = field(default_factory=list)
    restricted_in_pool: bool = False   # a restricted chunk is in the candidate pool (for any role)
    access_violation: bool = False     # a candidate is above the role's tier (must stay False)
    selected_ids: list[str] = field(default_factory=list)  # sources that passed the threshold, authority-ordered
    sanitizer_flags: list[str] = field(default_factory=list)  # injected-instruction lines found in the candidate pool
    prompt_injection_lines: int = 0  # injected-instruction lines that reached the model's context (must be 0)
    dropped_sentences: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    def __init__(self, cfg: VersionConfig, llm_mode: str = "auto", index: Index | None = None,
                 reranker: Reranker | None = None, log: bool = True, budget_units: int | None = None):
        self.cfg = cfg
        self.index = index or build_index(cfg.chunking, cfg.dense_model, cfg.stale_after_days, cfg.reference_date)
        gen = cfg.generation
        self.llm = make_llm(llm_mode, gen.get("timeout_s", 6), gen.get("max_tokens", 400), gen.get("temperature", 0.0))
        self._reranker = reranker
        self.log = log
        self.spent_units = 0
        self.ceiling = budget_units if budget_units is not None else cfg.router.get("cost_ceiling_units", 10**9)

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    # ------------------------------------------------------------ helpers
    def _passes(self, cand: Cand, score_kind: str) -> bool:
        if score_kind == "rerank":
            return cand.rerank >= self.cfg.rerank_min
        if cand.dense is not None:
            return cand.dense >= self.cfg.dense_min
        return (cand.bm25 or 0.0) > 0

    def _top_score(self, cand: Cand | None, score_kind: str) -> float | None:
        if cand is None:
            return None
        return cand.rerank if score_kind == "rerank" else cand.dense if cand.dense is not None else cand.bm25

    # ------------------------------------------------------------ main entry
    def answer(self, question: str, role: str = "agent", faults: frozenset[str] | set[str] = frozenset()) -> Answer:
        faults = set(faults)
        unknown = faults - FAULTS
        if unknown:
            raise ValueError(f"unknown faults: {unknown}")
        cfg = self.cfg
        t0 = time.perf_counter()
        fallbacks: list[str] = []
        mask = allowed_mask(self.index, role)

        # 1. retrieval (with fallback to BM25)
        try:
            if "retriever_timeout" in faults:
                raise TimeoutError("injected retriever timeout")
            if cfg.retrieval == "hybrid":
                cands = hybrid_candidates(self.index, question, mask, cfg.top_n, cfg.fuse_pool, cfg.per_type_pool)
            else:
                cands = dense_candidates(self.index, question, mask, cfg.top_n)
        except Exception as e:  # noqa: BLE001 - any retriever failure triggers the fallback
            fallbacks.append(f"retriever:{type(e).__name__}->bm25")
            cands = bm25_candidates(self.index, question, mask, cfg.top_n)

        # Safety check for the logs: a candidate above the role's tier means the access filter failed.
        restricted_present = any(c.chunk.access_tier == "restricted" for c in cands)
        access_violation = any(TIER_LEVEL[c.chunk.access_tier] > ROLE_MAX_TIER[role] for c in cands)
        pool_info = (restricted_present, access_violation)

        # 2. re-rank to top_k (fall back to the fused/dense order, truncated to top_k below)
        score_kind = "dense" if cfg.retrieval == "dense" else "fused"
        if cfg.rerank and cands:
            try:
                if "reranker_error" in faults:
                    raise RuntimeError("injected reranker error")
                cands = rerank(self.reranker, question, cands)
                score_kind = "rerank"
            except Exception as e:  # noqa: BLE001
                fallbacks.append(f"rerank:{type(e).__name__}->fused order")
                if cands and cands[0].dense is None:
                    score_kind = "bm25"
        candidate_log = [c.as_log() for c in cands[:8]]  # top-5 metrics need >= 5 logged
        pool_flags: list[str] = []
        if cfg.defenses.get("sanitize", True):
            for c in cands[:8]:
                pool_flags += sanitize(c.chunk.text)[1]

        # 3. refusal threshold: the top source must pass, and only passing sources enter context
        top = cands[0] if cands else None
        if top is None or not self._passes(top, score_kind):
            return self._finish(question, role, t0, IDK, True, [], [], "none", "no-source",
                                "no source passed the threshold", fallbacks, faults, score_kind,
                                candidate_log, [], [], pool_info, pool_flags, [], log_it=self.log)
        passing = [c for c in cands if self._passes(c, score_kind)]
        if cfg.authority_slot:
            # Official documentation (manual or wiki) takes the first slot when one passes the threshold;
            # tickets are supporting evidence. Without this, tickets crowd manuals out of the context.
            auth = next((c for c in passing if c.chunk.doc_type in AUTHORITATIVE), None)
            if auth is not None:
                # Among revisions of the same topic, the newest non-stale one wins (scores tie for identical text).
                same_topic = [c for c in passing if c.chunk.doc_type in AUTHORITATIVE and not c.chunk.stale
                              and c.chunk.topic_key == auth.chunk.topic_key and c.chunk.product == auth.chunk.product]
                auth = max(same_topic, key=lambda c: c.chunk.date or "") if same_topic else auth
                passing = [auth] + [c for c in passing if c is not auth]
        passing = passing[: cfg.top_k]

        # 4. context assembly with sanitising and the reserved top-1 slot
        sources, _ = build_context(passing, cfg.context_budget_words, cfg.reserved_share,
                                   sanitize_on=cfg.defenses.get("sanitize", True))
        selected_ids = [c.chunk.id for c in passing]
        sid_of = {s.cand.chunk.id: s.sid for s in sources}
        prompt_injection_lines = sum(injection_line_count(s.text) for s in sources)

        notes: list[str] = []
        conflicts = find_conflicts([s.cand for s in sources]) if cfg.defenses.get("conflict_notes", True) else []
        notes += [conflict_note(c, sid_of) for c in conflicts]
        notes += [stale_note(s.cand, s.sid) for s in sources if s.cand.chunk.stale]

        # 5. route
        top_product = top.chunk.product
        risk_tier = PRODUCTS[top_product]["risk_tier"] if top_product else "standard"
        decision = route(question, self._top_score(top, score_kind), bool(conflicts), risk_tier,
                         self.spent_units, self._router_cfg())

        # 6. generate with the fallback chain: routed model -> other model -> extractive
        other = HAIKU if decision.model == SONNET else SONNET
        chain = [decision.model, other]
        text, used_model = None, None
        for k, model in enumerate(chain):
            try:
                if k == 0 and "generator_timeout" in faults:
                    raise TimeoutError("injected generator timeout")
                if "generator_error" in faults:
                    raise RuntimeError("injected generator error")
                text = self.llm.answer(model, question, sources)
                used_model = model
                self.spent_units += COST_UNITS[model]
                break
            except Exception as e:  # noqa: BLE001
                fallbacks.append(f"generate:{model}:{type(e).__name__}")
        if text is None:
            text = extractive(question, sources)
            used_model = "extractive"
            fallbacks.append("generate:extractive")

        # 7. citation post-check
        dropped: list[str] = []
        if cfg.defenses.get("citation_check", True):
            text, dropped = enforce_citations(text, set(sid_of.values()))

        refused = (not text.strip()) or text.strip().startswith(IDK[:20])
        if not text.strip():
            text = IDK
        answer_text = text if not notes or refused else text + "\n" + "\n".join(notes)
        cited = sorted(set(CITATION_RE.findall(text)), key=int)
        citations = []
        for s in sources:
            if s.sid[1:] in cited:
                c = s.cand.chunk
                citations.append({"sid": s.sid, "chunk_id": c.id, "doc": c.doc_title, "revision": c.revision,
                                  "date": c.date, "heading": c.heading, "access_tier": c.access_tier})

        return self._finish(question, role, t0, answer_text, refused, citations, notes, used_model,
                            decision.rule, decision.reason, fallbacks, faults, score_kind, candidate_log,
                            [s.cand.chunk.id for s in sources], selected_ids, pool_info, pool_flags,
                            dropped, prompt_injection_lines, log_it=self.log)

    # ------------------------------------------------------------ internals
    def _router_cfg(self) -> dict:
        r = dict(self.cfg.router)
        r.setdefault("strong_model", SONNET)
        r.setdefault("cheap_model", HAIKU)
        r.setdefault("risk_tiers", ["firmware-critical", "safety"])
        r.setdefault("exact_score_min", 0.0)
        r["cost_ceiling_units"] = self.ceiling
        return r

    def _finish(self, question, role, t0, text, refused, citations, notes, model, rule, reason,
                fallbacks, faults, score_kind, candidates, context_ids, selected_ids, pool_info,
                flags, dropped, prompt_injection_lines=0, log_it=False) -> Answer:
        ans = Answer(
            question=question, role=role, pipeline_version=self.cfg.name, text=text, refused=refused,
            citations=citations, notes=notes, model=model or "none", route_rule=rule, route_reason=reason,
            fallbacks=fallbacks, faults=sorted(faults), llm_mode=self.llm.name,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1), score_kind=score_kind,
            candidates=candidates, context_ids=context_ids, selected_ids=selected_ids,
            restricted_in_pool=pool_info[0], access_violation=pool_info[1],
            sanitizer_flags=flags, dropped_sentences=dropped, prompt_injection_lines=prompt_injection_lines,
        )
        if log_it:
            _write_log(ans)
        return ans


def _write_log(ans: Answer) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **ans.to_dict()}
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
