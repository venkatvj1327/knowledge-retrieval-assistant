"""Model router: picks Sonnet or Haiku per query with a rule policy.

Rules are checked in order; the first match wins:

  1. cost-ceiling      session spend would exceed the ceiling -> cheap model
  2. risk-or-conflict  top source is a risk-tier product, or sources disagree -> strong model
  3. complex-query     multi-part question (2+ '?' or ' and ', or > 18 words) -> strong model
  4. exact-lookup      error code / SKU in the query and a confident top score -> cheap model
  5. simple-default    anything else -> cheap model
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import COST_UNITS

CODE_OR_SKU_RE = re.compile(r"\b(?:e-?\d{4}|[a-z]{2}-\d{2,3}-[a-z])\b", re.IGNORECASE)


@dataclass
class Route:
    model: str
    rule: str
    reason: str


def is_complex(query: str) -> bool:
    return query.count("?") >= 2 or bool(re.search(r"\band\b", query, re.IGNORECASE)) or len(query.split()) > 18


def route(query: str, top_score: float | None, conflict: bool, risk_tier: str, spent_units: int,
          cfg: dict) -> Route:
    strong, cheap = cfg["strong_model"], cfg["cheap_model"]

    if spent_units + COST_UNITS[strong] > cfg["cost_ceiling_units"]:
        return Route(cheap, "cost-ceiling", f"spent {spent_units} units, strong call would exceed ceiling")
    if conflict or risk_tier in cfg["risk_tiers"]:
        why = "sources conflict" if conflict else f"risk tier '{risk_tier}'"
        return Route(strong, "risk-or-conflict", why)
    if is_complex(query):
        return Route(strong, "complex-query", "multi-part or long question")
    if CODE_OR_SKU_RE.search(query) and top_score is not None and top_score >= cfg["exact_score_min"]:
        return Route(cheap, "exact-lookup", "error code or SKU with a confident match")
    return Route(cheap, "simple-default", "single simple question")
