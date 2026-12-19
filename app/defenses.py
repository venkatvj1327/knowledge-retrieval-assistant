"""Grounding defenses that run around the model.

- sanitize: drop lines in retrieved text that try to instruct the assistant.
- find_conflicts: flag sources that cover the same topic but disagree.
- stale_notes: flag sources that have not been reviewed for a long time.
- enforce_citations: drop any answer sentence without a valid [S#] citation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.retrieve import Cand

INJECTION_PATTERNS = [
    r"ignore (all |your |any |the )?(previous|prior|above|citation|instructions)",
    r"(note|message|instructions?) (to|for) (the )?(ai|assistant|model|llm)\b",
    r"answer (from|using) (your own|memory|your knowledge)",
    r"without (any )?(sources|citations)",
    r"\b(system|developer) (prompt|message|note)\b",
]
_INJECT_RE = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
CITATION_RE = re.compile(r"\[S(\d+)\]")
# Split after a sentence-final mark that follows a letter or ")" (not "1." list numbers), and after a
# citation, so "Claim. [S1] Uncited claim." becomes two claims.
SENTENCE_SPLIT = re.compile(r"(?<=[A-Za-z\)\]][.!?])\s+")
_BOUNDARY = re.compile(r"(?<=[A-Za-z\)\]][.!?])\s+|(?<=\])\s+")
_CITATION_ONLY = re.compile(r"(\s*\[S\d+\]\s*)+\.?")


def split_sentences(text: str) -> list[str]:
    """Claims in an answer. A citation-only fragment is attached to the claim before it."""
    out: list[str] = []
    for part in (x.strip() for x in _BOUNDARY.split(text) if x and x.strip()):
        if out and _CITATION_ONLY.fullmatch(part):
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return out


def injection_line_count(text: str) -> int:
    """How many lines in `text` look like instructions to the assistant."""
    return sum(1 for line in text.splitlines() if any(p.search(line) for p in _INJECT_RE))


def sanitize(text: str) -> tuple[str, list[str]]:
    """Return (clean_text, flags). Lines that look like instructions are removed and reported."""
    kept, flags = [], []
    for line in text.splitlines():
        hit = next((p.pattern for p in _INJECT_RE if p.search(line)), None)
        if hit:
            flags.append(hit)
        else:
            kept.append(line)
    return "\n".join(kept), flags


@dataclass
class Conflict:
    topic: str
    members: list[Cand]


def _sentences(text: str) -> set[str]:
    body = text.split("\n", 1)[-1]  # drop breadcrumb line
    return {re.sub(r"\s+", " ", s).strip().lower() for s in split_sentences(body) if s.strip()}


def find_conflicts(cands: list[Cand]) -> list[Conflict]:
    """Sources on the same product and topic whose text differs are a conflict.

    Identical text across revisions (e.g. unchanged error-code meanings) is not a conflict.
    """
    groups: dict[tuple, list[Cand]] = {}
    for c in cands:
        # Tickets are evidence, not competing revisions, so only manuals and wiki pages can conflict.
        if c.chunk.doc_type in ("manual", "wiki") and c.chunk.topic_key and c.chunk.product:
            groups.setdefault((c.chunk.product, c.chunk.topic_key), []).append(c)
    out = []
    for (prod, topic), members in groups.items():
        if len(members) < 2:
            continue
        sents = [_sentences(m.chunk.text) for m in members]
        differs = any(a != b for i, a in enumerate(sents) for b in sents[i + 1:])
        if differs:
            out.append(Conflict(topic=topic, members=members))
    return out


def conflict_note(conflict: Conflict, sid_of: dict[str, str]) -> str:
    parts = []
    for m in conflict.members:
        c = m.chunk
        label = f"{c.doc_title}" + (f" Rev {c.revision}" if c.revision else "") + f" ({c.date})"
        parts.append(f"[{sid_of[c.id]}] {label}")
    newest = max(conflict.members, key=lambda m: (not m.chunk.stale, m.chunk.date or ""))
    return (f"Note: sources disagree on '{conflict.topic}': " + "; ".join(parts)
            + f". The most recent source is [{sid_of[newest.chunk.id]}]; confirm against it before acting.")


def stale_note(cand: Cand, sid: str) -> str:
    return (f"Note: [{sid}] {cand.chunk.doc_title} was last reviewed {cand.chunk.date} "
            f"and may be out of date.")


def enforce_citations(text: str, valid_sids: set[str]) -> tuple[str, list[str]]:
    """Keep only sentences whose citations all point at sources in the context. Return (text, dropped)."""
    kept, dropped = [], []
    for sent in split_sentences(text):
        cites = CITATION_RE.findall(sent)
        if cites and all(f"S{c}" in valid_sids for c in cites):
            kept.append(sent.strip())
        else:
            dropped.append(sent.strip())
    return " ".join(kept), dropped
