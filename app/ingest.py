"""Parse the three source types into Chunks.

Two chunking strategies:
  structure  : one chunk per document section (manual headings, wiki H2/H3,
               one chunk per ticket). This is the chosen strategy.
  fixed:<N>  : N-word sliding windows with 20% overlap. Baseline only, used in
               the chunking sweep to show why structure-aware chunking matters.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import yaml
from pypdf import PdfReader

from app.config import ROOT

RAW = ROOT / "corpus" / "raw"

HEADING_RE = re.compile(r"^(\d+(?:\.\d+)?) (\S.{1,88})$")
REVISION_RE = re.compile(r"Revision:\s*(\S+)\s*\|\s*Date:\s*(\S+)\s*\|\s*Access:\s*(\S+)")
CODE_RE = re.compile(r"E-\d{4}")
TOPIC_STOP = {"nethub", "r7", "dockpro", "3", "printjet", "p40", "legacy", "the", "a", "and", "of", "on", "for", "to", "with"}


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_type: str          # manual | wiki | ticket
    doc_title: str
    heading: str
    text: str              # what gets indexed and shown as context (breadcrumb + body)
    product: str | None
    sku: str | None
    revision: str | None
    date: str | None
    access_tier: str
    stale: bool
    topic_key: str | None  # used for conflict detection between sources
    body: str              # text without the breadcrumb line

    def to_dict(self) -> dict:
        return asdict(self)


def topic_key(heading: str) -> str | None:
    """Normalise a heading into a topic so revisions of the same topic can be matched."""
    m = CODE_RE.search(heading)
    if m:
        return m.group(0)
    words = sorted({w for w in re.findall(r"[a-z]+", heading.lower()) if w not in TOPIC_STOP})
    return " ".join(words) or None


def _is_heading(line: str) -> bool:
    return bool(HEADING_RE.match(line)) and not line.endswith(".")


# ---------------------------------------------------------------- manuals
def _read_pdf_lines(path: Path) -> list[str]:
    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def parse_manual(rec: dict) -> list[Chunk]:
    lines = _read_pdf_lines(ROOT / rec["path"])
    title = lines[0]
    cover = next(ln for ln in lines if ln.startswith("Revision:"))
    rev, date_s, access = REVISION_RE.search(cover).groups()
    body_lines = lines[lines.index(cover) + 1:]

    sections: list[tuple[str, str, list[str]]] = []  # (num, heading, body)
    for ln in body_lines:
        if _is_heading(ln):
            num, heading = HEADING_RE.match(ln).groups()
            sections.append((num, heading, []))
        elif sections:
            sections[-1][2].append(ln)

    chunks, chapter = [], None
    for num, heading, body in sections:
        if "." not in num:
            chapter = f"{num} {heading}"
        body_text = " ".join(body).strip()
        if not body_text:
            continue  # chapter headings with no body of their own
        crumb = " > ".join(p for p in (title, chapter if "." in num else None, f"{num} {heading}") if p)
        chunks.append(Chunk(
            id=f"{rec['doc_id']}#{num}", doc_id=rec["doc_id"], doc_type="manual", doc_title=title,
            heading=f"{num} {heading}", text=f"{crumb}\n{body_text}", product=rec["product"],
            sku=_sku(rec["product"]), revision=rev, date=date_s, access_tier=access, stale=False,
            topic_key=topic_key(heading), body=body_text,
        ))
    return chunks


# ---------------------------------------------------------------- wiki
def parse_wiki(rec: dict, reference: date, stale_after_days: int) -> list[Chunk]:
    raw = (ROOT / rec["path"]).read_text(encoding="utf-8")
    _, fm, body = raw.split("---\n", 2)
    meta = yaml.safe_load(fm)
    last = date.fromisoformat(str(meta["last_reviewed"]))
    stale = (reference - last).days > stale_after_days
    slug = rec["doc_id"].split("/", 1)[1]

    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for ln in body.splitlines():
        if ln.startswith("## ") or ln.startswith("### "):
            sections.append((ln.lstrip("# ").strip(), []))
        elif ln.strip():
            sections[-1][1].append(ln.strip())

    chunks = []
    for i, (head, lines) in enumerate(sections):
        body_text = " ".join(lines).strip()
        if not body_text:
            continue
        crumb = f"{meta['title']} > {head}"
        chunks.append(Chunk(
            id=f"wiki/{slug}#s{i}", doc_id=rec["doc_id"], doc_type="wiki", doc_title=meta["title"],
            heading=head, text=f"{crumb}\n{body_text}", product=meta.get("product"),
            sku=_sku(meta.get("product")), revision=None, date=str(meta["last_reviewed"]),
            access_tier=meta["access_tier"], stale=stale,
            topic_key=topic_key(meta["title"]), body=body_text,
        ))
    return chunks


# ---------------------------------------------------------------- tickets
def parse_tickets(path: Path) -> list[Chunk]:
    chunks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        body = f"Symptom: {t['description']} Resolution: {t['resolution']}"
        chunks.append(Chunk(
            id=t["ticket_id"], doc_id=t["ticket_id"], doc_type="ticket", doc_title="Historical ticket",
            heading=t["title"], text=f"{t['title']}\n{body}", product=t["product"], sku=t["sku"],
            revision=None, date=t["resolved_date"], access_tier=t["access_tier"], stale=False,
            topic_key=t["error_code"], body=body,
        ))
    return chunks


# ---------------------------------------------------------------- fixed windows (baseline)
def fixed_windows(chunks_src: list[Chunk], words: int) -> list[Chunk]:
    """Re-chunk each document into N-word windows, ignoring structure (baseline)."""
    out = []
    step = max(1, int(words * 0.8))
    for doc in _group_by_doc(chunks_src):
        first = doc[0]
        # Keep headings in the text so codes in headings (e.g. "E-4071") survive re-chunking.
        all_words = " ".join(f"{c.heading}. {c.body}" for c in doc).split()
        for i, start in enumerate(range(0, max(1, len(all_words)), step)):
            piece = " ".join(all_words[start:start + words])
            out.append(Chunk(**{**asdict(first), "id": f"{first.doc_id}#w{i}", "heading": f"window {i}",
                                "text": f"{first.doc_title}\n{piece}", "body": piece,
                                "topic_key": None}))
            if start + words >= len(all_words):
                break
    return out


def _group_by_doc(chunks: list[Chunk]) -> list[list[Chunk]]:
    groups: dict[str, list[Chunk]] = {}
    for c in chunks:
        groups.setdefault(c.doc_id, []).append(c)
    return list(groups.values())


def _sku(product_id: str | None) -> str | None:
    if not product_id:
        return None
    from corpus.kb import PRODUCTS
    return PRODUCTS[product_id]["sku"]


# ---------------------------------------------------------------- entry point
def load_corpus(chunking: str, stale_after_days: int, reference_date: str) -> list[Chunk]:
    manifest = json.loads((RAW / "manifest.json").read_text())
    ref = date.fromisoformat(reference_date)
    structured: list[Chunk] = []
    for rec in manifest["docs"].values():
        if rec["doc_type"] == "manual":
            structured += parse_manual(rec)
        elif rec["doc_type"] == "wiki":
            structured += parse_wiki(rec, ref, stale_after_days)
    structured += parse_tickets(RAW / "tickets.jsonl")

    if chunking == "structure":
        return structured
    if chunking.startswith("fixed:"):
        words = int(chunking.split(":", 1)[1])
        # Fixed windows apply to prose (manuals and wiki). Tickets are short and stay whole.
        prose = [c for c in structured if c.doc_type != "ticket"]
        tickets = [c for c in structured if c.doc_type == "ticket"]
        return fixed_windows(prose, words) + tickets
    raise ValueError(f"unknown chunking {chunking}")
