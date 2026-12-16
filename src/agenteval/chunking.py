"""Turn the scraped Sphinx pages into section-aware chunks.

Each chunk keeps its page, section anchor and heading path, so a golden
question can point at a section and survive re-chunking. Sections over
MAX_WORDS are split with an overlap; tiny sections are merged forward.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

BASE = "https://docs.nextcloud.com/server/stable/user_manual/en/"
MAX_WORDS = 220
OVERLAP = 40
MIN_WORDS = 25


def _text_of(node: Tag) -> str:
    """Text of a section, excluding its nested sections and headings."""
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            s = str(child).strip()
            if s:
                parts.append(s)
            continue
        if not isinstance(child, Tag):
            continue
        if child.name == "section" or child.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            continue
        for a in child.select("a.headerlink"):
            a.decompose()
        if child.name == "pre" or "highlight" in " ".join(child.get("class", [])):
            parts.append(child.get_text("\n", strip=False).strip())
        else:
            parts.append(child.get_text(" ", strip=True))
    text = "\n".join(p for p in parts if p)
    return re.sub(r"[ \t]+", " ", text).strip()


def _heading(sec: Tag) -> str:
    h = sec.find(re.compile(r"^h[1-6]$"), recursive=False)
    if not h:
        return ""
    for a in h.select("a.headerlink"):
        a.decompose()
    return h.get_text(" ", strip=True)


def sections(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    out: list[dict] = []

    def walk(sec: Tag, path: list[str]) -> None:
        head = _heading(sec)
        here = path + ([head] if head else [])
        text = _text_of(sec)
        if text:
            out.append({"anchor": sec.get("id", ""), "path": here, "text": text})
        for child in sec.find_all("section", recursive=False):
            walk(child, here)

    for top in soup.find_all("section", recursive=False) or soup.select("section")[:1]:
        walk(top, [])
    return out


def split_words(text: str, max_words: int = MAX_WORDS, overlap: int = OVERLAP) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    pieces, start = [], 0
    while start < len(words):
        end = min(len(words), start + max_words)
        pieces.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return pieces


def _chunk(rel: str, title: str, s: dict, part: int, text: str) -> dict:
    return {
        "page": rel,
        "anchor": s["anchor"],
        "section": f"{rel}#{s['anchor']}" if s["anchor"] else rel,
        "url": BASE + rel + (f"#{s['anchor']}" if s["anchor"] else ""),
        "title": title,
        "path": s["path"],
        "part": part,
        "text": text,
    }


def build_chunks(pages_file: Path) -> list[dict]:
    chunks: list[dict] = []
    seen_pages: set[str] = set()
    for line in pages_file.open():
        page = json.loads(line)
        rel = page["url"][len(BASE):] or "index.html"
        rel = rel if rel.endswith(".html") else rel + "index.html"
        if rel in seen_pages:
            continue
        seen_pages.add(rel)
        pending = None
        for s in sections(page["html"]):
            if pending is not None:
                s = {**s, "text": pending["text"] + "\n" + s["text"]}
                pending = None
            if len(s["text"].split()) < MIN_WORDS:
                pending = s
                continue
            for i, piece in enumerate(split_words(s["text"])):
                chunks.append(_chunk(rel, page["title"], s, i, piece))
        if pending is not None:
            if chunks and chunks[-1]["page"] == rel:
                chunks[-1]["text"] += "\n" + pending["text"]
            elif len(pending["text"].split()) >= 8:
                chunks.append(_chunk(rel, page["title"], pending, 0, pending["text"]))
    for i, c in enumerate(chunks):
        c["id"] = i
    return chunks


def model_text(c: dict) -> str:
    """What the embedder, BM25 and the reranker see: heading path + body."""
    return " > ".join(c["path"]) + "\n" + c["text"]
