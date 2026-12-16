"""Loading the golden set and the label files."""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import config


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).lower()


def resolve_gold(gold: list[dict], chunks: list[dict]) -> set[int]:
    """Chunk ids on the named page whose text contains the gold phrase."""
    return {
        c["id"]
        for g in gold
        for c in chunks
        if c["page"] == g["page"] and _norm(g["contains"]) in _norm(c["text"])
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_golden(path: Path | None = None) -> list[dict]:
    return read_jsonl(path or config.GOLDEN / "golden_set.jsonl")


# Label files, in the order the tools look for them. Darsh's own hand labels
# win; the provisional file only exists to exercise the pipeline until then.
HAND_LABELS = "labels_darsh.jsonl"
PROVISIONAL_LABELS = "labels_provisional_unreviewed.jsonl"


def pick_label_file(folder: Path | None = None) -> Path | None:
    folder = folder or config.GOLDEN
    for name in (HAND_LABELS, PROVISIONAL_LABELS):
        p = folder / name
        if p.exists() and read_jsonl(p):
            return p
    return None


def load_labels(path: Path) -> dict[str, bool]:
    """{question_id: answer_is_correct}. Later lines override earlier ones."""
    out: dict[str, bool] = {}
    for r in read_jsonl(path):
        if r.get("label") in ("correct", "incorrect"):
            out[r["id"]] = r["label"] == "correct"
    return out
