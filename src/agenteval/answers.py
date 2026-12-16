"""Answer files: one JSON line per (question, tier) with a hash of the text.

Labels and judge verdicts store the hash of the answer they looked at, so a
regenerated answer never silently inherits an old label.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from . import config
from .golden import read_jsonl

ANSWERS = {"large": config.RESULTS / "answers_large.jsonl", "small": config.RESULTS / "answers_small.jsonl"}


def answer_sha(text: str) -> str:
    return hashlib.sha256(text.strip().encode()).hexdigest()[:16]


def load_answers(tier: str, path: Path | None = None) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(path or ANSWERS[tier])}
