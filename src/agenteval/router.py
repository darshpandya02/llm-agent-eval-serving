"""Send simple questions to the small model and everything else to the large one.

A question counts as simple when all of these hold:

  * it is short (at most MAX_WORDS words) and asks one thing (one '?' at most,
    no "and also" style joins),
  * it has no troubleshooting or reasoning cue (why, error, not working,
    difference, compare, after ..., etc.), which usually means the answer has
    to combine several steps or explain a cause,
  * retrieval is confident: the best cross-encoder score is at least
    MIN_TOP_SCORE and beats the runner-up by MIN_MARGIN. A confident single
    passage means the answer is mostly a lookup, which a small model can copy.

The thresholds were set from reading the manual's question types, before the
routing measurement was run, and were not tuned on the golden set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_WORDS = 14
MIN_TOP_SCORE = 4.0
MIN_MARGIN = 1.0

_COMPLEX_CUES = re.compile(
    r"\b(why|error|errors|fail|fails|failed|failing|not working|doesn'?t|don'?t|can'?t|cannot|won'?t|"
    r"isn'?t|broken|wrong|problem|issue|troubleshoot|difference|differ|compare|versus|vs|instead|"
    r"after|without|both|explain|best way|should i)\b",
    re.I,
)
_JOINS = re.compile(r"\b(and also|and then|as well as)\b", re.I)


@dataclass
class RouteDecision:
    tier: str  # "small" or "large"
    reasons: list[str] = field(default_factory=list)


def route(question: str, rerank_scores: list[float] | None = None) -> RouteDecision:
    reasons: list[str] = []
    words = len(question.split())
    if words > MAX_WORDS:
        reasons.append(f"long ({words} words)")
    if question.count("?") > 1 or _JOINS.search(question):
        reasons.append("multi-part")
    cue = _COMPLEX_CUES.search(question)
    if cue:
        reasons.append(f"cue '{cue.group(0).lower()}'")
    scores = sorted(rerank_scores or [], reverse=True)
    if not scores:
        reasons.append("no retrieval scores")
    else:
        if scores[0] < MIN_TOP_SCORE:
            reasons.append(f"low retrieval confidence ({scores[0]:.2f})")
        if len(scores) > 1 and scores[0] - scores[1] < MIN_MARGIN:
            reasons.append(f"ambiguous retrieval (margin {scores[0] - scores[1]:.2f})")
    return RouteDecision("large" if reasons else "small", reasons or ["short lookup, confident retrieval"])
