"""Retrieval and agreement metrics, kept dependency-free so they are easy to test."""

from __future__ import annotations

from typing import Sequence


def recall_at_k(ranked: Sequence[Sequence[int]], gold: Sequence[set[int]], k: int) -> float:
    """Share of queries with at least one gold id in the top k."""
    if not ranked:
        return 0.0
    return sum(bool(set(r[:k]) & g) for r, g in zip(ranked, gold)) / len(ranked)


def mrr(ranked: Sequence[Sequence[int]], gold: Sequence[set[int]], cutoff: int = 10) -> float:
    """Mean reciprocal rank of the first gold id within the cutoff (0 if absent)."""
    if not ranked:
        return 0.0
    total = 0.0
    for r, g in zip(ranked, gold):
        for i, d in enumerate(r[:cutoff], start=1):
            if d in g:
                total += 1.0 / i
                break
    return total / len(ranked)


def confusion(truth: Sequence[bool], pred: Sequence[bool]) -> dict[str, int]:
    """2x2 confusion matrix with 'correct' as the positive class."""
    out = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for t, p in zip(truth, pred, strict=True):
        key = ("t" if t == p else "f") + ("p" if p else "n")
        out[key] += 1
    return out


def accuracy(truth: Sequence[bool], pred: Sequence[bool]) -> float:
    if not truth:
        return 0.0
    return sum(t == p for t, p in zip(truth, pred, strict=True)) / len(truth)


def cohen_kappa(truth: Sequence[bool], pred: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters. Returns 0.0 when chance agreement is 1."""
    n = len(truth)
    if n == 0:
        return 0.0
    po = accuracy(truth, pred)
    pt = sum(truth) / n
    pp = sum(pred) / n
    pe = pt * pp + (1 - pt) * (1 - pp)
    if pe >= 1.0:
        return 0.0
    return (po - pe) / (1 - pe)
