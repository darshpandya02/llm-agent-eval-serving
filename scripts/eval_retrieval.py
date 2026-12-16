"""Retrieval quality of each configuration on the 52-question golden set.

    uv run python scripts/eval_retrieval.py

recall@k: share of questions with at least one gold chunk in the top k.
MRR: mean reciprocal rank of the first gold chunk within the top 10.
Writes results/retrieval.json.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from agenteval import config
from agenteval.golden import load_golden
from agenteval.metrics import mrr, recall_at_k
from agenteval.retrieval import MODES, Retriever


def main() -> int:
    retriever = Retriever.from_artifacts()
    golden = load_golden()
    gold = [set(q["gold_chunk_ids"]) for q in golden]
    configs = {}
    for mode in MODES:
        ranked, lat = [], []
        for q in golden:
            t = time.perf_counter()
            hits = retriever.search(q["question"], mode=mode, k=10)
            lat.append((time.perf_counter() - t) * 1000)
            ranked.append([h.chunk["id"] for h in hits])
        configs[mode] = {
            "recall@1": round(recall_at_k(ranked, gold, 1), 3),
            "recall@5": round(recall_at_k(ranked, gold, 5), 3),
            "mrr@10": round(mrr(ranked, gold, 10), 3),
            "hits_at_1": sum(bool(set(r[:1]) & g) for r, g in zip(ranked, gold)),
            "p50_ms": round(float(np.percentile(lat, 50)), 1),
            "per_question_rank": {
                q["id"]: next((i + 1 for i, c in enumerate(r) if c in g), None)
                for q, r, g in zip(golden, ranked, gold)
            },
        }
        print(f"{mode:14s} R@1={configs[mode]['recall@1']:.3f} R@5={configs[mode]['recall@5']:.3f} "
              f"MRR={configs[mode]['mrr@10']:.3f} p50={configs[mode]['p50_ms']}ms")
    report = {
        "questions": len(golden),
        "chunks": len(retriever.chunks),
        "embedding_model": config.EMBED_MODEL,
        "rerank_model": config.RERANK_MODEL,
        "settings": {"rrf_k": config.RRF_K, "first_stage_k": config.FIRST_STAGE_K,
                     "rerank_candidates": config.RERANK_CANDIDATES},
        "definition": "recall@k = share of questions with >=1 gold chunk in top k; MRR over top 10",
        "latency_note": "local CPU, warm process, per query",
        "configs": configs,
    }
    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "retrieval.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
