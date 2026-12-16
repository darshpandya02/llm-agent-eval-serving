"""Answer every golden question with both models, through the real chain.

    LARGE_BASE_URL=http://localhost:8001/v1 SMALL_BASE_URL=http://localhost:8002/v1 \
        uv run python scripts/generate_answers.py [--tiers large small] [--concurrency 16]

Every question is answered by both tiers (forced), and the router's decision
is recorded next to it. That way always-large and routed can be compared on
the same answers without calling the models twice. Writes
results/answers_large.jsonl and results/answers_small.jsonl.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from agenteval.answers import ANSWERS, answer_sha
from agenteval.golden import load_golden, write_jsonl
from agenteval.serving import default_agent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="+", default=["large", "small"])
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke runs)")
    args = ap.parse_args()
    agent = default_agent()
    golden = load_golden()[: args.limit]
    for tier in args.tiers:
        t0 = time.perf_counter()

        def run(q):
            a = agent.answer(q["question"], force_tier=tier)
            return {
                "id": q["id"], "tier": tier, "model": a.model, "question": q["question"],
                "answer": a.text, "answer_sha": answer_sha(a.text),
                "router_tier": a.route.tier, "router_reasons": a.route.reasons,
                "sources": [s["section"] for s in a.sources],
                "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens,
                "generation_ms": a.timings_ms["generation_ms"],
            }

        with ThreadPoolExecutor(args.concurrency) as ex:
            rows = list(ex.map(run, golden))
        write_jsonl(ANSWERS[tier], rows)
        print(f"{tier}: {len(rows)} answers in {time.perf_counter() - t0:.0f}s -> {ANSWERS[tier]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
