"""Cost per answer and judged quality: routed vs always-large.

    uv run python scripts/measure_routing.py

Uses the answers from scripts/generate_answers.py (every question answered by
both models, plus the router's decision), the judge verdicts of the
configured judge (config/judge.json) and the prices in config/pricing.json.
Writes results/routing.json.
"""

from __future__ import annotations

import json
import sys

from agenteval import config
from agenteval.answers import load_answers
from agenteval.cost import load_pricing
from agenteval.golden import read_jsonl


def main() -> int:
    pricing = load_pricing()
    judge_cfg = json.loads((config.ROOT / "config" / "judge.json").read_text())
    verdicts = {(r["version"], r["id"], r["answer_sha"]): r["verdict"]
                for r in read_jsonl(config.RESULTS / f"judge_verdicts_{judge_cfg['tag']}.jsonl")}
    large, small = load_answers("large"), load_answers("small")
    ids = sorted(set(large) & set(small))

    def cost(a):
        return pricing.answer_cost(a["model"], a["prompt_tokens"], a["completion_tokens"])

    def ok(a):
        return verdicts.get((judge_cfg["version"], a["id"], a["answer_sha"])) is True

    always_large = [large[i] for i in ids]
    routed = [small[i] if large[i]["router_tier"] == "small" else large[i] for i in ids]
    n = len(ids)
    c_large = sum(cost(a) for a in always_large) / n
    c_routed = sum(cost(a) for a in routed) / n
    to_small = [i for i in ids if large[i]["router_tier"] == "small"]
    report = {
        "questions": n,
        "routed_to_small": len(to_small),
        "routed_to_small_ids": to_small,
        "prices_usd_per_token": {m: pricing.usd_per_token(m) for m in pricing.tokens_per_second},
        "node_usd_per_hour_assumed": pricing.node_usd_per_hour,
        "always_large": {"cost_per_answer_usd": c_large,
                         "judge_pass_rate": round(sum(ok(a) for a in always_large) / n, 3),
                         "mean_tokens": round(sum(a["prompt_tokens"] + a["completion_tokens"] for a in always_large) / n, 1)},
        "routed": {"cost_per_answer_usd": c_routed,
                   "judge_pass_rate": round(sum(ok(a) for a in routed) / n, 3),
                   "mean_tokens": round(sum(a["prompt_tokens"] + a["completion_tokens"] for a in routed) / n, 1)},
        "cost_reduction": round(1 - c_routed / c_large, 3),
        "on_routed_questions_only": {
            "large_pass": sum(ok(large[i]) for i in to_small),
            "small_pass": sum(ok(small[i]) for i in to_small),
        },
        "judge": judge_cfg,
    }
    (config.RESULTS / "routing.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("questions", "routed_to_small", "always_large", "routed",
                                             "cost_reduction")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
