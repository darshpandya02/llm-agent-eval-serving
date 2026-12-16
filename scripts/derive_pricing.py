"""Write config/pricing.json from the measured serving benchmark.

    uv run python scripts/derive_pricing.py --node-usd-per-hour 0.58

For each model, takes the benchmark run with the highest total (prompt +
completion) tokens/s and turns it into a price per token on an assumed node
price. See agenteval/cost.py for the formula. The node price is an
assumption; the routed-vs-large cost ratio does not depend on it.
"""

from __future__ import annotations

import argparse
import json
import sys

from agenteval import config
from agenteval.cost import PRICING_FILE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-usd-per-hour", type=float, default=0.58)
    args = ap.parse_args()
    runs = json.loads((config.RESULTS / "serving_benchmark.json").read_text())["runs"]
    best: dict[str, tuple[str, dict]] = {}
    for key, r in runs.items():
        m = r["model"]
        if m not in best or r["total_tokens_per_s"] > best[m][1]["total_tokens_per_s"]:
            best[m] = (key, r)
    out = {
        "node_usd_per_hour": args.node_usd_per_hour,
        "node_price_note": ("Assumed on-demand price of one 16 vCPU Arm node (Graviton c7g.4xlarge class). "
                            "Only the absolute dollar figures depend on it."),
        "formula": "usd_per_token = node_usd_per_hour / 3600 / tokens_per_second",
        "models": {m: {"tokens_per_second": r["total_tokens_per_s"], "from_benchmark_run": key}
                   for m, (key, r) in best.items()},
    }
    PRICING_FILE.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
