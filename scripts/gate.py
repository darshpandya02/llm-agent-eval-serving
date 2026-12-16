"""Fail (exit 1) if any metric is below its floor in config/thresholds.json.

    uv run python scripts/gate.py               # all checks
    uv run python scripts/gate.py --offline     # skip checks that need a live LLM (CI)
"""

from __future__ import annotations

import argparse
import json
import sys

from agenteval import config
from agenteval.gate import passed, run_checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    thresholds = json.loads((config.ROOT / "config" / "thresholds.json").read_text())
    results = run_checks(thresholds, config.RESULTS, skip_groups={"llm"} if args.offline else set())
    for r in results:
        val = "-" if r.value is None else f"{r.value:.3f}"
        print(f"{r.status.upper():5s} {r.name:40s} {val:>7s}  (min {r.minimum:.3f}) {r.detail}")
    ok = passed(results)
    print("gate:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
