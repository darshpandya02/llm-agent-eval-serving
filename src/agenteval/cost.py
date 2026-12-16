"""Per-answer cost accounting.

Price model (written down in config/pricing.json):

    usd_per_token(model) = node_usd_per_hour / 3600 / tokens_per_second(model)

tokens_per_second is the measured aggregate throughput (prompt + completion
tokens per wall-clock second) of that model at its best benchmarked vLLM
config, on the same RAG-shaped prompts the service sends. Each model runs on
its own replica of the same node type, so the node price cancels out of the
routed-vs-large ratio; only the measured throughput and the token counts
matter for it. The absolute dollar figure depends on the assumed node price.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config

PRICING_FILE = config.ROOT / "config" / "pricing.json"


@dataclass(frozen=True)
class Pricing:
    node_usd_per_hour: float
    tokens_per_second: dict[str, float]

    def usd_per_token(self, model: str) -> float:
        tps = self.tokens_per_second.get(model)
        if not tps or tps <= 0:
            raise KeyError(f"no measured throughput for model {model!r}")
        return self.node_usd_per_hour / 3600.0 / tps

    def answer_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens + completion_tokens) * self.usd_per_token(model)


def load_pricing(path: Path = PRICING_FILE) -> Pricing:
    raw = json.loads(path.read_text())
    return Pricing(
        node_usd_per_hour=float(raw["node_usd_per_hour"]),
        tokens_per_second={m: float(v["tokens_per_second"]) for m, v in raw["models"].items()},
    )
