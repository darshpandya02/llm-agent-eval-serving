"""FastAPI service in front of the vLLM-served models.

    POST /ask      {"question": "...", "tier": null | "large" | "small"}
    GET  /health   liveness plus which models are configured
    GET  /metrics  Prometheus metrics (requests, latency, tokens, cost, routing)

Run locally:  uv run uvicorn agenteval.api:app --port 8080
"""

from __future__ import annotations

import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .cost import Pricing, load_pricing
from .rag import RagAgent


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    tier: str | None = Field(default=None, pattern="^(large|small)$")


class Source(BaseModel):
    section: str
    url: str
    rerank: float | None


class AskResponse(BaseModel):
    answer: str
    model: str
    tier: str
    route_reasons: list[str]
    sources: list[Source]
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    timings_ms: dict


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter("ask_requests_total", "Answered /ask requests", ["tier", "status"],
                                registry=self.registry)
        self.latency = Histogram("ask_latency_seconds", "End-to-end /ask latency", ["tier"],
                                 buckets=(0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 160), registry=self.registry)
        self.tokens = Counter("ask_tokens_total", "Tokens used", ["tier", "kind"], registry=self.registry)
        self.cost = Counter("ask_cost_usd_total", "Estimated cost of answers", ["tier"], registry=self.registry)


def create_app(agent_factory=None, pricing: Pricing | None = None) -> FastAPI:
    app = FastAPI(title="Nextcloud help desk agent")
    metrics = Metrics()

    @lru_cache(maxsize=1)
    def get_agent() -> RagAgent:
        if agent_factory is not None:
            return agent_factory()
        from .serving import default_agent

        return default_agent()

    def get_pricing() -> Pricing | None:
        if pricing is not None:
            return pricing
        try:
            return load_pricing()
        except (FileNotFoundError, KeyError):
            return None

    @app.get("/health")
    def health() -> dict:
        agent = get_agent()
        return {"status": "ok", "models": {t: s.name for t, (s, _) in agent.models.items()},
                "chunks": len(agent.retriever.chunks)}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        agent = get_agent()
        t = time.perf_counter()
        try:
            a = agent.answer(req.question, force_tier=req.tier)
        except Exception as exc:  # upstream LLM down, timeout, ...
            metrics.requests.labels(req.tier or "auto", "error").inc()
            raise HTTPException(status_code=502, detail=f"LLM backend error: {type(exc).__name__}") from exc
        elapsed = time.perf_counter() - t
        p = get_pricing()
        cost = None
        if p is not None:
            try:
                cost = p.answer_cost(a.model, a.prompt_tokens, a.completion_tokens)
            except KeyError:
                cost = None
        metrics.requests.labels(a.tier, "ok").inc()
        metrics.latency.labels(a.tier).observe(elapsed)
        metrics.tokens.labels(a.tier, "prompt").inc(a.prompt_tokens)
        metrics.tokens.labels(a.tier, "completion").inc(a.completion_tokens)
        if cost is not None:
            metrics.cost.labels(a.tier).inc(cost)
        return AskResponse(
            answer=a.text, model=a.model, tier=a.tier, route_reasons=a.route.reasons,
            sources=[Source(section=s["section"], url=s["url"], rerank=s["rerank"]) for s in a.sources],
            prompt_tokens=a.prompt_tokens, completion_tokens=a.completion_tokens, cost_usd=cost,
            timings_ms={**a.timings_ms, "total_ms": round(elapsed * 1000, 1)},
        )

    @app.get("/metrics")
    def prom() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
