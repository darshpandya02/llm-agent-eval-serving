"""The answer chain: retrieve -> route -> prompt -> chat model, as LangChain runnables."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from . import config
from .llm import ModelSpec, usage_of
from .retrieval import Hit, Retriever
from .router import RouteDecision, route

SYSTEM = (
    "You are the help desk for a Nextcloud workspace. Answer the user's question using only the "
    "manual excerpts below. Be brief and concrete: give the steps or the setting name. If the "
    "excerpts do not contain the answer, say you don't know.\n\nExcerpts:\n{context}"
)
PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{question}")])


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] {' > '.join(h.chunk['path'])}\n{h.chunk['text']}" for i, h in enumerate(hits, start=1)
    )


@dataclass
class Answer:
    question: str
    text: str
    model: str
    tier: str
    route: RouteDecision
    sources: list[dict]
    prompt_tokens: int
    completion_tokens: int
    timings_ms: dict = field(default_factory=dict)


class RagAgent:
    """Wires the retriever, the router and two chat models together.

    `models` maps tier ("large" / "small") to (ModelSpec, chat model). Passing
    chat models in keeps the API testable with a fake model.
    """

    def __init__(self, retriever: Retriever, models: dict[str, tuple[ModelSpec, BaseChatModel]],
                 routing: bool = True, k: int = config.CONTEXT_CHUNKS):
        self.retriever = retriever
        self.models = models
        self.routing = routing
        self.k = k
        self.retrieve = RunnableLambda(self._retrieve)

    def _retrieve(self, question: str) -> dict:
        t = time.perf_counter()
        hits = self.retriever.search(question, mode="hybrid_rerank", k=self.k)
        return {"question": question, "hits": hits, "retrieval_ms": (time.perf_counter() - t) * 1000}

    def chain_for(self, tier: str):
        _, model = self.models[tier]
        return PROMPT | model

    def answer(self, question: str, force_tier: str | None = None) -> Answer:
        r = self.retrieve.invoke(question)
        hits: list[Hit] = r["hits"]
        decision = route(question, [h.rerank for h in hits if h.rerank is not None])
        tier = force_tier or (decision.tier if self.routing else "large")
        spec, _ = self.models[tier]
        t = time.perf_counter()
        msg = self.chain_for(tier).invoke({"question": question, "context": format_context(hits)})
        gen_ms = (time.perf_counter() - t) * 1000
        p, c = usage_of(msg)
        return Answer(
            question=question,
            text=StrOutputParser().invoke(msg).strip(),
            model=spec.name,
            tier=tier,
            route=decision,
            sources=[{"section": h.chunk["section"], "url": h.chunk["url"], "rerank": h.rerank,
                      "chunk_id": h.chunk["id"]} for h in hits],
            prompt_tokens=p,
            completion_tokens=c,
            timings_ms={"retrieval_ms": round(r["retrieval_ms"], 1), "generation_ms": round(gen_ms, 1)},
        )
