"""LangChain chat clients for any OpenAI-compatible endpoint (vLLM in practice)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from . import config


@dataclass(frozen=True)
class ModelSpec:
    name: str  # the served model name the endpoint expects
    base_url: str
    tier: str  # "large" or "small"


def large() -> ModelSpec:
    return ModelSpec(config.LARGE_MODEL, config.LARGE_BASE_URL, "large")


def small() -> ModelSpec:
    return ModelSpec(config.SMALL_MODEL, config.SMALL_BASE_URL, "small")


def judge() -> ModelSpec:
    return ModelSpec(config.JUDGE_MODEL, config.JUDGE_BASE_URL, "judge")


@lru_cache(maxsize=8)
def chat_model(spec: ModelSpec, max_tokens: int = config.MAX_ANSWER_TOKENS) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=spec.name,
        base_url=spec.base_url,
        api_key=config.LLM_API_KEY,
        temperature=0.0,
        max_tokens=max_tokens,
        timeout=config.LLM_TIMEOUT_S,
        max_retries=1,
    )


def usage_of(message) -> tuple[int, int]:
    """(prompt_tokens, completion_tokens) from an AIMessage; zeros if the backend sent none."""
    meta = getattr(message, "usage_metadata", None) or {}
    return int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))
