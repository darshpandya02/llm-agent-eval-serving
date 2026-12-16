"""Builds the real agent: retriever from artifacts/, chat models from env."""

from __future__ import annotations

import os

from . import llm
from .rag import RagAgent
from .retrieval import Retriever


def default_agent() -> RagAgent:
    retriever = Retriever.from_artifacts()
    big, small = llm.large(), llm.small()
    models = {"large": (big, llm.chat_model(big)), "small": (small, llm.chat_model(small))}
    routing = os.environ.get("ROUTING", "on").lower() not in ("0", "off", "false")
    return RagAgent(retriever, models, routing=routing)
