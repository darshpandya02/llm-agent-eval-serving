"""Paths, model names and knobs shared by the scripts, the API and the tests.

Anything that talks to an LLM reads its endpoint from the environment, so the
same code works against vLLM in kind, vLLM on a GPU cluster, or any other
OpenAI-compatible server.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", ROOT / "artifacts"))
RESULTS = ROOT / "results"
GOLDEN = ROOT / "golden"
JUDGE_PROMPTS = ROOT / "judge" / "prompts"

EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

RRF_K = 60  # reciprocal rank fusion constant
FIRST_STAGE_K = 50  # candidates from each of BM25 and FAISS before fusion
RERANK_CANDIDATES = 20  # fused candidates passed to the cross-encoder
CONTEXT_CHUNKS = 3  # chunks placed in the prompt (TinyLlama has a 2048-token window)

# LLM endpoints (OpenAI-compatible). Large and small can be the same server.
LARGE_BASE_URL = os.environ.get("LARGE_BASE_URL", "http://localhost:8001/v1")
LARGE_MODEL = os.environ.get("LARGE_MODEL", "tinyllama-1.1b-chat")
SMALL_BASE_URL = os.environ.get("SMALL_BASE_URL", "http://localhost:8002/v1")
SMALL_MODEL = os.environ.get("SMALL_MODEL", "smollm2-360m-instruct")
JUDGE_BASE_URL = os.environ.get("JUDGE_BASE_URL", LARGE_BASE_URL)
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", LARGE_MODEL)
LLM_API_KEY = os.environ.get("LLM_API_KEY", "not-needed")  # vLLM ignores it unless --api-key is set
MAX_ANSWER_TOKENS = int(os.environ.get("MAX_ANSWER_TOKENS", "256"))
LLM_TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "180"))
