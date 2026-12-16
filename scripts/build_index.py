"""Chunk the manual, embed the chunks with bge-small, write the FAISS index.

    uv run python scripts/build_index.py

Writes artifacts/chunks.json, artifacts/faiss.index, artifacts/manifest.json.
artifacts/ is gitignored; rebuild it with this script.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from agenteval import config
from agenteval.chunking import build_chunks, model_text
from agenteval.retrieval import DenseIndex, STEmbedder


def main() -> int:
    chunks = build_chunks(config.DATA / "pages.jsonl")
    emb = STEmbedder().encode([model_text(c) for c in chunks])
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    DenseIndex(emb).save(config.ARTIFACTS / "faiss.index")
    (config.ARTIFACTS / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
    words = [len(c["text"].split()) for c in chunks]
    manifest = {
        "source": "Nextcloud user manual (stable), CC BY 3.0, Nextcloud GmbH and contributors",
        "pages": len({c["page"] for c in chunks}),
        "chunks": len(chunks),
        "words_per_chunk_mean": round(float(np.mean(words)), 1),
        "embedding_model": config.EMBED_MODEL,
        "dim": int(emb.shape[1]),
    }
    (config.ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
