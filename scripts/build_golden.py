"""Build golden/golden_set.jsonl from the hand-written questions.

Each source question names the page and a phrase that must appear in a gold
chunk (golden/questions_source.jsonl). This script resolves that to concrete
chunk ids and section ids for the current chunking, so the golden file is
explicit about which chunks count as correct, while the phrase-based source
still survives a change to the chunker.

    uv run python scripts/build_golden.py
"""

from __future__ import annotations

import json
import sys

from agenteval import config
from agenteval.chunking import build_chunks
from agenteval.golden import resolve_gold


def main() -> int:
    chunks = build_chunks(config.DATA / "pages.jsonl")
    out = []
    for line in (config.GOLDEN / "questions_source.jsonl").open():
        q = json.loads(line)
        ids = resolve_gold(q["gold"], chunks)
        if not ids:
            raise SystemExit(f"{q['id']}: no chunk matches its gold phrase")
        out.append({
            "id": q["id"],
            "question": q["question"],
            "reference_answer": q["answer"],
            "gold_chunk_ids": sorted(ids),
            "gold_sections": sorted({chunks[i]["section"] for i in ids}),
            "gold_phrases": q["gold"],
        })
    with (config.GOLDEN / "golden_set.jsonl").open("w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(out)} questions, {len(chunks)} chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
