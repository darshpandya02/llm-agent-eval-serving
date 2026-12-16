"""Hand-label generated answers as correct or incorrect.

    uv run python label.py                 # label the large-model answers
    uv run python label.py --tier small    # or the small-model ones
    uv run python label.py --relabel       # go through already-labeled ones again

Shows the question, the reference answer from the golden set and the
generated answer, then asks:  [c]orrect  [i]ncorrect  [s]kip  [q]uit.
Labels are appended to golden/labels_darsh.jsonl together with the hash of
the answer text, so a regenerated answer has to be labeled again. Progress is
saved after every keypress; run it again to continue.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from agenteval import config
from agenteval.answers import load_answers
from agenteval.golden import HAND_LABELS, load_golden, read_jsonl

KEYS = {"c": "correct", "i": "incorrect", "s": "skip"}


def wrap(text: str) -> str:
    return "\n".join(textwrap.fill(p, 100, initial_indent="    ", subsequent_indent="    ")
                     for p in text.splitlines() if p.strip())


def main(argv: list[str] | None = None, read=input, out=print) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="large", choices=["large", "small"])
    ap.add_argument("--file", default=str(config.GOLDEN / HAND_LABELS))
    ap.add_argument("--relabel", action="store_true")
    args = ap.parse_args(argv)

    answers = load_answers(args.tier)
    if not answers:
        out(f"No {args.tier} answers yet; run scripts/generate_answers.py first.")
        return 1
    label_file = Path(args.file)
    done = {(r["id"], r["answer_sha"]) for r in read_jsonl(label_file)
            if r.get("label") in ("correct", "incorrect")}
    todo = [q for q in load_golden() if q["id"] in answers
            and (args.relabel or (q["id"], answers[q["id"]]["answer_sha"]) not in done)]
    out(f"{len(todo)} answers to label ({args.tier}); labels go to {args.file}")
    with label_file.open("a") as f:
        for n, q in enumerate(todo, 1):
            a = answers[q["id"]]
            out(f"\n[{n}/{len(todo)}] {q['id']}  ({a['model']})")
            out("QUESTION:\n" + wrap(q["question"]))
            out("REFERENCE:\n" + wrap(q["reference_answer"]))
            out("ANSWER:\n" + wrap(a["answer"] or "(empty)"))
            while True:
                k = read("[c]orrect / [i]ncorrect / [s]kip / [q]uit > ").strip().lower()[:1]
                if k == "q":
                    return 0
                if k in KEYS:
                    break
            f.write(json.dumps({"id": q["id"], "tier": args.tier, "label": KEYS[k],
                                "answer_sha": a["answer_sha"], "labeler": "darsh",
                                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
            f.flush()
    out("All done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
