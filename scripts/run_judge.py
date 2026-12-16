"""Run the LLM judge over generated answers and score it against hand labels.

    JUDGE_BASE_URL=http://localhost:8001/v1 JUDGE_MODEL=tinyllama-1.1b-chat \
        uv run python scripts/run_judge.py --tag tinyllama --versions v1 v2 v3

For every prompt version and answer tier, asks the judge whether each answer
is correct (verdicts are cached in results/judge_verdicts_<tag>.jsonl, keyed
by version + question + answer hash). Then:

  results/judge_agreement.json  per judge and prompt version: accuracy, Cohen's
                                kappa and the confusion matrix against the label
                                file (golden/labels_darsh.jsonl if present,
                                otherwise the provisional, unreviewed file)
  results/judge_eval.json       pass rate of the configured judge version
                                (config/judge.json) on each answer tier

An unparseable judge reply counts as a disagreement with the label and as a
fail in the pass rate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from agenteval import config, llm
from agenteval.answers import load_answers
from agenteval.golden import PROVISIONAL_LABELS, load_golden, pick_label_file, read_jsonl, write_jsonl
from agenteval.judge import Judge
from agenteval.metrics import accuracy, cohen_kappa, confusion


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="short name for this judge model in the results files")
    ap.add_argument("--versions", nargs="+", default=None)
    ap.add_argument("--tiers", nargs="+", default=["large", "small"])
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    judge_cfg = json.loads((config.ROOT / "config" / "judge.json").read_text())
    versions = args.versions or [judge_cfg["version"]]
    spec = llm.judge()
    model = llm.chat_model(spec, max_tokens=160)
    golden = {q["id"]: q for q in load_golden()}

    cache_path = config.RESULTS / f"judge_verdicts_{args.tag}.jsonl"
    cache = {(r["version"], r["id"], r["answer_sha"]): r for r in read_jsonl(cache_path)}
    for version in versions:
        judge = Judge(model, version)
        for tier in args.tiers:
            answers = load_answers(tier)
            todo = [a for a in answers.values() if (version, a["id"], a["answer_sha"]) not in cache]
            t0 = time.perf_counter()

            def run(a):
                q = golden[a["id"]]
                j = judge(q["question"], q["reference_answer"], a["answer"])
                return {"version": version, "id": a["id"], "tier": tier, "answer_sha": a["answer_sha"],
                        "verdict": j.verdict, "raw": j.raw}

            with ThreadPoolExecutor(args.concurrency) as ex:
                for r in ex.map(run, todo):
                    cache[(r["version"], r["id"], r["answer_sha"])] = r
            write_jsonl(cache_path, list(cache.values()))
            print(f"{args.tag} {version} {tier}: judged {len(todo)} new answers in {time.perf_counter() - t0:.0f}s")

    def verdict(version, a):
        r = cache.get((version, a["id"], a["answer_sha"]))
        return None if r is None else r["verdict"]

    # agreement with labels (labels are on the large-model answers)
    label_file = pick_label_file()
    agreement = load_json(config.RESULTS / "judge_agreement.json")
    if label_file is not None:
        labels = {r["id"]: r for r in read_jsonl(label_file) if r.get("label") in ("correct", "incorrect")}
        entry = {"judge_model": spec.name, "label_file": f"golden/{label_file.name}",
                 "labels_are_provisional": label_file.name == PROVISIONAL_LABELS, "versions": {}}
        for version in sorted({v for v, _, _ in cache}):
            truth, pred, raw_pred = [], [], []
            for tier in ("large", "small"):
                answers = load_answers(tier)
                for qid, lab in labels.items():
                    if lab.get("tier", "large") != tier:
                        continue
                    a = answers.get(qid)
                    if a is None or a["answer_sha"] != lab["answer_sha"]:
                        continue  # label is for an older answer text
                    v = verdict(version, a)
                    truth.append(lab["label"] == "correct")
                    raw_pred.append(v)
                    pred.append(v if v is not None else not truth[-1])  # unparsed = disagreement
            if not truth:
                continue
            entry["versions"][version] = {
                "n": len(truth), "agree": sum(t == p for t, p in zip(truth, pred)),
                "accuracy": round(accuracy(truth, pred), 3), "cohen_kappa": round(cohen_kappa(truth, pred), 3),
                "confusion_positive_is_correct": confusion(truth, pred),
                "unparsed": sum(v is None for v in raw_pred),
                "labels_correct_share": round(sum(truth) / len(truth), 3),
            }
        agreement[args.tag] = entry
        (config.RESULTS / "judge_agreement.json").write_text(json.dumps(agreement, indent=2))
        for v, m in entry["versions"].items():
            print(f"agreement {args.tag} {v}: {m['agree']}/{m['n']} acc={m['accuracy']} kappa={m['cohen_kappa']} unparsed={m['unparsed']}")

    # pass rate of the configured judge version
    if args.tag == judge_cfg["tag"]:
        version = judge_cfg["version"]
        ev = {"judge_tag": args.tag, "judge_model": spec.name, "version": version, "tiers": {}}
        for tier in ("large", "small"):
            answers = load_answers(tier)
            vs = [verdict(version, a) for a in answers.values()]
            if vs:
                ev["tiers"][tier] = {"n": len(vs), "judged": sum(v is not None for v in vs),
                                     "passed": sum(v is True for v in vs),
                                     "pass_rate": round(sum(v is True for v in vs) / len(vs), 3)}
        (config.RESULTS / "judge_eval.json").write_text(json.dumps(ev, indent=2))
        print(json.dumps(ev["tiers"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
