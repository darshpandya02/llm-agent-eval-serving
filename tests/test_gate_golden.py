import json

from agenteval.gate import passed, run_checks
from agenteval.golden import load_golden, load_labels, pick_label_file, resolve_gold

THRESHOLDS = {"checks": {
    "r1": {"file": "retrieval.json", "path": "configs.hybrid_rerank.recall@1", "min": 0.7, "group": "offline"},
    "judge": {"file": "judge_eval.json", "path": "pass_rate", "min": 0.5, "group": "llm"},
}}


def _write(tmp_path, r1):
    (tmp_path / "retrieval.json").write_text(json.dumps({"configs": {"hybrid_rerank": {"recall@1": r1}}}))


def test_gate_passes_when_metrics_meet_floors(tmp_path):
    _write(tmp_path, 0.75)
    (tmp_path / "judge_eval.json").write_text(json.dumps({"pass_rate": 0.6}))
    res = run_checks(THRESHOLDS, tmp_path)
    assert passed(res) and all(r.status == "pass" for r in res)


def test_gate_fails_on_regression(tmp_path):
    _write(tmp_path, 0.69)
    (tmp_path / "judge_eval.json").write_text(json.dumps({"pass_rate": 0.6}))
    res = run_checks(THRESHOLDS, tmp_path)
    assert not passed(res)
    assert [r.name for r in res if r.status == "fail"] == ["r1"]


def test_gate_fails_on_missing_results_but_can_skip_groups(tmp_path):
    _write(tmp_path, 0.8)
    assert not passed(run_checks(THRESHOLDS, tmp_path))
    res = run_checks(THRESHOLDS, tmp_path, skip_groups={"llm"})
    assert passed(res) and {r.status for r in res} == {"pass", "skip"}



def test_golden_set_has_52_unique_questions_with_gold_and_references():
    g = load_golden()
    assert len(g) == 52
    assert len({q["id"] for q in g}) == 52
    for q in g:
        assert q["reference_answer"].strip() and q["gold_chunk_ids"] and q["gold_sections"]


def test_resolve_gold_matches_page_and_phrase_across_whitespace(chunks):
    gold = [{"page": "user_2fa.html", "contains": "generate   BACKUP codes"}]
    assert resolve_gold(gold, chunks) == {1}
    assert resolve_gold([{"page": "calendar.html", "contains": "backup codes"}], chunks) == set()


def test_hand_labels_take_priority_over_provisional(tmp_path):
    (tmp_path / "labels_provisional_unreviewed.jsonl").write_text('{"id": "q01", "label": "correct"}\n')
    assert pick_label_file(tmp_path).name == "labels_provisional_unreviewed.jsonl"
    (tmp_path / "labels_darsh.jsonl").write_text(
        '{"id": "q01", "label": "incorrect"}\n{"id": "q01", "label": "correct"}\n{"id": "q02", "label": "skip"}\n')
    p = pick_label_file(tmp_path)
    assert p.name == "labels_darsh.jsonl"
    assert load_labels(p) == {"q01": True}  # last line wins, skips ignored
