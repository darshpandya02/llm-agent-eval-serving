import pytest

from agenteval.cost import Pricing
from agenteval.judge import Judge, available_versions, load_prompt, parse_verdict, render
from agenteval.router import route


def test_short_lookup_with_confident_retrieval_goes_small():
    d = route("How do I create a public share link?", [7.5, 2.0, 1.0])
    assert d.tier == "small"


def test_long_question_goes_large():
    q = "I shared a folder with my team last week and now some of them see an older version of one document"
    assert route(q, [8.0, 1.0]).tier == "large"


def test_troubleshooting_cue_goes_large():
    d = route("Why can't I see my calendar?", [8.0, 1.0])
    assert d.tier == "large" and any("cue" in r for r in d.reasons)


def test_low_or_ambiguous_retrieval_goes_large():
    assert route("How do I export contacts?", [1.0, 0.5]).tier == "large"
    assert route("How do I export contacts?", [6.0, 5.8]).tier == "large"
    assert route("How do I export contacts?", None).tier == "large"


def test_parse_verdict_line_wins_over_earlier_words():
    assert parse_verdict("The answer is incorrect at first glance...\nVERDICT: correct") is True
    assert parse_verdict("Reasoning.\nVerdict: **incorrect**") is False


def test_parse_verdict_accepts_json_and_bare_words():
    assert parse_verdict('{"verdict": "incorrect", "reason": "wrong menu"}') is False
    assert parse_verdict("Correct.") is True


def test_parse_verdict_returns_none_when_ambiguous():
    assert parse_verdict("It is partly correct and partly incorrect.") is None
    assert parse_verdict("") is None


def test_every_prompt_version_has_all_placeholders():
    versions = available_versions()
    assert len(versions) >= 2
    for v in versions:
        t = load_prompt(v)
        for ph in ("{question}", "{reference}", "{answer}"):
            assert ph in t, (v, ph)
    # str.replace rendering: braces inside an answer cannot break the template
    assert render("A={answer}", "q", "r", "use {curly}") == "A=use {curly}"



def test_judge_calls_model_and_parses(tmp_path):
    from tests.conftest import FakeChat

    (tmp_path / "v9.txt").write_text("{question}|{reference}|{answer}")
    j = Judge(FakeChat(reply="VERDICT: incorrect"), "v9", folder=tmp_path)
    assert j("q", "r", "a").verdict is False


def test_answer_cost_follows_measured_throughput():
    p = Pricing(node_usd_per_hour=3.6, tokens_per_second={"big": 100.0, "small": 400.0})
    # 3.6 $/h = 0.001 $/s; big: 1e-5 $/token, small: 2.5e-6 $/token
    assert p.answer_cost("big", 900, 100) == pytest.approx(0.01)
    assert p.answer_cost("small", 900, 100) == pytest.approx(0.0025)
    with pytest.raises(KeyError):
        p.usd_per_token("unmeasured-model")
