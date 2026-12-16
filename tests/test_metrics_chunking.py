import json

import pytest

from agenteval.chunking import build_chunks, split_words
from agenteval.metrics import accuracy, cohen_kappa, confusion, mrr, recall_at_k


def test_recall_at_k_counts_any_gold_in_top_k():
    ranked = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    gold = [{1}, {6}, {0}]
    assert recall_at_k(ranked, gold, 1) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, gold, 3) == pytest.approx(2 / 3)


def test_mrr_uses_first_gold_rank_and_cutoff():
    ranked = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    gold = [{2, 3}, {4}, {9}]
    assert mrr(ranked, gold) == pytest.approx((1 / 2 + 1 + 1 / 3) / 3)
    assert mrr(ranked, gold, cutoff=2) == pytest.approx((1 / 2 + 1) / 3)


def test_kappa_is_one_for_perfect_agreement_and_zero_for_constant_rater():
    truth = [True, False, True, False]
    assert cohen_kappa(truth, truth) == pytest.approx(1.0)
    # a judge that always says "correct" agrees 50% here, exactly chance
    assert cohen_kappa(truth, [True] * 4) == pytest.approx(0.0)


def test_kappa_matches_hand_computed_value():
    truth = [True] * 6 + [False] * 4
    pred = [True] * 5 + [False] + [True] + [False] * 3
    # po = 0.8, pe = 0.6*0.6 + 0.4*0.4 = 0.52 -> kappa = 0.28/0.48
    assert accuracy(truth, pred) == pytest.approx(0.8)
    assert cohen_kappa(truth, pred) == pytest.approx(0.28 / 0.48)
    assert confusion(truth, pred) == {"tp": 5, "fn": 1, "fp": 1, "tn": 3}



def test_split_words_overlaps_consecutive_pieces():
    text = " ".join(f"w{i}" for i in range(500))
    pieces = split_words(text, max_words=220, overlap=40)
    assert len(pieces) == 3
    assert pieces[0].split()[-40:] == pieces[1].split()[:40]
    assert pieces[-1].split()[-1] == "w499"


def test_build_chunks_keeps_heading_path_and_merges_tiny_sections(tmp_path):
    body = " ".join(["word"] * 40)
    html = (
        '<section id="top"><h1>Files</h1><p>Short intro.</p>'
        f'<section id="restore"><h2>Restore</h2><p>{body}</p></section></section>'
    )
    pages = tmp_path / "pages.jsonl"
    pages.write_text(json.dumps({"url": "https://docs.nextcloud.com/server/stable/user_manual/en/files.html",
                                 "title": "Files", "html": html}) + "\n")
    chunks = build_chunks(pages)
    assert len(chunks) == 1  # the 2-word intro was merged into the next section
    c = chunks[0]
    assert c["path"] == ["Files", "Restore"] and c["section"] == "files.html#restore"
    assert c["text"].startswith("Short intro.") and c["id"] == 0
