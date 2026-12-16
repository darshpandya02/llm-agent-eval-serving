import pytest

from agenteval.retrieval import BM25, MODES, rrf, tokenize


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("How do I restore THE deleted files?") == ["restore", "deleted", "files"]


def test_bm25_scores_only_matching_docs():
    bm = BM25([["trash", "bin", "restore"], ["calendar", "event"]])
    s = bm.scores(["restore"])
    assert s[0] > 0 and s[1] == 0




def test_rrf_scores_match_the_formula():
    fused = dict(rrf([[1, 2], [2, 3]], k=60))
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1] == pytest.approx(1 / 61)
    assert fused[3] == pytest.approx(1 / 62)



def test_rrf_ties_are_broken_deterministically():
    # 1 and 7 both sit at rank 1 of one list: the first list wins the tie
    assert [d for d, _ in rrf([[1], [7]])] == [1, 7]
    assert [d for d, _ in rrf([[7], [1]])] == [7, 1]



def test_every_mode_returns_valid_ranked_hits(retriever):
    for mode in MODES:
        hits = retriever.search("restore deleted files trash", mode=mode, k=3)
        assert 1 <= len(hits) <= 3
        assert hits[0].chunk["page"] == "files_deleted.html", mode


def test_unknown_mode_is_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")
    retriever.reranker = None
    with pytest.raises(RuntimeError):
        retriever.search("calendar", mode="hybrid_rerank")


def test_rerank_reorders_candidates_by_cross_encoder_score(retriever):
    hits = retriever.search("password expiry public link", mode="hybrid_rerank", k=5)
    scores = [h.rerank for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0].chunk["page"] == "files_sharing.html"
