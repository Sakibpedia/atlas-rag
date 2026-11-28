import numpy as np
import pytest

from atlas_rag.bm25 import BM25Index

DOCUMENTS = [
    ["alpha", "beta", "alpha", "gamma"],
    ["beta", "delta"],
    ["epsilon", "zeta"],
]


def test_idf_is_higher_for_rarer_terms():
    index = BM25Index(DOCUMENTS)
    assert index.idf("beta") < index.idf("epsilon")
    assert index.idf("missing") == 0.0


def test_scores_match_the_right_document():
    index = BM25Index(DOCUMENTS)
    scores = index.scores(["alpha"])
    assert scores[0] > scores[1] == scores[2]


def test_unknown_query_terms_do_not_change_scores():
    index = BM25Index(DOCUMENTS)
    np.testing.assert_allclose(index.scores(["unknown"]), np.zeros(3))


def test_k1_controls_term_frequency_saturation():
    low = BM25Index(DOCUMENTS, k1=0.2).scores(["alpha"])[0]
    high = BM25Index(DOCUMENTS, k1=5.0).scores(["alpha"])[0]
    assert high > low


def test_length_normalization_changes_ranking():
    short = BM25Index([["term", "term"], ["term"] + ["other"] * 20], b=0.0)
    strong = BM25Index([["term", "term"], ["term"] + ["other"] * 20], b=1.0)
    assert strong.scores(["term"])[0] > weak_score(short)


def weak_score(index: BM25Index) -> float:
    return float(index.scores(["term"])[0])


def test_empty_query_and_empty_index():
    index = BM25Index(DOCUMENTS)
    np.testing.assert_allclose(index.scores([]), np.zeros(3))
    assert BM25Index([]).scores(["term"]).size == 0


def test_invalid_parameters():
    with pytest.raises(ValueError):
        BM25Index(DOCUMENTS, k1=0)
    with pytest.raises(ValueError):
        BM25Index(DOCUMENTS, b=1.5)
