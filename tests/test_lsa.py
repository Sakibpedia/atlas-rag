import numpy as np
import pytest

from atlas_rag.lsa import LSAEmbedder
from atlas_rag.vector import l2_normalize, top_k_indices

DOCUMENTS = [
    ["retrieval", "documents", "query", "rank"],
    ["retrieval", "documents", "bm25", "score"],
    ["neural", "networks", "learn", "weights"],
    ["transformers", "attention", "tokens", "softmax"],
]


def test_fit_shapes_and_normalization():
    embedder = LSAEmbedder.fit(DOCUMENTS, n_components=2)
    assert embedder.document_embeddings.shape == (4, 2)
    assert embedder.dimensions == 2
    np.testing.assert_allclose(
        np.linalg.norm(embedder.document_embeddings, axis=1), np.ones(4), atol=1e-9
    )


def test_query_ranks_matching_document_first():
    embedder = LSAEmbedder.fit(DOCUMENTS, n_components=2)
    scores = embedder.scores(["retrieval", "documents"])
    assert top_k_indices(scores, 1)[0] in (0, 1)


def test_embedding_of_unknown_terms_is_finite():
    embedder = LSAEmbedder.fit(DOCUMENTS, n_components=3)
    vector = embedder.embed(["zzzz-unknown"])
    assert np.all(np.isfinite(vector))


def test_components_are_capped_by_vocabulary():
    embedder = LSAEmbedder.fit(DOCUMENTS, n_components=100)
    assert embedder.dimensions <= min(100, len(embedder.vocab))


def test_l2_normalize_handles_zero_vectors():
    result = l2_normalize(np.zeros((2, 3)))
    assert np.all(np.isfinite(result))


def test_top_k_indices_is_sorted_and_bounded():
    scores = np.asarray([0.1, 0.9, 0.5, 0.7])
    assert top_k_indices(scores, 2) == [1, 3]
    assert top_k_indices(scores, 10) == [1, 3, 2, 0]
    assert top_k_indices(scores, 0) == []


def test_fit_requires_documents():
    with pytest.raises(ValueError):
        LSAEmbedder.fit([])
