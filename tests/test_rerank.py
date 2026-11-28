import numpy as np
import pytest

from atlas_rag.rerank import FEATURE_NAMES, LogisticRanker, build_features, sigmoid


def test_sigmoid_bounds():
    values = sigmoid(np.asarray([-100.0, 0.0, 100.0]))
    assert values[0] < values[1] < values[2]
    assert np.all((values >= 0) & (values <= 1))


def test_build_features_shape_and_ranges():
    features = build_features(
        ["alpha", "beta"],
        [0, 1],
        [["alpha", "beta", "gamma"], ["delta"]],
        [["alpha"], ["delta"]],
        np.asarray([2.0, 0.0]),
        np.asarray([0.8, 0.1]),
        np.asarray([0.02, 0.01]),
        lambda term: 2.0 if term == "alpha" else 1.0,
        average_length=2.0,
    )
    assert features.shape == (2, len(FEATURE_NAMES))
    assert np.all(np.isfinite(features))


def test_fit_separates_two_classes():
    rng = np.random.default_rng(3)
    negatives = rng.normal(0.0, 0.3, size=(40, 3))
    positives = rng.normal(2.0, 0.3, size=(40, 3))
    features = np.vstack([negatives, positives])
    labels = np.asarray([0] * 40 + [1] * 40)
    ranker = LogisticRanker().fit(features, labels, epochs=500)
    probabilities = ranker.predict_proba(features)
    assert probabilities[:40].mean() < 0.2
    assert probabilities[40:].mean() > 0.8


def test_unfitted_ranker_raises():
    with pytest.raises(RuntimeError):
        LogisticRanker().predict_proba(np.zeros((1, 3)))
    with pytest.raises(RuntimeError):
        LogisticRanker().to_dict()


def test_fit_validation():
    with pytest.raises(ValueError):
        LogisticRanker().fit(np.empty((0, 2)), np.empty(0))
    with pytest.raises(ValueError):
        LogisticRanker().fit(np.ones((4, 2)), np.zeros(4))


def test_save_and_round_trip(tmp_path):
    features = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [2.0, 2.0]])
    labels = np.asarray([0, 0, 1, 1])
    ranker = LogisticRanker().fit(features, labels, epochs=25)
    path = tmp_path / "ranker.json"
    ranker.save(path)
    loaded = LogisticRanker.load(path)
    np.testing.assert_allclose(
        loaded.predict_proba(features), ranker.predict_proba(features)
    )
    assert len(ranker.top_features) == features.shape[1]
