import numpy as np
import pytest

from atlas_rag.fusion import reciprocal_rank_fusion


def test_single_ranking_preserves_order():
    scores = reciprocal_rank_fusion([[5, 2, 9]], size=10)
    assert scores[5] > scores[2] > scores[9] > scores[0]


def test_two_rankings_reward_agreement():
    scores = reciprocal_rank_fusion([[1, 2, 3], [1, 2, 4]], size=5)
    assert scores[1] > scores[2] > scores[3]


def test_higher_constant_compresses_differences():
    low = reciprocal_rank_fusion([[0, 1]], size=2, constant=1)
    high = reciprocal_rank_fusion([[0, 1]], size=2, constant=100)
    assert low[0] / low[1] > high[0] / high[1]


def test_out_of_range_indices_are_ignored():
    scores = reciprocal_rank_fusion([[100, -1, 2]], size=4)
    assert scores[2] > 0
    assert np.count_nonzero(scores) == 1


def test_empty_rankings():
    np.testing.assert_allclose(reciprocal_rank_fusion([], size=3), np.zeros(3))


def test_invalid_constant():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[0]], size=2, constant=0)
