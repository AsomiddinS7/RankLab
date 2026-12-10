
import numpy as np
import pytest

from src.math_engine.svd import truncated_svd


def test_full_rank_reconstruction():
    W = np.array([
        [5, 2, 1],
        [1, 3, 4],
        [2, 1, 6]
    ], dtype=float)

    result = truncated_svd(W, rank=3)

    np.testing.assert_allclose(
        result.A @ result.B,
        W,
        atol=1e-10
    )


def test_factor_dimensions():
    W = np.random.default_rng(42).normal(
        size=(8, 10)
    )

    result = truncated_svd(W, rank=2)

    assert result.A.shape == (8, 2)
    assert result.B.shape == (2, 10)


def test_reconstruction_error():
    W = np.diag([5.0, 3.0, 1.0])

    result = truncated_svd(W, rank=1)

    assert result.reconstruction_error == pytest.approx(
        np.sqrt(10)
    )


def test_retained_energy():
    W = np.diag([5.0, 3.0, 1.0])

    result = truncated_svd(W, rank=2)

    assert result.retained_energy == pytest.approx(
        34 / 35
    )


def test_parameter_reduction():
    W = np.ones((8, 10))

    result = truncated_svd(W, rank=2)

    assert result.original_parameters == 80
    assert result.compressed_parameters == 36
    assert result.parameter_reduction == pytest.approx(
        0.55
    )


def test_zero_matrix():
    W = np.zeros((8, 10))

    result = truncated_svd(W, rank=2)

    assert result.reconstruction_error == 0
    assert result.relative_error == 0
    assert result.retained_energy == 1


@pytest.mark.parametrize("rank", [0, -1, 4, 1.5])
def test_invalid_rank(rank):
    W = np.eye(3)

    with pytest.raises(ValueError):
        truncated_svd(W, rank=rank)


def test_invalid_matrix():
    with pytest.raises(ValueError):
        truncated_svd(np.array([1, 2, 3]), rank=1)
