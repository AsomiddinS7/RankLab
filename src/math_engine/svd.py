
"""Singular Value Decomposition and low-rank approximation."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass
class SVDResult:
    A: np.ndarray
    B: np.ndarray
    singular_values: np.ndarray
    rank: int
    original_shape: tuple[int, int]
    reconstruction_error: float
    relative_error: float
    retained_energy: float
    original_parameters: int
    compressed_parameters: int
    compression_ratio: float
    parameter_reduction: float
    decomposition_time: float


def truncated_svd(
    weight_matrix: np.ndarray,
    rank: int
) -> SVDResult:
    """Compute a rank-k approximation using truncated SVD."""

    W = np.asarray(weight_matrix, dtype=np.float64)

    if W.ndim != 2 or W.size == 0:
        raise ValueError("Input must be a non-empty 2D matrix.")

    if not np.all(np.isfinite(W)):
        raise ValueError("Matrix contains non-finite values.")

    m, n = W.shape
    max_rank = min(m, n)

    if (
        isinstance(rank, bool)
        or not isinstance(rank, (int, np.integer))
        or not 1 <= rank <= max_rank
    ):
        raise ValueError(
            f"Rank must be an integer between 1 and {max_rank}."
        )

    start = perf_counter()

    U, S, Vt = np.linalg.svd(
        W,
        full_matrices=False
    )

    elapsed = perf_counter() - start

    # Construct the low-rank factors.
    A = U[:, :rank] * S[:rank]
    B = Vt[:rank, :]

    # Calculate approximation metrics.
    error = float(np.linalg.norm(S[rank:]))
    total_norm = float(np.linalg.norm(S))

    relative_error = (
        error / total_norm if total_norm > 0 else 0.0
    )

    retained_energy = (
        (float(np.linalg.norm(S[:rank])) / total_norm) ** 2
        if total_norm > 0 else 1.0
    )

    original_parameters = m * n
    compressed_parameters = rank * (m + n)

    return SVDResult(
        A=A,
        B=B,
        singular_values=S,
        rank=rank,
        original_shape=(m, n),
        reconstruction_error=error,
        relative_error=relative_error,
        retained_energy=retained_energy,
        original_parameters=original_parameters,
        compressed_parameters=compressed_parameters,
        compression_ratio=(
            original_parameters / compressed_parameters
        ),
        parameter_reduction=(
            1 - compressed_parameters / original_parameters
        ),
        decomposition_time=elapsed
    )
