"""Shared input contracts and softmax computations for the estimators."""

from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray[np.float64]


def matrix(X: ArrayLike) -> Matrix:
    """Convert a nonempty, finite, real feature matrix to float64."""
    raw = np.asarray(X)
    if raw.dtype.kind not in "iuf" or raw.ndim != 2 or 0 in raw.shape:
        raise ValueError("X must be a nonempty 2-D array of real numbers")
    values = raw.astype(float, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("X contains NaN or infinity")
    return values


def target(y: ArrayLike, n: int, *, numeric: bool = False) -> np.ndarray:
    """Validate aligned numeric responses or homogeneous string/numeric labels."""
    values = np.asarray(y)
    kinds = "iuf" if numeric else "biufUS"
    if values.shape != (n,) or values.dtype.kind not in kinds:
        raise ValueError("y must be a 1-D array of supported values, one per sample")
    if values.dtype.kind in "US" and not isinstance(y, np.ndarray):
        # NumPy can promote a mixed sequence such as ["red", np.nan] to text.
        original = np.asarray(y, dtype=object)
        if not all(isinstance(label, (str, bytes)) for label in original):
            raise ValueError("y must contain only text labels or only finite numeric labels")
    if values.dtype.kind in "iuf" and not np.isfinite(values).all():
        raise ValueError("y contains NaN or infinity")
    return values.astype(float) if numeric else values


def integer(value: int, name: str, minimum: int = 1) -> int:
    """Require an integral hyperparameter at or above the given minimum."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def positive(value: float, name: str) -> float:
    """Require a strictly positive finite scalar."""
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def softmax(scores: Matrix) -> Matrix:
    """Normalize class scores in each row after removing a common offset."""
    exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


class Estimator:
    """Check the fitted feature count before inference."""

    n_features_in_: int

    def _check(self, X: ArrayLike) -> Matrix:
        if not hasattr(self, "n_features_in_"):
            raise RuntimeError("call fit before inference")
        values = matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features")
        return values
