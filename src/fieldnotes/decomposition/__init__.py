"""Principal component analysis by centered singular value decomposition."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from .._base import Estimator, Matrix, integer, matrix


class PCA(Estimator):
    """Find orthogonal axes minimizing squared rank-k reconstruction error.

    Parameters
    ----------
    n_components : int
        Number of axes to retain, at most min(n_samples, n_features).

    Attributes
    ----------
    mean_, components_ : ndarray
        Training feature means and principal directions stored as rows.
    explained_variance_, explained_variance_ratio_ : ndarray
        Sample variance along each retained axis and its share of total variance.
        Constant data have zero ratios by convention.
    """

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = integer(n_components, "n_components")

    def fit(self, X: ArrayLike) -> Self:
        """Fit the estimator to feature coordinates.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite, real training coordinates.

        Returns
        -------
        Self
            The fitted estimator."""
        values = matrix(X)
        if len(values) < 2 or self.n_components > min(values.shape):
            raise ValueError("PCA needs at least two rows and at most min(X.shape) components")
        center = values.mean(axis=0)
        _, singular, axes = np.linalg.svd(values - center, full_matrices=False)
        # Resolve arbitrary signs by making the largest-magnitude loading positive.
        axes *= np.sign(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)])[:, None]
        variance = singular**2 / (len(values) - 1)
        kept = variance[:self.n_components]
        self.mean_, self.components_ = center, axes[:self.n_components]
        self.explained_variance_ = kept
        total = variance.sum()
        self.explained_variance_ratio_ = kept / total if total else np.zeros_like(kept)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X: ArrayLike) -> Matrix:
        """Project centered observations onto the retained axes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Observations in training feature order.

        Returns
        -------
        ndarray of shape (n_samples, n_components)
            Coordinates in the fitted basis.
        """
        return (self._check(X) - self.mean_) @ self.components_.T
