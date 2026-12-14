"""Exhaustive Euclidean nearest-neighbor search and uniform voting."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from .._base import Estimator, integer, matrix, target


class KNeighborsClassifier(Estimator):
    """Assign each query the most frequent label among its nearest training rows.

    Parameters
    ----------
    n_neighbors : int
        Number of votes. Equal distances favor earlier rows and tied votes favor
        the first sorted class.

    Attributes
    ----------
    X_ : ndarray
        Owned copy of the training coordinates.
    classes_, codes_ : ndarray
        Sorted labels and their training-row indices into the label vocabulary.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = integer(n_neighbors, "n_neighbors")

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit a classification model to aligned training observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite, real training coordinates.
        y : array-like of shape (n_samples,)
            Numeric or string labels. Keep label types consistent.

        Returns
        -------
        Self
            The fitted estimator."""
        values = matrix(X)
        if self.n_neighbors > len(values):
            raise ValueError("n_neighbors exceeds the number of training samples")
        classes, codes = np.unique(target(y, len(values)), return_inverse=True)
        self.X_, self.classes_, self.codes_ = values.copy(), classes, codes
        self.n_features_in_ = values.shape[1]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Compute predictions for query observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Queries in the training feature order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predictions in the original class vocabulary."""
        values = self._check(X)
        winners = []
        for query in values:
            distances = np.sum((self.X_ - query)**2, axis=1)
            nearest = np.argsort(distances, kind="stable")[:self.n_neighbors]
            winners.append(np.bincount(self.codes_[nearest]).argmax())
        return self.classes_[winners]
