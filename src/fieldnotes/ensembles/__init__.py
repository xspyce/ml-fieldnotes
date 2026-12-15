"""Bootstrap classification forests and squared-error gradient boosting."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from .._base import Estimator, Matrix, integer, matrix, positive, target
from ..trees import DecisionTreeClassifier, DecisionTreeRegressor


class RandomForestClassifier(Estimator):
    """Take the majority vote of randomized CART trees fitted to bootstrap samples.

    Parameters
    ----------
    n_estimators : int
        Number of bootstrap samples and trees.
    max_depth : int
        Maximum tree depth. Each split considers floor(sqrt(n_features)) columns.
    random_state : int
        Nonnegative seed for sampling rows and generating tree seeds.

    Attributes
    ----------
    estimators_ : list of DecisionTreeClassifier
        Trees that vote with encoded class indices.
    classes_ : ndarray
        Sorted original labels. Voting ties favor the first sorted label.
    """

    def __init__(self, n_estimators: int = 35, max_depth: int = 5,
                 random_state: int = 0) -> None:
        self.n_estimators = integer(n_estimators, "n_estimators")
        self.max_depth = integer(max_depth, "max_depth", 0)
        self.random_state = integer(random_state, "random_state", 0)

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
        classes, codes = np.unique(target(y, len(values)), return_inverse=True)
        rng = np.random.default_rng(self.random_state)
        trees = []
        for _ in range(self.n_estimators):
            rows = rng.integers(len(values), size=len(values))
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=int(np.sqrt(values.shape[1])),
                random_state=int(rng.integers(2**32)),
            )
            trees.append(tree.fit(values[rows], codes[rows]))
        self.estimators_, self.classes_ = trees, classes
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
        votes = np.zeros((len(values), len(self.classes_)), dtype=int)
        for tree in self.estimators_:
            votes[np.arange(len(values)), tree.predict(values)] += 1
        return self.classes_[votes.argmax(axis=1)]


class GradientBoostingRegressor(Estimator):
    """Fit a sequence of shallow regression trees to the current residuals.

    Parameters
    ----------
    n_estimators : int
        Number of additive updates to squared-error predictions.
    learning_rate : float
        Positive multiplier for each correction.
    max_depth : int
        Maximum depth per correction tree.

    Attributes
    ----------
    intercept_ : float
        Training mean, the prediction before the first correction.
    estimators_ : list of DecisionTreeRegressor
        Residual trees in fitting order.
    """

    def __init__(self, n_estimators: int = 45, learning_rate: float = 0.08,
                 max_depth: int = 2) -> None:
        self.n_estimators = integer(n_estimators, "n_estimators")
        self.learning_rate = positive(learning_rate, "learning_rate")
        self.max_depth = integer(max_depth, "max_depth", 0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit a response model to aligned training observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite, real training coordinates.
        y : array-like of shape (n_samples,)
            Finite numeric responses.

        Returns
        -------
        Self
            The fitted estimator."""
        values = matrix(X)
        response = target(y, len(values), numeric=True)
        intercept = float(response.mean())
        residual = response - intercept
        trees = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(self.max_depth).fit(values, residual)
            residual -= self.learning_rate * tree.predict(values)
            trees.append(tree)
        self.intercept_, self.estimators_ = intercept, trees
        self.n_features_in_ = values.shape[1]
        return self

    def predict(self, X: ArrayLike) -> Matrix:
        """Compute predictions for query observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Queries in the training feature order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted numeric responses."""
        values = self._check(X)
        prediction = np.full(len(values), self.intercept_)
        for tree in self.estimators_:
            prediction += self.learning_rate * tree.predict(values)
        return prediction
