"""Binary CART trees with greedy impurity reduction and constant leaves."""

from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from .._base import Estimator, Matrix, integer, matrix, target


@dataclass(frozen=True)
class _Node:
    value: float
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    def evaluate(self, row: Matrix) -> float:
        node = self
        while node.left is not None and node.right is not None:
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node.value


class _Tree(Estimator):
    classification: bool

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 1,
                 max_features: int | None = None, random_state: int = 0) -> None:
        self.max_depth = integer(max_depth, "max_depth", 0)
        self.min_samples_leaf = integer(min_samples_leaf, "min_samples_leaf")
        self.max_features = None if max_features is None else integer(max_features, "max_features")
        self.random_state = integer(random_state, "random_state", 0)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Build a tree from aligned feature rows and targets.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite, real training coordinates.
        y : array-like of shape (n_samples,)
            Class labels for classification or finite numeric responses for regression.

        Returns
        -------
        Self
            Fitted tree.
        """
        values = matrix(X)
        response = target(y, len(values), numeric=not self.classification)
        n_features = values.shape[1]
        count = self.max_features or n_features
        if count > n_features:
            raise ValueError("max_features exceeds the number of columns")
        classes = np.empty(0)
        if self.classification:
            classes, response = np.unique(response, return_inverse=True)
        rng = np.random.default_rng(self.random_state)

        def grow(rows: np.ndarray, depth: int) -> _Node:
            labels = response[rows]
            prediction = np.bincount(labels).argmax() if self.classification else labels.mean()
            leaf = _Node(float(prediction))
            can_split = depth < self.max_depth and len(rows) >= 2 * self.min_samples_leaf
            if not can_split or np.all(labels == labels[0]):
                return leaf
            # A split's gain is proportional to n_left*n_right/n times the squared
            # distance between child means (class proportions for Gini).
            if self.classification:
                outcomes = np.eye(len(classes))[labels]
            else:
                outcomes = (labels - labels.mean())[:, None]
            features = np.arange(n_features)
            if count < n_features:
                features = rng.choice(n_features, count, replace=False)
            best_gain = 0.0
            best_split = None
            for feature in features:
                order = np.argsort(values[rows, feature], kind="stable")
                sorted_x = values[rows[order], feature]
                cuts = np.flatnonzero(sorted_x[:-1] < sorted_x[1:]) + 1
                valid = (cuts >= self.min_samples_leaf) & (len(rows) - cuts >= self.min_samples_leaf)
                cuts = cuts[valid]
                if not len(cuts):
                    continue
                sums = np.cumsum(outcomes[order], axis=0)
                left = cuts[:, None]
                right = len(rows) - left
                difference = sums[cuts - 1] / left - (sums[-1] - sums[cuts - 1]) / right
                gains = np.sum(difference**2, axis=1) * cuts * (len(rows) - cuts) / len(rows)
                winner = int(gains.argmax())
                if gains[winner] > best_gain:
                    best_gain = gains[winner]
                    cut = cuts[winner]
                    lo, hi = sorted_x[cut - 1], sorted_x[cut]
                    midpoint = lo / 2 + hi / 2
                    threshold = midpoint if lo <= midpoint < hi else lo
                    best_split = feature, threshold, rows[order[:cut]], rows[order[cut:]]
            if best_split is None:
                return leaf
            feature, threshold, lower, upper = best_split
            return _Node(leaf.value, feature, threshold,
                         grow(lower, depth + 1), grow(upper, depth + 1))

        self.root_ = grow(np.arange(len(values)), 0)
        self.n_features_in_ = n_features
        if self.classification:
            self.classes_ = classes
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict one leaf value per query.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Queries in the training feature order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Majority labels or mean responses.
        """
        values = self._check(X)
        leaves = np.array([self.root_.evaluate(row) for row in values])
        return self.classes_[leaves.astype(int)] if self.classification else leaves


class DecisionTreeClassifier(_Tree):
    """Choose splits by Gini reduction and predict the majority label at each leaf.

    Parameters
    ----------
    max_depth : int
        Maximum depth measured in edges from the root.
    min_samples_leaf : int
        Minimum number of observations in either child.
    max_features : int or None
        Number of candidate columns sampled at each node. None uses all columns.
    random_state : int
        Nonnegative seed for feature sampling.

    Attributes
    ----------
    root_ : node
        Fitted binary tree with split rules and leaf values.
    """

    classification = True


class DecisionTreeRegressor(_Tree):
    """Choose splits by squared-error reduction and predict the mean at each leaf.

    Parameters
    ----------
    max_depth : int
        Maximum depth measured in edges from the root.
    min_samples_leaf : int
        Minimum number of observations in either child.
    max_features : int or None
        Number of candidate columns sampled at each node. None uses all columns.
    random_state : int
        Nonnegative seed for feature sampling.

    Attributes
    ----------
    root_ : node
        Fitted binary tree with split rules and leaf values.
    """

    classification = False
