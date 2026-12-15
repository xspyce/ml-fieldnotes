"""Least squares and multinomial logistic regression."""

import numpy as np
from numpy.typing import ArrayLike
from typing import Self

from .._base import Estimator, Matrix, integer, matrix, positive, softmax, target


class LinearRegression(Estimator):
    """Minimize squared residuals with an unpenalized intercept.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Slopes obtained by centered least squares.
    intercept_ : float
        Predicted response at the feature origin.
    """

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
        center = values.mean(axis=0)
        slopes = np.linalg.lstsq(values - center, response - response.mean(), rcond=None)[0]
        self.coef_ = slopes
        self.intercept_ = float(response.mean() - center @ slopes)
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
        return self._check(X) @ self.coef_ + self.intercept_


class LogisticRegression(Estimator):
    """Fit multinomial logit by full-batch gradient descent on mean cross-entropy.

    Parameters
    ----------
    learning_rate : float
        Positive step size for weights and intercepts.
    max_iter : int
        Number of gradient updates from zero.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features, n_classes)
        Per-class logit weights.
    intercept_ : ndarray
        Per-class biases in sorted classes_ order.
    """

    def __init__(self, learning_rate: float = 0.15, max_iter: int = 600) -> None:
        self.learning_rate = positive(learning_rate, "learning_rate")
        self.max_iter = integer(max_iter, "max_iter")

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
        if len(classes) < 2:
            raise ValueError("logistic regression needs at least two classes")
        weights = np.zeros((values.shape[1], len(classes)))
        bias = np.zeros(len(classes))
        expected = np.eye(len(classes))[codes]
        for _ in range(self.max_iter):
            error = (softmax(values @ weights + bias) - expected) / len(values)
            weights -= self.learning_rate * (values.T @ error)
            bias -= self.learning_rate * error.sum(axis=0)
        self.coef_, self.intercept_, self.classes_ = weights, bias, classes
        self.n_features_in_ = values.shape[1]
        return self

    def predict_proba(self, X: ArrayLike) -> Matrix:
        """Compute predictions for query observations.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Queries in the training feature order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Class probabilities in classes_ order."""
        return softmax(self._check(X) @ self.coef_ + self.intercept_)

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
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
