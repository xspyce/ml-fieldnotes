"""One-hidden-layer neural network trained by backpropagation."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from .._base import Estimator, Matrix, integer, matrix, positive, softmax, target


class MLPClassifier(Estimator):
    """Fit a tanh hidden layer and a softmax output to minimize mean cross-entropy.

    Parameters
    ----------
    hidden_units : int
        Width of the hidden layer.
    learning_rate : float
        Full-batch gradient descent step size.
    max_iter : int
        Number of backpropagation updates.
    random_state : int
        Nonnegative initialization seed, reset on every fit.

    Attributes
    ----------
    weights_, biases_ : tuple
        Input-to-hidden and hidden-to-output parameters, in forward order.
    classes_ : ndarray
        Original labels in output-column order.
    """

    def __init__(self, hidden_units: int = 10, learning_rate: float = 0.1,
                 max_iter: int = 800, random_state: int = 0) -> None:
        self.hidden_units = integer(hidden_units, "hidden_units")
        self.learning_rate = positive(learning_rate, "learning_rate")
        self.max_iter = integer(max_iter, "max_iter")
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
        if len(classes) < 2:
            raise ValueError("the neural network needs at least two classes")
        rng = np.random.default_rng(self.random_state)
        n_features = values.shape[1]
        w1 = rng.normal(size=(n_features, self.hidden_units)) / np.sqrt(n_features)
        w2 = rng.normal(size=(self.hidden_units, len(classes))) / np.sqrt(self.hidden_units)
        b1, b2 = np.zeros(self.hidden_units), np.zeros(len(classes))
        expected = np.eye(len(classes))[codes]
        for _ in range(self.max_iter):
            hidden = np.tanh(values @ w1 + b1)
            delta = (softmax(hidden @ w2 + b2) - expected) / len(values)
            # Differentiate through the original output weights before updating either layer.
            hidden_delta = (delta @ w2.T) * (1 - hidden**2)
            w2 -= self.learning_rate * (hidden.T @ delta)
            b2 -= self.learning_rate * delta.sum(axis=0)
            w1 -= self.learning_rate * (values.T @ hidden_delta)
            b1 -= self.learning_rate * hidden_delta.sum(axis=0)
        self.weights_, self.biases_ = (w1, w2), (b1, b2)
        self.n_features_in_, self.classes_ = n_features, classes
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
        values = self._check(X)
        w1, w2 = self.weights_
        b1, b2 = self.biases_
        return softmax(np.tanh(values @ w1 + b1) @ w2 + b2)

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
