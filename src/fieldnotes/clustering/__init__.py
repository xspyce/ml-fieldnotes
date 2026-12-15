"""Centroid partitioning and density-connected clustering in Euclidean space."""

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from .._base import Estimator, Matrix, integer, matrix, positive


def _distances(values: Matrix, centers: Matrix) -> Matrix:
    """Return squared distances, with one column per center."""
    return np.column_stack([np.sum((values - center)**2, axis=1) for center in centers])


class KMeans(Estimator):
    """Minimize within-cluster squared distance by restarted Lloyd iterations.

    Parameters
    ----------
    n_clusters : int
        Number of centroids. At least this many distinct training rows are required.
    n_init : int
        Number of independent k-means++ starts. Keep the lowest final inertia.
    max_iter : int
        Maximum assignment and centroid updates per start.
    random_state : int
        Nonnegative seed for reproducible restarts.

    Attributes
    ----------
    cluster_centers_, labels_ : ndarray
        Final centroids and nearest-center assignments in the winning restart.
    inertia_ : float
        Sum of squared distances to the assigned centers.
    """

    def __init__(self, n_clusters: int = 3, n_init: int = 8, max_iter: int = 100,
                 random_state: int = 0) -> None:
        self.n_clusters = integer(n_clusters, "n_clusters")
        self.n_init = integer(n_init, "n_init")
        self.max_iter = integer(max_iter, "max_iter")
        self.random_state = integer(random_state, "random_state", 0)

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
        if len(np.unique(values, axis=0)) < self.n_clusters:
            raise ValueError("n_clusters exceeds the number of distinct samples")
        rng = np.random.default_rng(self.random_state)
        best = np.inf
        for _ in range(self.n_init):
            centers = [values[rng.integers(len(values))]]
            nearest = np.sum((values - centers[0])**2, axis=1)
            while len(centers) < self.n_clusters:
                total = nearest.sum()
                if not np.isfinite(total) or total == 0:
                    raise ValueError("rescale X so squared distances can be represented")
                index = rng.choice(len(values), p=nearest / total)
                centers.append(values[index])
                nearest = np.minimum(nearest, np.sum((values - values[index])**2, axis=1))
            current = np.array(centers)
            for _ in range(self.max_iter):
                distances = _distances(values, current)
                labels = distances.argmin(axis=1)
                counts = np.bincount(labels, minlength=self.n_clusters)
                residual = distances[np.arange(len(values)), labels]
                # Give an empty center the worst represented row from a nonsingleton group.
                for empty in np.flatnonzero(counts == 0):
                    donor = np.argmax(np.where(counts[labels] > 1, residual, -1.0))
                    counts[labels[donor]] -= 1
                    labels[donor] = empty
                    counts[empty] += 1
                updated = np.array([
                    values[labels == k].mean(axis=0) for k in range(self.n_clusters)
                ])
                if np.array_equal(current, updated):
                    break
                current = updated
            distances = _distances(values, current)
            labels = distances.argmin(axis=1)
            inertia = float(distances[np.arange(len(values)), labels].sum())
            if not np.isfinite(inertia):
                raise ValueError("rescale X so the sum of squared distances is finite")
            if inertia < best:
                best, best_centers, best_labels = inertia, current, labels
        self.inertia_, self.cluster_centers_, self.labels_ = best, best_centers, best_labels
        self.n_features_in_ = values.shape[1]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Assign queries to the closest fitted center.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Query coordinates.

        Returns
        -------
        ndarray of shape (n_samples,)
            Zero-based center indices. Ties favor the first center.
        """
        return _distances(self._check(X), self.cluster_centers_).argmin(axis=1)


class DBSCAN(Estimator):
    """Expand density-connected Euclidean neighborhoods from core samples.

    Parameters
    ----------
    eps : float
        Inclusive radius of a neighborhood in input-coordinate units.
    min_samples : int
        Minimum neighborhood size for a core point, including the point itself.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster indices in discovery order. Noise receives -1. Border points
        reachable from multiple clusters stay with the first cluster discovered.
    core_sample_indices_ : ndarray
        Training row indices that meet the core density threshold.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5) -> None:
        self.eps = positive(eps, "eps")
        self.min_samples = integer(min_samples, "min_samples")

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
        neighbors = [np.flatnonzero(np.linalg.norm(values - row, axis=1) <= self.eps)
                     for row in values]
        core = np.array([len(indices) >= self.min_samples for indices in neighbors])
        labels = np.full(len(values), -1)
        cluster = 0
        for seed in np.flatnonzero(core):
            if labels[seed] != -1:
                continue
            labels[seed] = cluster
            queue = deque([seed])
            while queue:
                point = queue.popleft()
                candidates = neighbors[point]
                new = candidates[labels[candidates] == -1]
                labels[new] = cluster
                queue.extend(new[core[new]])
            cluster += 1
        self.labels_, self.core_sample_indices_ = labels, np.flatnonzero(core)
        self.n_features_in_ = values.shape[1]
        return self
