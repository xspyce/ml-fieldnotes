"""Geometric invariants and trusted reference partitions."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.metrics import adjusted_rand_score

from fieldnotes.clustering import DBSCAN, KMeans
from fieldnotes.decomposition import PCA


class GeometryTests(unittest.TestCase):
    def test_known_principal_axis(self):
        X = [[8, 1], [10, 1], [12, 1]]
        model = PCA(1).fit(X)
        assert_allclose(model.components_, [[1, 0]])
        assert_allclose(model.explained_variance_, [4])
        assert_allclose(model.transform([[13, 7]]), [[3]])
        assert_allclose(PCA(1).fit([[1], [1]]).explained_variance_ratio_, [0])

    def test_projection_reference_ignores_axis_sign(self):
        X = np.random.default_rng(0).normal(size=(14, 4))
        a, b = PCA(2).fit(X), ReferencePCA(2).fit(X)
        assert_allclose(a.components_.T @ a.components_, b.components_.T @ b.components_)
        assert_allclose(a.explained_variance_ratio_, b.explained_variance_ratio_)

    def test_centroids_inertia_and_repeatability(self):
        X = [[0], [0], [3], [9], [11]]
        model = KMeans(2, random_state=17).fit(X)
        assert_allclose(np.sort(model.cluster_centers_.ravel()), [1, 10])
        self.assertAlmostEqual(model.inertia_, 8.)
        assert_array_equal(model.predict(X), model.labels_)
        original = model.labels_.copy()
        assert_array_equal(model.fit(X).labels_, original)

    def test_kmeans_iteration_cap_keeps_inference_consistent(self):
        X = np.arange(20).reshape(-1, 1)
        model = KMeans(4, n_init=1, max_iter=1).fit(X)
        assert_array_equal(model.labels_, model.predict(X))
        self.assertAlmostEqual(model.inertia_, np.sum((X-model.cluster_centers_[model.labels_])**2))

    def test_density_border_chain_and_noise(self):
        X = np.array([[0], [1], [2], [3], [10], [11], [12], [30]])
        model = DBSCAN(eps=1, min_samples=3).fit(X)
        assert_array_equal(model.labels_, [0, 0, 0, 0, 1, 1, 1, -1])
        assert_array_equal(model.core_sample_indices_, [1, 2, 5])
        reference = ReferenceDBSCAN(eps=1, min_samples=3).fit_predict(X)
        self.assertEqual(adjusted_rand_score(reference, model.labels_), 1)
        assert_array_equal(DBSCAN(min_samples=9).fit(X).labels_, np.full(len(X), -1))

    def test_invalid_inputs_and_unfitted(self):
        for model in (PCA(1), DBSCAN(), KMeans(1)):
            with self.assertRaises(ValueError):
                model.fit([[np.inf]])
        with self.assertRaises(RuntimeError):
            PCA().transform([[1]])
        with self.assertRaises(RuntimeError):
            KMeans().predict([[1]])
        with self.assertRaises(ValueError):
            PCA(1).fit([[1]])
        with self.assertRaises(ValueError):
            KMeans(2).fit([[1], [1]])
        with self.assertRaises(ValueError):
            DBSCAN(eps=0)
        with self.assertRaises(ValueError):
            PCA(1).fit([[0], [1]]).transform([[1, 2]])
