"""Checks on exact fits, gradient updates, votes and classifier behavior."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.linear_model import LinearRegression as ReferenceOLS
from sklearn.neighbors import KNeighborsClassifier as ReferenceKNN

from fieldnotes._base import softmax
from fieldnotes.linear_models import LinearRegression, LogisticRegression
from fieldnotes.neighbors import KNeighborsClassifier
from fieldnotes.neural_networks import MLPClassifier


class SupervisedTests(unittest.TestCase):
    def test_least_squares(self):
        X = [[0], [1], [3]]
        model = LinearRegression().fit(X, [5, 3, -1])
        assert_allclose(model.coef_, [-2])
        self.assertAlmostEqual(model.intercept_, 5)
        assert_allclose(model.predict([[7]]), [-9])

    def test_rank_deficient_reference(self):
        X = [[0, 0], [1, 2], [2, 4], [1, 2]]
        y = [1, 4, 5, 2]
        reference = ReferenceOLS().fit(X, y)
        model = LinearRegression().fit(X, y)
        assert_allclose(model.coef_, reference.coef_)
        assert_allclose(model.predict(X), reference.predict(X))

    def test_softmax_stability_and_first_gradient(self):
        assert_allclose(softmax(np.array([[10000., 10000.]])), [[0.5, 0.5]])
        model = LogisticRegression(learning_rate=1, max_iter=1).fit([[-1], [1]], ["a", "z"])
        assert_allclose(model.coef_, [[-0.5, 0.5]])
        assert_allclose(model.intercept_, [0, 0])
        assert_array_equal(model.predict([[-2], [2]]), ["a", "z"])

    def test_backprop_learns_xor(self):
        X = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
        y = ["no", "yes", "yes", "no"]
        model = MLPClassifier(hidden_units=6, max_iter=800, random_state=9).fit(X, y)
        assert_array_equal(model.predict(X), y)
        self.assertGreater(model.predict_proba(X).max(axis=1).min(), 0.9)
        before = model.predict_proba(X)
        assert_allclose(model.fit(X, y).predict_proba(X), before)

    def test_multiclass_probabilities(self):
        for model in (LogisticRegression(), MLPClassifier()):
            with self.subTest(model=type(model).__name__):
                X = [[2, 0], [0, 2], [-2, -2]]
                y = ["red", "green", "blue"]
                p = model.fit(X, y).predict_proba(X)
                self.assertEqual(p.shape, (3, 3))
                assert_allclose(p.sum(axis=1), 1)
                assert_array_equal(model.predict(X), y)

    def test_neighbor_reference_ties_and_ownership(self):
        X = np.array([[0.], [2.], [3.], [10.]])
        y = ["b", "a", "a", "b"]
        model = KNeighborsClassifier(3).fit(X, y)
        queries = [[1.2], [2.1], [9.9]]
        reference = ReferenceKNN(3).fit(X, y)
        assert_array_equal(model.predict(queries), reference.predict(queries))
        tied = KNeighborsClassifier(1).fit(X, y)
        X[0] = 100
        assert_array_equal(tied.predict([[1]]), ["b"])
        assert_array_equal(KNeighborsClassifier(2).fit([[0], [2]], ["b", "a"]).predict([[1]]), ["a"])

    def test_mixed_labels_are_rejected_before_they_become_strings(self):
        X = [[0], [1], [2]]
        for model in (LogisticRegression(), KNeighborsClassifier(1)):
            for invalid in (np.nan, np.inf, -np.inf, 7, None):
                with self.subTest(model=type(model).__name__, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, "y"):
                        model.fit(X, ["red", invalid, "blue"])

    def test_literal_nan_is_a_valid_text_label(self):
        X = [[0], [1], [2]]
        for labels in (["nan", "red", "blue"], np.array(["nan", "red", "blue"])):
            model = KNeighborsClassifier(1).fit(X, labels)
            assert_array_equal(model.predict(X), labels)

    def test_bad_inputs_and_unfitted(self):
        for model in (LinearRegression(), LogisticRegression(), MLPClassifier(), KNeighborsClassifier(1)):
            with self.subTest(model=type(model).__name__):
                with self.assertRaisesRegex(RuntimeError, "fit"):
                    model.predict([[1]])
                for bad in ([[np.nan]], [1, 2], [[]], [["1"]]):
                    with self.assertRaises(ValueError):
                        model.fit(bad, [0])
                with self.assertRaisesRegex(ValueError, "y"):
                    model.fit([[1], [2]], [1])
                model.fit([[0], [1]], [0, 1])
                with self.assertRaisesRegex(ValueError, "features"):
                    model.predict([[1, 2]])
        for model in (LogisticRegression(), MLPClassifier()):
            with self.assertRaisesRegex(ValueError, "classes"):
                model.fit([[0], [1]], [1, 1])
        with self.assertRaisesRegex(ValueError, "n_neighbors"):
            KNeighborsClassifier(3).fit([[1]], [1])
        with self.assertRaises(ValueError):
            MLPClassifier(random_state=-1)
        with self.assertRaises(ValueError):
            LogisticRegression(learning_rate=np.inf)
