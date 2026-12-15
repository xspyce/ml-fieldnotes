"""Verify CART objectives, voting, residual fitting and boundary conditions."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.tree import DecisionTreeRegressor as ReferenceTree

from fieldnotes.ensembles import GradientBoostingRegressor, RandomForestClassifier
from fieldnotes.trees import DecisionTreeClassifier, DecisionTreeRegressor


class TreeTests(unittest.TestCase):
    def test_classification_split_and_terminal_leaves(self):
        X = [[0], [1], [2], [3]]
        y = ["b", "b", "a", "a"]
        tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
        self.assertEqual(tree.root_.threshold, 1.5)
        assert_array_equal(tree.predict([[1.5], [1.6]]), ["b", "a"])
        for tree in (DecisionTreeClassifier(max_depth=0), DecisionTreeClassifier(min_samples_leaf=3)):
            assert_array_equal(tree.fit(X, y).predict(X), ["a"]*4)

    def test_squared_error_reference(self):
        X = [[0], [0], [1], [2], [4], [5]]
        y = [0., 2., 4., 4., 13., 17.]
        tree = DecisionTreeRegressor(max_depth=2).fit(X, y)
        reference = ReferenceTree(max_depth=2, random_state=0).fit(X, y)
        assert_allclose(tree.predict(X), reference.predict(X))
        self.assertEqual(tree.predict([[0]])[0], 1)

    def test_forest_reproducible_diverse_votes(self):
        rng = np.random.default_rng(43)
        X = rng.normal(size=(50, 4))
        y = np.where(X[:, 0] + X[:, 1] > 0, "warm", "cool")
        model = RandomForestClassifier(n_estimators=11, max_depth=3, random_state=8).fit(X, y)
        votes = np.array([tree.predict(X) for tree in model.estimators_])
        self.assertGreater(len(np.unique(votes, axis=0)), 1)
        expected = model.classes_[(votes.mean(axis=0) > 0.5).astype(int)]
        assert_array_equal(model.predict(X), expected)
        self.assertGreater(np.mean(expected == y), 0.8)
        model.fit(X, y)
        assert_array_equal([tree.predict(X) for tree in model.estimators_], votes)

    def test_boosting_geometric_residual_decay(self):
        X = [[0], [1]]
        model = GradientBoostingRegressor(2, learning_rate=0.5, max_depth=1).fit(X, [0, 8])
        self.assertEqual(model.intercept_, 4)
        assert_allclose(model.estimators_[0].predict(X), [-4, 4])
        assert_allclose(model.estimators_[1].predict(X), [-2, 2])
        assert_allclose(model.predict(X), [1, 7])

    def test_contracts(self):
        for model in (DecisionTreeClassifier(), DecisionTreeRegressor(),
                      RandomForestClassifier(), GradientBoostingRegressor()):
            with self.subTest(model=type(model).__name__):
                with self.assertRaisesRegex(RuntimeError, "fit"):
                    model.predict([[1]])
                with self.assertRaises(ValueError):
                    model.fit([[0], [1]], [0, np.inf])
                self.assertEqual(model.fit([[0], [1]], [0, 1]).predict([[2]]).shape, (1,))
                with self.assertRaises(ValueError):
                    model.predict([[1, 2]])
        with self.assertRaises(ValueError):
            DecisionTreeRegressor(max_features=2).fit([[0], [1]], [0, 1])
        with self.assertRaises(ValueError):
            RandomForestClassifier(n_estimators=True)
        with self.assertRaises(ValueError):
            GradientBoostingRegressor(learning_rate=0)
