import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from memledger.classical import (  # noqa: E402
    DecisionTreeClassifier,
    KMeans,
    KNNClassifier,
    LinearSVM,
    RandomForestClassifier,
)


def blob_data(seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(-2.0, 0.4, size=(30, 2))
    x1 = rng.normal(2.0, 0.4, size=(30, 2))
    X = np.vstack([x0, x1])
    y = np.array([0] * 30 + [1] * 30)
    order = rng.permutation(len(y))
    return X[order], y[order]


class TestClassicalML(unittest.TestCase):
    def test_knn_five_closest_vote(self):
        X, y = blob_data()
        model = KNNClassifier(n_neighbors=5).fit(X, y)
        self.assertEqual(model.predict([[-2.2, -1.8], [2.1, 2.2]]).tolist(), [0, 1])
        proba = model.predict_proba([[-2.2, -1.8]])
        self.assertAlmostEqual(float(proba.sum()), 1.0)

    def test_svm_finds_wide_margin(self):
        X, y = blob_data()
        model = LinearSVM(C=1.0, max_iter=100, seed=0).fit(X, y)
        self.assertGreater(model.score(X, y), 0.95)
        self.assertEqual(model.predict([[-3.0, -3.0], [3.0, 3.0]]).tolist(), [0, 1])

    def test_kmeans_finds_unlabeled_groups(self):
        X, y = blob_data()
        model = KMeans(n_clusters=2, seed=0).fit(X)
        # Cluster ids are arbitrary; compare against the hidden labels up to flip.
        acc = max(
            float(np.mean(model.labels_ == y)),
            float(np.mean(model.labels_ == (1 - y))),
        )
        self.assertGreater(acc, 0.95)
        self.assertEqual(model.cluster_centers_.shape, (2, 2))

    def test_decision_tree_one_question_splits(self):
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        model = DecisionTreeClassifier(max_depth=1).fit(X, y)
        self.assertEqual(model.predict([[0.5], [2.5]]).tolist(), [0, 1])
        self.assertEqual(model.root_.feature, 0)
        self.assertAlmostEqual(model.root_.threshold, 1.5)

    def test_random_forest_majority_vote(self):
        X, y = blob_data()
        model = RandomForestClassifier(n_estimators=15, seed=0).fit(X, y)
        self.assertGreater(model.score(X, y), 0.9)
        self.assertEqual(len(model.trees_), 15)
        self.assertAlmostEqual(float(model.feature_importances_.sum()), 1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            KNNClassifier(n_neighbors=0)
        with self.assertRaises(ValueError):
            KMeans(n_clusters=0)
        with self.assertRaises(ValueError):
            LinearSVM(C=0)
        with self.assertRaises(ValueError):
            DecisionTreeClassifier(min_samples_split=1)


if __name__ == "__main__":
    unittest.main()
