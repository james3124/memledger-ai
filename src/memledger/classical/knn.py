"""k-nearest neighbors: the closest training points vote."""

from __future__ import annotations

import numpy as np


class KNNClassifier:
    def __init__(self, n_neighbors: int = 5, weights: str = "uniform"):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (samples, features) and y must be (samples,)")
        if X.shape[0] == 0:
            raise ValueError("at least one training sample is required")
        if self.n_neighbors > X.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of samples")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self._X = X
        self._y_idx = y_idx
        self.n_features_ = X.shape[1]
        return self

    def _check(self, X):
        if not hasattr(self, "_X"):
            raise RuntimeError("KNNClassifier is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X must have shape (samples, {self.n_features_})")
        return X

    def _neighbors(self, X):
        X = self._check(X)
        all_indices = []
        all_distances = []
        for start in range(0, X.shape[0], 256):
            chunk = X[start : start + 256]
            diff = chunk[:, None, :] - self._X[None, :, :]
            distances = np.sqrt(np.sum(diff * diff, axis=2))
            indices = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
            all_indices.append(indices)
            all_distances.append(
                np.take_along_axis(distances, indices, axis=1)
            )
        return np.vstack(all_indices), np.vstack(all_distances)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        indices, distances = self._neighbors(X)
        neighbor_labels = self._y_idx[indices]
        proba = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
        for row in range(X.shape[0]):
            if self.weights == "distance":
                weights = 1.0 / (distances[row] + 1e-12)
            else:
                weights = np.ones(self.n_neighbors, dtype=np.float64)
            for label_idx, weight in zip(neighbor_labels[row], weights):
                proba[row, label_idx] += float(weight)
            total = proba[row].sum()
            if total > 0:
                proba[row] /= total
        return proba

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
