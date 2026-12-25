"""K-means clustering: assign points to the nearest center, then move each
center to the mean of its assigned points, until the assignment stabilizes."""

from __future__ import annotations

import numpy as np


class KMeans:
    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 100,
        tol: float = 1e-6,
        seed: int = 0,
    ):
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.seed = int(seed)

    def _init_centers(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        centers = [X[int(rng.integers(X.shape[0]))]]
        closest_sq = np.sum((X - centers[0]) ** 2, axis=1)
        for _ in range(1, self.n_clusters):
            total = float(closest_sq.sum())
            if total <= 0:
                centers.append(X[int(rng.integers(X.shape[0]))])
            else:
                probs = closest_sq / total
                centers.append(X[int(rng.choice(X.shape[0], p=probs))])
            dist_sq = np.sum((X - centers[-1]) ** 2, axis=1)
            closest_sq = np.minimum(closest_sq, dist_sq)
        return np.array(centers, dtype=np.float64)

    @staticmethod
    def _assign(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        diff = X[:, None, :] - centers[None, :, :]
        return np.argmin(np.sum(diff * diff, axis=2), axis=1)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty (samples, features) array")
        if self.n_clusters > X.shape[0]:
            raise ValueError("n_clusters cannot exceed the number of samples")

        rng = np.random.default_rng(self.seed)
        centers = self._init_centers(X, rng)
        labels = np.full(X.shape[0], -1, dtype=int)

        for iteration in range(1, self.max_iter + 1):
            new_labels = self._assign(X, centers)
            new_centers = centers.copy()
            for cluster in range(self.n_clusters):
                members = X[new_labels == cluster]
                if len(members):
                    new_centers[cluster] = members.mean(axis=0)
                else:
                    distances = np.min(
                        np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2),
                        axis=1,
                    )
                    new_centers[cluster] = X[int(np.argmax(distances))]

            shift = float(np.max(np.abs(new_centers - centers))) if centers.size else 0.0
            centers = new_centers
            converged = np.array_equal(new_labels, labels) or shift < self.tol
            labels = new_labels
            self.n_iter_ = iteration
            if converged:
                break

        self.cluster_centers_ = centers
        self.labels_ = labels
        diffs = X - centers[labels]
        self.inertia_ = float(np.sum(diffs * diffs))
        return self

    def predict(self, X):
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("KMeans is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("X has the wrong feature dimension")
        return self._assign(X, self.cluster_centers_)

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_
