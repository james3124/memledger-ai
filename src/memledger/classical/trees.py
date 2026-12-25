"""Decision trees and random forests.

A decision tree repeatedly asks one threshold question, such as
``x[feature] <= threshold``, choosing the split with the largest Gini gain.
A random forest trains many such trees on bootstrap samples (with optional
feature subsampling) and votes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class _Node:
    is_leaf: bool
    value: int
    counts: np.ndarray
    feature: int | None = None
    threshold: float | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None
    impurity_decrease: float = 0.0


def _gini(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    return float(1.0 - np.sum(probs * probs))


class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        seed: int = 0,
    ):
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.seed = int(seed)

    def _feature_subset(self, rng: np.random.Generator) -> np.ndarray:
        if self.max_features is None:
            return np.arange(self.n_features_)
        if isinstance(self.max_features, str):
            if self.max_features != "sqrt":
                raise ValueError("max_features string must be 'sqrt'")
            k = max(1, int(round(float(np.sqrt(self.n_features_)))))
        else:
            k = int(self.max_features)
            if not 1 <= k <= self.n_features_:
                raise ValueError("max_features must be in [1, n_features]")
        return np.sort(rng.choice(self.n_features_, size=k, replace=False))

    def _build(self, X, y, depth, rng) -> _Node:
        counts = np.bincount(y, minlength=len(self.classes_)).astype(np.float64)
        value = int(np.argmax(counts))
        n = len(y)
        impurity = _gini(counts)
        if (
            np.count_nonzero(counts) == 1
            or n < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return _Node(True, value, counts)

        best_gain = 1e-12
        best_feature = None
        best_threshold = None
        for feature in self._feature_subset(rng):
            order = np.argsort(X[:, feature], kind="stable")
            sorted_x = X[order, feature]
            sorted_y = y[order]
            left_counts = np.zeros(len(self.classes_), dtype=np.float64)
            total_counts = counts.copy()
            for idx in range(n - 1):
                left_counts[sorted_y[idx]] += 1.0
                if sorted_x[idx] == sorted_x[idx + 1]:
                    continue
                left_n = idx + 1
                right_n = n - left_n
                if left_n < self.min_samples_leaf or right_n < self.min_samples_leaf:
                    continue
                right_counts = total_counts - left_counts
                weighted = (
                    left_n * _gini(left_counts) + right_n * _gini(right_counts)
                ) / n
                gain = impurity - weighted
                if gain > best_gain:
                    best_gain = float(gain)
                    best_feature = int(feature)
                    best_threshold = float(0.5 * (sorted_x[idx] + sorted_x[idx + 1]))

        if best_feature is None or best_threshold is None:
            return _Node(True, value, counts)

        left_mask = X[:, best_feature] <= best_threshold
        if left_mask.all() or not left_mask.any():
            return _Node(True, value, counts)
        self._importance_raw[best_feature] += best_gain * (n / self.n_samples_total_)
        return _Node(
            is_leaf=False,
            value=value,
            counts=counts,
            feature=best_feature,
            threshold=best_threshold,
            left=self._build(X[left_mask], y[left_mask], depth + 1, rng),
            right=self._build(X[~left_mask], y[~left_mask], depth + 1, rng),
            impurity_decrease=best_gain,
        )

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (samples, features) and y must be (samples,)")
        if X.shape[0] == 0:
            raise ValueError("at least one training sample is required")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("at least two classes are required")
        self.n_features_ = X.shape[1]
        self.n_samples_total_ = X.shape[0]
        self._importance_raw = np.zeros(self.n_features_, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        self.root_ = self._build(X, y_idx.astype(int), 0, rng)
        total = self._importance_raw.sum()
        self.feature_importances_ = (
            self._importance_raw / total if total > 0 else self._importance_raw
        )
        return self

    def _leaf_for(self, x: np.ndarray) -> _Node:
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def _check(self, X):
        if not hasattr(self, "root_"):
            raise RuntimeError("DecisionTreeClassifier is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X must have shape (samples, {self.n_features_})")
        return X

    def predict_proba(self, X):
        X = self._check(X)
        proba = np.zeros((X.shape[0], len(self.classes_)), dtype=np.float64)
        for i, row in enumerate(X):
            leaf = self._leaf_for(row)
            total = leaf.counts.sum()
            proba[i] = leaf.counts / total if total else 1.0 / len(self.classes_)
        return proba

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))


class RandomForestClassifier:
    def __init__(
        self,
        n_estimators: int = 10,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features="sqrt",
        seed: int = 0,
    ):
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.seed = int(seed)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (samples, features) and y must be (samples,)")
        if X.shape[0] == 0:
            raise ValueError("at least one training sample is required")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("at least two classes are required")
        self.n_features_ = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        importances = np.zeros(self.n_features_, dtype=np.float64)
        for _ in range(self.n_estimators):
            boot = rng.integers(0, X.shape[0], size=X.shape[0])
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                seed=int(rng.integers(0, 2**31 - 1)),
            ).fit(X[boot], y_idx[boot])
            self.trees_.append(tree)
            # Align importances in case of any future class-order differences.
            importances += tree.feature_importances_
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        return self

    def predict_proba(self, X):
        if not hasattr(self, "trees_"):
            raise RuntimeError("RandomForestClassifier is not fitted")
        proba = np.zeros((np.asarray(X).shape[0], len(self.classes_)))
        for tree in self.trees_:
            proba += tree.predict_proba(X)
        return proba / len(self.trees_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))
