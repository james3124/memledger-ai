"""Linear SVM trained with the Pegasos stochastic subgradient method.

For binary problems this directly searches for a wide-margin separating
hyperplane. Multiclass problems use one-vs-rest binary SVMs.
"""

from __future__ import annotations

import numpy as np


class LinearSVM:
    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 200,
        seed: int = 0,
    ):
        if C <= 0:
            raise ValueError("C must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

    def _fit_binary(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator):
        n_samples, n_features = X.shape
        lam = 1.0 / (self.C * max(1, n_samples))
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        step_counter = 0
        for _epoch in range(self.max_iter):
            order = rng.permutation(n_samples)
            for idx in order:
                step_counter += 1
                eta = 1.0 / (lam * step_counter)
                shrink = max(0.0, 1.0 - eta * lam)
                w *= shrink
                margin = float(y[idx] * (float(X[idx] @ w) + b))
                if margin < 1.0:
                    w += eta * float(y[idx]) * X[idx]
                    b += eta * float(y[idx])
        return w, b

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be (samples, features) and y must be (samples,)")
        if X.shape[0] == 0:
            raise ValueError("at least one training sample is required")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("SVM requires at least two classes")
        rng = np.random.default_rng(self.seed)
        self.coef_ = []
        self.intercept_ = []
        for class_idx in range(len(self.classes_)):
            binary_y = np.where(y_idx == class_idx, 1.0, -1.0)
            w, b = self._fit_binary(X, binary_y, rng)
            self.coef_.append(w)
            self.intercept_.append(b)
        self.coef_ = np.array(self.coef_, dtype=np.float64)
        self.intercept_ = np.array(self.intercept_, dtype=np.float64)
        self.n_features_ = X.shape[1]
        return self

    def decision_function(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("LinearSVM is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X must have shape (samples, {self.n_features_})")
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))
