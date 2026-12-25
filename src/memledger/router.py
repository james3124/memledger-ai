"""Query routing over the memory hierarchy.

Two routers are provided:

- ``route_query``: the rule-based v0 path. A query that names a stored
  identifier goes straight to the exact ledger; everything else goes to the LM.
- ``LearnedRouter``: a small trainable policy over query, ledger, sketch, and
  event-state features. It supports the five memory sources (``ledger``,
  ``sketch``, ``state``, ``sparse_kv``, ``fallback``), exposes an uncertainty
  threshold that triggers an exhaustive scan, and falls back when a predicted
  source is unavailable.

Routing quality never lowers exact-recall for classes A/C when the ledger or
event log is lossless and the verifier is decidable: an uncertain route raises
the fallback (latency) rate, not the miss rate.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from .ledger import TokenLedger

IDENTIFIER_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*(?:-[A-Za-z0-9]+)+\b")
STATE_VERB_RE = re.compile(
    r"\b(final|current|state|register|balance|after|result|remaining|"
    r"value of|how much|total)\b",
    re.IGNORECASE,
)
QUESTION_RE = re.compile(r"\?|^(what|which|who|where|when|why|how)\b", re.IGNORECASE)

SOURCES = ("ledger", "sketch", "state", "sparse_kv", "fallback")
FEATURE_NAMES = (
    "bias",
    "has_identifier",
    "ledger_hit",
    "sketch_top_score",
    "has_state_verb",
    "has_question",
    "log_length",
    "log_identifier_count",
)


@dataclass(frozen=True)
class Route:
    source: str  # ledger | sketch | state | sparse_kv | fallback | lm (v0)
    identifier: str | None = None
    confidence: float = 1.0
    reason: str = "rule"


def extract_identifiers(text: str) -> list[str]:
    """Hyphenated identifier-like strings, in order, without duplicates."""
    return list(dict.fromkeys(IDENTIFIER_RE.findall(text)))


def route_query(query: str, ledger: TokenLedger) -> Route:
    """Rule-based router v0: stored identifier -> ledger, else LM."""
    for identifier in extract_identifiers(query):
        if ledger.lookup(identifier):
            return Route("ledger", identifier)
    return Route("lm", reason="rule-fallback")


def query_features(
    query: str,
    ledger: TokenLedger | None = None,
    sketch=None,
    event_log=None,
) -> tuple[float, ...]:
    """Fixed-length featurization shared by training and inference."""
    identifiers = extract_identifiers(query)
    ledger_hit = 0.0
    if ledger is not None:
        ledger_hit = 1.0 if any(ledger.lookup(ident) for ident in identifiers) else 0.0
    sketch_score = 0.0
    if sketch is not None and len(sketch) > 0:
        hits = sketch.search(query, top_k=1)
        if hits:
            sketch_score = max(0.0, min(1.0, float(hits[0].score)))
    state_verb = 1.0 if STATE_VERB_RE.search(query) else 0.0
    question = 1.0 if QUESTION_RE.search(query) else 0.0
    return (
        1.0,
        1.0 if identifiers else 0.0,
        ledger_hit,
        sketch_score,
        state_verb,
        question,
        math.log1p(len(query)) / 10.0,
        math.log1p(len(identifiers)) / 2.0,
    )


def oracle_source(
    query: str,
    ledger: TokenLedger | None = None,
    sketch=None,
    event_log=None,
    *,
    state_available: bool | None = None,
    sketch_threshold: float = 0.25,
) -> str:
    """Heuristic oracle label for training/evaluation of the learned router.

    It reflects the intended priority: exact ledger > exact event state >
    semantic sketch > sparse KV. Empty queries route to fallback.
    """
    if not query.strip():
        return "fallback"
    identifiers = extract_identifiers(query)
    if ledger is not None and any(ledger.lookup(ident) for ident in identifiers):
        return "ledger"
    state_ok = (event_log is not None) if state_available is None else state_available
    if state_ok and STATE_VERB_RE.search(query):
        return "state"
    if sketch is not None and len(sketch) > 0:
        hits = sketch.search(query, top_k=1)
        if hits and hits[0].score >= sketch_threshold:
            return "sketch"
    return "sparse_kv"


class LinearSoftmaxRouter:
    """Multiclass linear policy trained by deterministic full-batch SGD."""

    def __init__(
        self,
        classes: Sequence[str] = SOURCES,
        n_features: int = len(FEATURE_NAMES),
    ):
        if not classes:
            raise ValueError("classes must not be empty")
        if n_features < 1:
            raise ValueError("n_features must be positive")
        self.classes = tuple(classes)
        self.n_features = int(n_features)
        self.weights = [[0.0] * self.n_features for _ in self.classes]
        self.bias = [0.0] * len(self.classes)

    def _logits(self, features: Sequence[float]) -> list[float]:
        if len(features) != self.n_features:
            raise ValueError(
                f"expected {self.n_features} features, got {len(features)}"
            )
        return [
            bias + sum(w * x for w, x in zip(row, features))
            for row, bias in zip(self.weights, self.bias)
        ]

    def predict_proba(self, features: Sequence[float]) -> dict[str, float]:
        logits = self._logits(features)
        top = max(logits)
        exps = [math.exp(value - top) for value in logits]
        total = sum(exps)
        return {label: value / total for label, value in zip(self.classes, exps)}

    def predict(self, features: Sequence[float]) -> tuple[str, float]:
        probs = self.predict_proba(features)
        label = max(self.classes, key=lambda name: probs[name])
        return label, probs[label]

    def fit(
        self,
        features: Sequence[Sequence[float]],
        labels: Sequence[str],
        *,
        epochs: int = 200,
        lr: float = 0.5,
        l2: float = 1e-4,
    ) -> "LinearSoftmaxRouter":
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same length")
        if not features:
            raise ValueError("at least one training example is required")
        if epochs < 1 or lr <= 0 or l2 < 0:
            raise ValueError("invalid training hyperparameters")
        class_index = {label: i for i, label in enumerate(self.classes)}
        encoded: list[tuple[tuple[float, ...], int]] = []
        for x, label in zip(features, labels):
            if label not in class_index:
                raise ValueError(f"unknown label {label!r}")
            xs = tuple(float(v) for v in x)
            if len(xs) != self.n_features:
                raise ValueError("feature vector has the wrong length")
            encoded.append((xs, class_index[label]))

        n = len(encoded)
        for _ in range(epochs):
            grad_w = [[0.0] * self.n_features for _ in self.classes]
            grad_b = [0.0] * len(self.classes)
            for xs, target in encoded:
                probs = self.predict_proba(xs)
                for c, label in enumerate(self.classes):
                    error = probs[label] - (1.0 if c == target else 0.0)
                    grad_b[c] += error
                    for j in range(self.n_features):
                        grad_w[c][j] += error * xs[j]
            for c in range(len(self.classes)):
                self.bias[c] -= lr * grad_b[c] / n
                for j in range(self.n_features):
                    self.weights[c][j] -= lr * (
                        grad_w[c][j] / n + l2 * self.weights[c][j]
                    )
        return self

    def to_dict(self) -> dict:
        return {
            "classes": list(self.classes),
            "n_features": self.n_features,
            "weights": [list(row) for row in self.weights],
            "bias": list(self.bias),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LinearSoftmaxRouter":
        router = cls(data["classes"], data["n_features"])
        router.weights = [list(map(float, row)) for row in data["weights"]]
        router.bias = list(map(float, data["bias"]))
        return router


class LearnedRouter:
    """Feature-based router with uncertainty fallback and source availability."""

    def __init__(
        self,
        policy: LinearSoftmaxRouter | None = None,
        *,
        ledger: TokenLedger | None = None,
        sketch=None,
        event_log=None,
        uncertainty: float = 0.5,
        sketch_threshold: float = 0.25,
    ):
        if not 0.0 <= uncertainty <= 1.0:
            raise ValueError("uncertainty must be in [0, 1]")
        self.policy = policy or LinearSoftmaxRouter()
        self.ledger = ledger
        self.sketch = sketch
        self.event_log = event_log
        self.uncertainty = float(uncertainty)
        self.sketch_threshold = float(sketch_threshold)

    def features(self, query: str) -> tuple[float, ...]:
        return query_features(query, self.ledger, self.sketch, self.event_log)

    def oracle_label(self, query: str) -> str:
        return oracle_source(
            query,
            self.ledger,
            self.sketch,
            self.event_log,
            sketch_threshold=self.sketch_threshold,
        )

    def fit(self, queries: Iterable[str], labels: Iterable[str] | None = None, **kwargs):
        queries = list(queries)
        if labels is None:
            labels = [self.oracle_label(query) for query in queries]
        else:
            labels = list(labels)
        self.policy.fit([self.features(q) for q in queries], labels, **kwargs)
        return self

    def _ledger_identifier(self, query: str) -> str | None:
        if self.ledger is None:
            return None
        for identifier in extract_identifiers(query):
            if self.ledger.lookup(identifier):
                return identifier
        return None

    def _resolve(self, label: str, query: str, prob: float) -> Route | None:
        if label == "ledger":
            identifier = self._ledger_identifier(query)
            if identifier is None:
                return None
            return Route("ledger", identifier, prob, "learned")
        if label == "sketch":
            if self.sketch is None or len(self.sketch) == 0:
                return None
            hits = self.sketch.search(query, top_k=1)
            if not hits or hits[0].score < self.sketch_threshold:
                return None
            return Route("sketch", None, prob, "learned")
        if label == "state":
            if self.event_log is None:
                return None
            return Route("state", None, prob, "learned")
        if label == "sparse_kv":
            return Route("sparse_kv", None, prob, "learned")
        if label == "fallback":
            return Route(
                "fallback",
                self._ledger_identifier(query),
                prob,
                "learned",
            )
        return None

    def route(self, query: str) -> Route:
        probs = self.policy.predict_proba(self.features(query))
        ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
        for label, prob in ranked:
            if prob < self.uncertainty:
                break
            resolved = self._resolve(label, query, prob)
            if resolved is not None:
                return resolved
        # Uncertainty (or predicted source unavailable): exhaustive exact scan
        # if a stored identifier exists, otherwise the fallback/LM path.
        identifier = self._ledger_identifier(query)
        confidence = ranked[0][1] if ranked else 0.0
        if identifier is not None:
            return Route("fallback", identifier, confidence, "uncertain-fallback")
        return Route("fallback", None, confidence, "uncertain-fallback")
