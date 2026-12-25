import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.generators.state_machine import generate_register_machine  # noqa: E402
from memledger.events import EventLog  # noqa: E402
from memledger.ledger import TokenLedger  # noqa: E402
from memledger.router import (  # noqa: E402
    FEATURE_NAMES,
    SOURCES,
    LearnedRouter,
    LinearSoftmaxRouter,
    oracle_source,
    query_features,
)
from memledger.sketch import SummarySketch  # noqa: E402


class TestFeatureRouter(unittest.TestCase):
    def setUp(self):
        self.ledger = TokenLedger()
        self.ledger.add(
            "Keeper rotates encryption keys.",
            identifiers=["svc-keeper"],
            value="Keeper",
        )
        self.ledger.add(
            "Invoices are sent every Monday by the billing team.",
            identifiers=["svc-billing"],
            value="Monday",
        )
        self.sketch = SummarySketch.from_ledger(self.ledger, level_sizes=(), dim=16)
        sample = generate_register_machine(seed=1, n_events=8, n_registers=2)
        self.event_log = EventLog.from_register_machine(sample)
        self.router = LearnedRouter(
            ledger=self.ledger,
            sketch=self.sketch,
            event_log=self.event_log,
            uncertainty=0.2,
        )

    def test_features_are_fixed_length(self):
        feats = query_features(
            "What is the final value of r0?", self.ledger, self.sketch, self.event_log
        )
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        self.assertEqual(query_features("svc-keeper?")[1:3], (1.0, 0.0))

    def test_oracle_label_priority(self):
        self.assertEqual(
            oracle_source("What is svc-keeper?", self.ledger, self.sketch, self.event_log),
            "ledger",
        )
        self.assertEqual(
            oracle_source("What is the final value of r0?", self.ledger, self.sketch, self.event_log),
            "state",
        )
        self.assertEqual(
            oracle_source("billing invoices Monday", self.ledger, self.sketch, self.event_log),
            "sketch",
        )
        self.assertEqual(
            oracle_source("unrelated words only", self.ledger, self.sketch, self.event_log),
            "sparse_kv",
        )
        self.assertEqual(oracle_source(""), "fallback")

    def test_train_policy_and_route_all_sources(self):
        queries = [
            "What is svc-keeper?",
            "Show svc-billing again",
            "What is the final value of r0?",
            "current register state after events",
            "billing invoices Monday",
            "encryption keys keeper",
            "unrelated purple elephant",
            "",
        ]
        self.router.fit(queries, epochs=400, lr=0.5)
        self.assertEqual(self.router.route("What is svc-keeper?").source, "ledger")
        self.assertEqual(self.router.route("What is the final value of r0?").source, "state")
        self.assertEqual(self.router.route("billing invoices Monday").source, "sketch")
        self.assertEqual(self.router.route("purple elephant").source, "sparse_kv")
        self.assertEqual(self.router.route("").source, "fallback")

    def test_unavailable_source_cascades_to_fallback(self):
        policy = LinearSoftmaxRouter()
        policy.bias[policy.classes.index("sketch")] = 100.0
        router = LearnedRouter(
            policy, ledger=self.ledger, sketch=None, uncertainty=0.1
        )
        route = router.route("svc-keeper")
        self.assertEqual(route.source, "fallback")
        self.assertEqual(route.identifier, "svc-keeper")
        self.assertEqual(route.reason, "uncertain-fallback")

    def test_uncertainty_triggers_fallback(self):
        with self.assertRaises(ValueError):
            LearnedRouter(uncertainty=1.1)
        router = LearnedRouter(ledger=self.ledger, uncertainty=0.99)
        route = router.route("svc-keeper?")
        self.assertEqual(route.source, "fallback")
        self.assertEqual(route.identifier, "svc-keeper")
        self.assertEqual(route.reason, "uncertain-fallback")

    def test_policy_serialization_and_validation(self):
        policy = LinearSoftmaxRouter(classes=("ledger", "state"), n_features=2)
        policy.fit([[1.0, 0.0], [0.0, 1.0]], ["ledger", "state"], epochs=50)
        restored = LinearSoftmaxRouter.from_dict(policy.to_dict())
        self.assertEqual(restored.classes, policy.classes)
        self.assertEqual(
            restored.predict_proba([1.0, 0.0]), policy.predict_proba([1.0, 0.0])
        )
        with self.assertRaises(ValueError):
            LinearSoftmaxRouter(classes=())
        with self.assertRaises(ValueError):
            policy.fit([[1.0]], ["nope"])
        with self.assertRaises(ValueError):
            policy.fit([[1.0, 2.0, 3.0]], ["ledger"])
        with self.assertRaises(ValueError):
            policy.fit([], [])
        with self.assertRaises(ValueError):
            policy.fit([[1.0, 2.0]], ["ledger"], lr=0.0)


if __name__ == "__main__":
    unittest.main()
