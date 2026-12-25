import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.eval.closure import measure_closure  # noqa: E402


class TestMeasureClosure(unittest.TestCase):
    def test_all_fast_correct(self):
        report = measure_closure(["a", "b"], ["a", "b"])
        self.assertEqual(report.fast_recall, 1.0)
        self.assertEqual(report.fallback_rate, 0.0)
        self.assertEqual(report.predicted_recall, 1.0)
        self.assertEqual(report.empirical_recall, 1.0)

    def test_all_fast_wrong_fallback_recovers(self):
        report = measure_closure(["x", "y"], ["a", "b"])
        self.assertEqual(report.fast_recall, 0.0)
        self.assertEqual(report.false_accept_rate, 0.0)
        self.assertEqual(report.fallback_rate, 1.0)
        self.assertEqual(report.scan_rate, 1.0)
        self.assertEqual(report.predicted_recall, 1.0)
        self.assertEqual(report.empirical_recall, 1.0)

    def test_half_fast_correct(self):
        report = measure_closure(["a", "y"], ["a", "b"])
        self.assertAlmostEqual(report.fast_recall, 0.5)
        self.assertAlmostEqual(report.fallback_rate, 0.5)
        self.assertEqual(report.predicted_recall, 1.0)
        self.assertEqual(report.empirical_recall, 1.0)

    def test_unsound_verifier_breaks_the_guarantee(self):
        report = measure_closure(["x", "y"], ["a", "b"], verifier=lambda ans, tgt: True)
        self.assertEqual(report.false_accept_rate, 1.0)
        self.assertEqual(report.empirical_recall, 0.0)
        self.assertEqual(report.predicted_recall, 0.0)

    def test_missing_evidence_lowers_store(self):
        report = measure_closure(["a", "x"], ["a", None])
        self.assertAlmostEqual(report.store, 0.5)
        self.assertAlmostEqual(report.empirical_recall, 0.5)
        self.assertAlmostEqual(report.predicted_recall, 0.5)

    def test_scan_failure(self):
        report = measure_closure(["x", "x"], ["a", "b"], scan=lambda i: i == 0)
        self.assertAlmostEqual(report.scan_rate, 0.5)
        self.assertAlmostEqual(report.empirical_recall, 0.5)
        self.assertAlmostEqual(report.predicted_recall, 0.5)

    def test_false_reject_only_costs_latency(self):
        report = measure_closure(["a"], ["a"], verifier=lambda ans, tgt: False)
        self.assertEqual(report.false_reject_rate, 1.0)
        self.assertEqual(report.empirical_recall, 1.0)
        self.assertEqual(report.predicted_recall, 1.0)

    def test_length_validation(self):
        with self.assertRaises(ValueError):
            measure_closure(["a"], [])


if __name__ == "__main__":
    unittest.main()
