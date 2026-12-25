import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.ledger import TokenLedger  # noqa: E402
from memledger.router import extract_identifiers, route_query  # noqa: E402


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.ledger = TokenLedger()
        self.ledger.add("a", identifiers=["svc-c2094c"], value="tok-0a")
        self.ledger.add("b", identifiers=["svc-bbb222"], value="tok-1b")

    def test_extract_identifiers(self):
        self.assertEqual(
            extract_identifiers("What is the access token for svc-c2094c?"),
            ["svc-c2094c"],
        )
        self.assertEqual(extract_identifiers("svc-a-1 svc-a-1"), ["svc-a-1"])

    def test_routes_to_ledger_on_hit(self):
        route = route_query("What is the access token for svc-c2094c?", self.ledger)
        self.assertEqual(route.source, "ledger")
        self.assertEqual(route.identifier, "svc-c2094c")

    def test_normalized_hit(self):
        route = route_query("SVC-C2094C?", self.ledger)
        self.assertEqual(route.source, "ledger")

    def test_routes_to_lm_on_miss(self):
        self.assertEqual(route_query("svc-ffffff?", self.ledger).source, "lm")
        self.assertEqual(route_query("what happened in the story?", self.ledger).source, "lm")
        self.assertEqual(route_query("", self.ledger).source, "lm")

    def test_first_stored_identifier_wins(self):
        route = route_query("compare svc-ffffff and svc-bbb222", self.ledger)
        self.assertEqual(route.source, "ledger")
        self.assertEqual(route.identifier, "svc-bbb222")


if __name__ == "__main__":
    unittest.main()
