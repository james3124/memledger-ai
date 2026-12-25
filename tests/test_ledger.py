import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memledger.data.tokenizer import ByteTokenizer  # noqa: E402
from memledger.eval.efficiency import ModelSpec  # noqa: E402
from memledger.ledger import TokenLedger, answer_exact, normalize_identifier  # noqa: E402


class TestTokenLedger(unittest.TestCase):
    def test_lookup_exact_and_normalized(self):
        ledger = TokenLedger()
        span_id = ledger.add("The access token for svc-abc is tok-123.", identifiers=["svc-abc"])
        self.assertEqual(ledger.lookup("svc-abc")[0].span_id, span_id)
        self.assertEqual(ledger.lookup("  SVC-ABC ")[0].span_id, span_id)
        self.assertEqual(ledger.lookup("svc-abc", normalize=False)[0].span_id, span_id)
        self.assertEqual(ledger.lookup("unknown"), [])

    def test_case_sensitive_lookup(self):
        ledger = TokenLedger()
        ledger.add("key A", identifiers=["Key-1"])
        self.assertEqual(ledger.lookup("Key-1", normalize=False), [ledger.get(0)])
        self.assertEqual(ledger.lookup("key-1", normalize=False), [])

    def test_multiple_spans_per_identifier(self):
        ledger = TokenLedger()
        a = ledger.add("first", identifiers=["dup"])
        b = ledger.add("second", identifiers=["dup"])
        self.assertEqual([span.span_id for span in ledger.lookup("dup")], [a, b])

    def test_tokenizer_is_used(self):
        ledger = TokenLedger(tokenizer=ByteTokenizer().encode)
        span_id = ledger.add("hello", identifiers=["x"])
        self.assertEqual(ledger.get(span_id).tokens, tuple("hello".encode()))

    def test_explicit_tokens(self):
        ledger = TokenLedger()
        span_id = ledger.add("hello", tokens=[1, 2, 3])
        self.assertEqual(ledger.get(span_id).tokens, (1, 2, 3))

    def test_get_missing_raises(self):
        with self.assertRaises(KeyError):
            TokenLedger().get(99)

    def test_nbytes_with_values(self):
        ledger = TokenLedger()
        ledger.add("x", identifiers=["a"], value="v")
        self.assertGreater(ledger.nbytes, 0)

    def test_ledger_is_far_smaller_than_kv(self):
        ledger = TokenLedger()
        text = "the quick brown fox jumps over the lazy dog " * 100
        for i in range(100):
            ledger.add(f"{text}{i}", identifiers=[f"id-{i}"])

        tokens = ledger.n_tokens
        spec = ModelSpec("50m", n_layers=12, n_kv_heads=2, head_dim=64)
        kv_bytes = spec.kv_bytes(tokens)
        self.assertLess(ledger.nbytes, kv_bytes / 100)

    def test_normalize_identifier(self):
        self.assertEqual(normalize_identifier("  A  B\tC "), "a b c")


class TestExactAnswer(unittest.TestCase):
    def test_verbatim(self):
        ledger = TokenLedger()
        ledger.add(
            "the token for svc-abc is Tok-AbC-123",
            identifiers=["svc-abc"],
            value="Tok-AbC-123",
            source="doc:1",
        )
        answer = answer_exact(ledger, "  SVC-ABC ")
        self.assertEqual(answer.value, "Tok-AbC-123")
        self.assertEqual(answer.span_id, 0)
        self.assertEqual(answer.source, "doc:1")

    def test_unknown_returns_none(self):
        self.assertIsNone(answer_exact(TokenLedger(), "x"))

    def test_ignores_spans_without_value(self):
        ledger = TokenLedger()
        ledger.add("no value here", identifiers=["x"])
        self.assertIsNone(answer_exact(ledger, "x"))

    def test_prefers_latest_value(self):
        ledger = TokenLedger()
        ledger.add("old", identifiers=["x"], value="v1")
        latest = ledger.add("new", identifiers=["x"], value="v2")
        answer = answer_exact(ledger, "x")
        self.assertEqual(answer.value, "v2")
        self.assertEqual(answer.span_id, latest)

    def test_hundred_percent_on_stored_set(self):
        ledger = TokenLedger()
        expected = {}
        for i in range(200):
            identifier = f"id-{i:04d}"
            value = f"val-{i:04d}-{i * 7919 % 100000:05d}"
            ledger.add(f"{identifier} = {value}", identifiers=[identifier], value=value)
            expected[identifier] = value

        for identifier, value in expected.items():
            answer = answer_exact(ledger, identifier)
            self.assertIsNotNone(answer)
            self.assertEqual(answer.value, value)


if __name__ == "__main__":
    unittest.main()
