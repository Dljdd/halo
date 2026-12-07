import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.domain import Case, Disposition, Expected, Flow, Leg, Scenario
from competition.ledgerpe_evaluation.data import _file, decode_scenario, digest, scenario_contract


class DataTests(unittest.TestCase):
    def fixture(self):
        return Scenario(
            "unit",
            Case("case", Flow.ONRAMP, 100, "order", (Leg("leg", "deposit", 100, "USD", "network"),), (), ()),
            (),
            Expected(Disposition.UNRESOLVED, frozenset(), frozenset()),
        )

    def test_json_roundtrip_preserves_typed_contract(self):
        original = self.fixture()
        raw = json.loads(json.dumps(asdict(original), default=sorted))
        restored = decode_scenario(raw)
        self.assertEqual(restored, original)
        self.assertEqual(scenario_contract((restored,)), scenario_contract((original,)))
        raw["case"]["legs"][0]["fee_minor"] = 1
        self.assertNotEqual(scenario_contract((decode_scenario(raw),)), scenario_contract((original,)))

    def test_boolean_budget_and_fractional_money_rejected(self):
        for field, value in (("lookup_budget", True), ("as_of", False)):
            raw = json.loads(json.dumps(asdict(self.fixture()), default=sorted))
            raw["case"][field] = value
            with self.assertRaises(ValueError):
                decode_scenario(raw)
        raw = json.loads(json.dumps(asdict(self.fixture()), default=sorted))
        raw["case"]["legs"][0]["amount_minor"] = 1.5
        with self.assertRaises(ValueError):
            decode_scenario(raw)

    def test_frozen_bytes_and_descendant_bounds(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "data").write_bytes(b"payload")
            entry = {"name": "data", "bytes": 7, "sha256": digest(b"payload")}
            self.assertEqual(_file(root, entry), b"payload")
            (root / "data").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                _file(root, entry)
            entry["name"] = "../data"
            with self.assertRaises(ValueError):
                _file(root, entry)


if __name__ == "__main__":
    unittest.main()
