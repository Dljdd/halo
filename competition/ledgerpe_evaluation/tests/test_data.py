import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay.domain import Case, Disposition, Expected, Flow, Leg, Scenario
from competition.ledgerpe_evaluation import data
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

    def test_dev_verifier_never_opens_test_or_canary(self):
        files = {
            name: {"name": name, "bytes": 0, "sha256": "0" * 64}
            for name in (
                "dev_cases.jsonl",
                "dev_fixtures.jsonl",
                "execution_protocol.json",
                "test_fixtures.jsonl",
                "regression/questions.jsonl",
            )
        }
        manifest = {
            "splits": {"dev": {"cases": files["dev_cases.jsonl"], "fixtures": files["dev_fixtures.jsonl"]}},
            "files": files,
        }
        opened = []

        def read(root, entry):
            opened.append(entry["name"])
            self.assertFalse(entry["name"].startswith(("test", "regression")))
            return b""

        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "evaluation_manifest.json"
            path.write_bytes(b"manifest")
            with (
                patch.object(data, "_manifest", return_value=manifest),
                patch.object(data, "load_split", return_value=(self.fixture(),)),
                patch.object(data, "_file", side_effect=read),
                patch.object(data, "load_canary") as canary,
            ):
                report = data.verify_split_bundle(path, "dev")
        self.assertEqual(set(opened), {"dev_cases.jsonl", "dev_fixtures.jsonl", "execution_protocol.json"})
        self.assertEqual(report["canary_question_count"], 0)
        canary.assert_not_called()


if __name__ == "__main__":
    unittest.main()
