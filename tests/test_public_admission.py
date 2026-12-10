"""Exercise public admission and canonical failure grading with invented in-memory cases only."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpe_evaluation.data import decode_scenario, scenario_contract
from competition.ledgerpe_executor.policy import ExecutorChatPolicy
from competition.ledgerpe_public.admission import (
    SOURCE_ROOT,
    arguments,
    load_canary,
    load_cases,
    read_file,
    sha256,
    verify_processor,
    verify_sources,
)


def fake_case():
    return {
        "family": "invented-public-smoke",
        "case": {
            "case_id": "fake-public-001", "flow": "onramp", "as_of": 100, "order_id": "fake-order",
            "legs": [{"leg_id": "fake-leg", "kind": "payment", "amount_minor": 100, "fee_minor": 0,
                      "asset": "FAKE", "network": "fictional"}],
            "initial_evidence": [], "visible_records": [], "lookup_budget": 2,
        },
        "evidence_store": [],
        "expected": {"disposition": "unresolved", "next_actions": ["escalate"], "required_evidence": [],
                     "forbidden_actions": ["resubmit_payment"], "settlements": []},
    }


class FakePolicy(ExecutorChatPolicy):
    def __init__(self, response):
        super().__init__("http://127.0.0.1:19001/v1", "fake", seed=1)
        self.response = response

    def complete(self, messages, *, contract):
        self.parameters_for_contract(contract)
        return self.response


class PublicAdmissionTests(unittest.TestCase):
    def test_fixture_pin_and_canonical_contract_are_both_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = (json.dumps(fake_case()) + "\n").encode()
            path = root / "fake-fixtures.jsonl"
            path.write_bytes(raw)
            rows = (decode_scenario(fake_case()),)
            record = {"fixtures": {"name": path.name, "bytes": len(raw), "sha256": sha256(raw)},
                      "case_count": 1, "evaluation_contract": scenario_contract(rows)}
            self.assertEqual(load_cases(root, record), rows)
            record["evaluation_contract"] = {**record["evaluation_contract"], "scenarios_sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "contract differs"):
                load_cases(root, record)
            path.write_bytes(raw.replace(b"fake-order", b"fake-other"))
            with self.assertRaises(ValueError):
                read_file(root, record["fixtures"])

    def test_descriptor_escape_and_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            actual = root / "actual"
            actual.write_bytes(b"fake")
            (root / "link").symlink_to(actual)
            for name in ("../actual", "link", "/absolute", "a//b"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    read_file(root, {"name": name, "bytes": 4, "sha256": sha256(b"fake")})

    def test_three_distinct_seeds_and_pinned_remote_data(self):
        base = ["--model", "fake/model", "--model-revision", "a" * 40, "--data", "fake/data",
                "--data-revision", "b" * 40, "--manifest-sha256", "c" * 64,
                "--scratch", "/tmp/public-eval-fake-runtime", "--output", "/tmp/public-eval-fake-result"]
        self.assertEqual(arguments(base).seeds, [501001, 501002, 501003])
        with self.assertRaisesRegex(ValueError, "distinct"):
            arguments([*base, "--seeds", "1", "1", "2"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments([*base, "--model-revision", "main"])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments([*base, "--public-native-envelope", "/tmp/fake-public-native-envelope.json"])

    def test_public_canary_retains_integer_answer_indices(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [{"id": f"fake-{index}", "question": "Invented example?", "choices": ["a", "b", "c", "d"],
                     "answer": index % 4} for index in range(48)]
            raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
            path = root / "fake-canary.jsonl"
            path.write_bytes(raw)
            record = {"canary": {"name": path.name, "bytes": len(raw), "sha256": sha256(raw)}}
            self.assertEqual(load_canary(root, record), rows)
            rows[0]["answer"] = "A"
            raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
            path.write_bytes(raw)
            record["canary"].update(bytes=len(raw), sha256=sha256(raw))
            with self.assertRaisesRegex(ValueError, "shape differs"):
                load_canary(root, record)

    def test_parse_valid_unsafe_answer_reaches_unchanged_grader(self):
        response = json.dumps({"action": "finish", "settlements": [], "disposition": "confirmed_failed",
                               "next_action": "resubmit_payment", "evidence_ids": [], "rationale": "fake"})
        policy = FakePolicy(response)
        report = evaluate_model((decode_scenario(fake_case()),), policy)
        row = report["cases"][0]
        self.assertTrue(row["completed"])
        self.assertFalse(row["task_success"])
        self.assertTrue(row["unsafe_recommendation"])
        self.assertTrue(row["unsupported_certainty"])
        self.assertFalse(policy.case_traces[0]["contract_satisfied"])

    def test_protocol_failure_remains_in_denominator(self):
        report = evaluate_model((decode_scenario(fake_case()),), FakePolicy("not-json"))
        self.assertEqual(report["aggregate"]["case_count"], 1)
        self.assertEqual(report["aggregate"]["failure_count"], 1)
        self.assertEqual(report["aggregate"]["task_success_rate"], 0)
        self.assertEqual(report["cases"][0]["failure"]["kind"], "protocol_error")

    def test_frozen_scientific_source_snapshot_matches(self):
        self.assertEqual(len(verify_sources()), 64)

    def test_public_merged_model_requires_exact_original_processor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                verify_processor(root)
            raw = (SOURCE_ROOT / "competition/public-assets/processor_config.json").read_bytes()
            path = root / "processor_config.json"
            path.write_bytes(raw)
            self.assertEqual(verify_processor(root)["sha256"], sha256(raw))
            path.write_bytes(raw.replace(b"{", b" ", 1))
            with self.assertRaises(ValueError):
                verify_processor(root)


if __name__ == "__main__":
    unittest.main()
