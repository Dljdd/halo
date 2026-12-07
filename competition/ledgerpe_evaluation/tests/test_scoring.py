import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpay.domain import Case, Disposition, Expected, Flow, Leg, NextAction, Scenario
from competition.ledgerpe_evaluation.data import scenario_contract
from competition.ledgerpe_evaluation.scoring import score_payment


def fixture(name):
    return Scenario(
        "unit",
        Case(name, Flow.ONRAMP, 100, "order", (Leg("leg", "deposit", 100, "USD", "network"),), (), ()),
        (),
        Expected(Disposition.UNRESOLVED, frozenset({NextAction.ESCALATE}), frozenset()),
    )


def response(content, model="unit-model"):
    stream = io.StringIO(json.dumps({"model": model, "choices": [{"message": {"content": content}}]}))
    return stream


class ScoringTests(unittest.TestCase):
    def test_real_core_grader_retains_protocol_failure_in_denominator(self):
        cases = (fixture("one"), fixture("two"))
        valid = json.dumps(
            {
                "action": "finish",
                "disposition": "unresolved",
                "evidence_ids": [],
                "next_action": "escalate",
                "rationale": "The evidence is insufficient.",
                "settlements": [],
            }
        )
        opener = Mock()
        opener.open.side_effect = [response(valid), response("invalid JSON")]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("competition.ledgerpay.policy.build_opener", return_value=opener),
        ):
            path = Path(directory) / "report.json"
            report = score_payment(cases, "unit-model", 83001, scenario_contract(cases), path)
            self.assertEqual(report["case_count"], 2)
            self.assertEqual(report["aggregate"]["failure_count"], 1)
            self.assertEqual(report["aggregate"]["completed_case_count"], 1)
            self.assertEqual(len(report["request_traces"]), 2)
            self.assertEqual(report["request_traces"][1]["response"], "invalid JSON")
            self.assertEqual(json.loads(path.read_text()), json.loads(json.dumps(report)))

    def test_wrong_returned_alias_fails_without_dropping_raw_response(self):
        cases = (fixture("one"),)
        opener = Mock()
        opener.open.return_value = response("invalid JSON", "wrong-model")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("competition.ledgerpay.policy.build_opener", return_value=opener),
        ):
            path = Path(directory) / "report.json"
            with self.assertRaisesRegex(ValueError, "different served model"):
                score_payment(cases, "unit-model", 83001, scenario_contract(cases), path)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["request_traces"][0]["returned_model"], "wrong-model")
            self.assertEqual(opener.open.call_count, 1)

    def test_interruption_keeps_unmodified_request_trace_and_planned_count(self):
        cases = (fixture("one"), fixture("two"))
        opener = Mock()
        opener.open.side_effect = KeyboardInterrupt
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("competition.ledgerpay.policy.build_opener", return_value=opener),
        ):
            path = Path(directory) / "report.json"
            with self.assertRaises(KeyboardInterrupt):
                score_payment(cases, "unit-model", 83001, scenario_contract(cases), path)
            partial = json.loads(path.with_name("report-interrupted.json").read_text())
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["planned_case_count"], 2)
            self.assertEqual(len(partial["request_traces"]), 1)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
