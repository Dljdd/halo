"""Full-denominator numeric metrics and command failure reporting."""

import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import Mock, patch

from competition.ledgerpay.__main__ import main
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.scenarios import build_scenarios


class CommandTests(unittest.TestCase):
    def opener(self):
        opener = Mock()
        opener.open.side_effect = lambda *args, **kwargs: io.BytesIO(
            json.dumps({"choices": [{"message": {"content": "invalid action"}}]}).encode()
        )
        return opener

    def test_unfinished_numeric_case_stays_in_numeric_denominator(self):
        scenario = next(row for row in build_scenarios("eval", seed=2, count=100) if row.expected.settlements)
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=1)
        with patch("competition.ledgerpay.policy.build_opener", return_value=self.opener()):
            report = evaluate_model([scenario], policy)
        self.assertEqual(report["aggregate"]["settlement_required_cases"], 1)
        self.assertEqual(report["aggregate"]["required_settlement_accuracy"], 0.0)
        self.assertEqual(report["aggregate"]["failure_count"], 1)

    def test_changed_hidden_proof_changes_contract_without_changing_model_input(self):
        scenario = build_scenarios("eval", seed=2, count=1)[0]
        evidence = scenario.evidence_store[0]
        changed = replace(
            scenario,
            evidence_store=(replace(evidence, facts={**evidence.facts, "contract_probe": True}),)
            + scenario.evidence_store[1:],
        )
        reports = []
        with patch("competition.ledgerpay.policy.build_opener", return_value=self.opener()):
            for row in (scenario, changed):
                reports.append(evaluate_model([row], ChatPolicy("https://example.com/v1", "model", request_limit=1)))
        self.assertNotEqual(
            reports[0]["evaluation_contract"]["scenarios_sha256"],
            reports[1]["evaluation_contract"]["scenarios_sha256"],
        )
        self.assertEqual(reports[0]["request_traces"][0]["messages"], reports[1]["request_traces"][0]["messages"])

    def test_calibration_mismatch_exits_nonzero_and_retains_result(self):
        client, binding = Mock(), Mock()
        client.calibrate.return_value = {"fixture_count": 8, "matched_count": 7}
        binding.summary.return_value = {"policy_count": 3}
        output = io.StringIO()
        with (
            patch("sys.argv", ["ledgerpay", "whitecircle", "calibrate", "--request-limit", "12"]),
            patch("competition.ledgerpay.__main__._configure_whitecircle", return_value=(client, binding)),
            redirect_stdout(output),
        ):
            self.assertEqual(main(), 1)
        self.assertEqual(json.loads(output.getvalue())["matched_count"], 7)


if __name__ == "__main__":
    unittest.main()
