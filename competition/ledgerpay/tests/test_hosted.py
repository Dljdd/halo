"""Offline checks for complete denominators, bounded API attempts and visible-only traces."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection, IncompleteRead
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import URLError

from competition.ledgerpay.__main__ import main
from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.protocol import PROTOCOL_VERSION, serialize_action
from competition.ledgerpay.scenarios import build_scenarios


def _response(content: str, usage: dict | None = None) -> io.BytesIO:
    return io.BytesIO(
        json.dumps(
            {
                "model": "returned-model",
                "choices": [{"message": {"content": content}}],
                "usage": usage,
            }
        ).encode()
    )


class HostedTests(unittest.TestCase):
    def test_protocol_failure_stays_in_denominator_after_success(self):
        scenarios = build_scenarios("eval", seed=3, count=2)
        successful = investigate(InvestigationSession(scenarios[0]))
        actions = [
            json.dumps({"action": "lookup", **observation.lookup.__dict__}) for observation in successful.observations
        ]
        actions += [serialize_action(successful.diagnosis), "not json"]
        opener = Mock()
        opener.open.side_effect = [_response(action) for action in actions]
        policy = ChatPolicy("https://example.com/v1", "requested-model", request_limit=8)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model(scenarios, policy)
        self.assertEqual(2, report["aggregate"]["case_count"])
        self.assertEqual(0.5, report["aggregate"]["task_success_rate"])
        self.assertEqual(1, report["aggregate"]["failure_count"])
        self.assertEqual(1.0, report["completed_evaluation"]["aggregate"]["task_success_rate"])
        self.assertEqual("protocol_error", report["cases"][1]["failure"]["kind"])
        self.assertFalse(report["cases"][1]["task_success"])
        self.assertEqual("requested-model", report["model"])
        self.assertEqual(len(actions), opener.open.call_count)

    def test_request_limit_is_global_and_never_drops_cases(self):
        scenarios = build_scenarios("eval", seed=5, count=3)
        opener = Mock()
        opener.open.return_value = _response("not json")
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=1)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model(scenarios, policy)
        self.assertEqual(3, report["aggregate"]["case_count"])
        self.assertEqual(0.0, report["aggregate"]["task_success_rate"])
        self.assertEqual(3, report["aggregate"]["failure_count"])
        self.assertEqual(1, opener.open.call_count)
        self.assertEqual(1, report["usage"]["request_count"])
        self.assertEqual("request_limit_exhausted", report["cases"][2]["failure"]["kind"])
        self.assertEqual([], report["cases"][2]["request_indices"])

    def test_outer_fence_is_parsed_without_rewriting_raw_traces(self):
        scenario = build_scenarios("train", count=1)[0]
        expert = investigate(InvestigationSession(scenario))
        actions = [serialize_action(observation.lookup) for observation in expert.observations]
        actions.append(serialize_action(expert.diagnosis))
        fenced = [f"```json\n{action}\n```" for action in actions]
        opener = Mock()
        opener.open.side_effect = [_response(action) for action in fenced]
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=len(fenced))
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model([scenario], policy)
        self.assertEqual(1.0, report["aggregate"]["task_success_rate"])
        self.assertEqual(fenced, [trace["response"] for trace in report["request_traces"]])
        for used, trace in enumerate(report["request_traces"]):
            payload = json.loads(trace["messages"][-1]["content"])
            self.assertEqual(used, payload["lookups_used"])
            self.assertEqual(scenario.case.lookup_budget - used, payload["lookups_remaining"])
            self.assertEqual(used == scenario.case.lookup_budget, payload["must_finish"])
            self.assertEqual(PROTOCOL_VERSION, trace["protocol_version"])
            if used:
                self.assertEqual(fenced[used - 1], trace["messages"][-2]["content"])

    def test_turn_exhaustion_records_the_unfinished_lookup_trace(self):
        scenario = build_scenarios("train", seed=7, count=1)[0]
        lookup = scenario.case.visible_records[0]
        action = json.dumps({"action": "lookup", **lookup.__dict__})
        opener = Mock()
        opener.open.side_effect = [_response(action) for _ in range(3)]
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=3)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model([scenario], policy)
        row = report["cases"][0]
        self.assertEqual("turn_budget_exhausted", row["failure"]["kind"])
        self.assertEqual(3, row["lookup_count"])
        self.assertEqual(1, row["budget_violations"])
        self.assertEqual("lookup_budget_exhausted", row["observations"][-1]["error"])
        self.assertEqual(3, len(report["request_traces"]))

    def test_transport_failure_is_counted_without_exposing_exception_details(self):
        opener = Mock()
        opener.open.side_effect = URLError("private transport diagnostic")
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=2)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model(build_scenarios(count=2), policy)
        self.assertEqual(2, report["aggregate"]["failure_count"])
        self.assertEqual(2, report["usage"]["request_count"])
        self.assertNotIn("private transport diagnostic", json.dumps(report))
        self.assertEqual("URLError", report["request_traces"][0]["error_type"])

    def test_truncated_http_response_keeps_the_failed_case(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.side_effect = IncompleteRead(b"partial body", 100)
        opener = Mock()
        opener.open.return_value = response
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=1)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model(build_scenarios(count=1), policy)
        self.assertEqual(1, report["aggregate"]["failure_count"])
        self.assertEqual("transport_error", report["cases"][0]["failure"]["kind"])
        self.assertEqual("IncompleteRead", report["request_traces"][0]["error_type"])

    def test_traces_exclude_hidden_references_and_authentication_secrets(self):
        sentinel = "do-not-record-this-credential"
        opener = Mock()
        opener.open.return_value = _response(
            "not json", {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "cost": 0.0002}
        )
        policy = ChatPolicy("https://openrouter.ai/api/v1", "requested", "OPENROUTER_API_KEY", request_limit=1)
        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": sentinel}),
            patch("competition.ledgerpay.policy.build_opener", return_value=opener),
        ):
            report = evaluate_model(build_scenarios(count=1), policy)
        trace = report["request_traces"][0]
        payload = json.loads(trace["messages"][1]["content"])
        case = payload["case"]
        self.assertNotIn("expected", case)
        self.assertNotIn("family", case)
        self.assertNotIn("evidence_store", case)
        self.assertNotIn(sentinel, json.dumps(report))
        self.assertEqual("returned-model", trace["returned_model"])
        self.assertEqual(policy.endpoint, report["endpoint"])
        self.assertEqual(
            {"model": "requested", "temperature": 0, "max_tokens": 768, "seed": 0}, report["request_parameters"]
        )
        self.assertEqual(13, report["usage"]["total_tokens"])
        self.assertEqual(0.0002, report["usage"]["cost_usd"])
        self.assertTrue(report["usage"]["cost_complete"])

    def test_invalid_credentials_are_rejected_without_a_request_or_secret_in_report(self):
        for token in (
            "sentinel-credential\n",
            "sentinel credential",
            "sentinel\x01credential",
            "sentinel-credential-é",
        ):
            with self.subTest(token=repr(token)):
                policy = ChatPolicy("https://openrouter.ai/api/v1", "m", "OPENROUTER_API_KEY", request_limit=1)
                with (
                    patch.dict(os.environ, {"OPENROUTER_API_KEY": token}),
                    patch("competition.ledgerpay.policy.build_opener") as opener,
                ):
                    report = evaluate_model(build_scenarios(count=1), policy)
                opener.assert_not_called()
                self.assertEqual("invalid_credential", report["cases"][0]["failure"]["kind"])
                self.assertNotIn("sentinel", json.dumps(report))
                self.assertEqual(0, report["usage"]["request_count"])

    def test_http_header_value_error_cannot_leak_its_credential_payload(self):
        sentinel = "private-sentinel-header"

        def reject_header(*args, **kwargs):
            connection = HTTPConnection("example.com")
            connection.putrequest("POST", "/")
            connection.putheader("Authorization", f"Bearer {sentinel}\n")

        opener = Mock()
        opener.open.side_effect = reject_header
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=1)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model(build_scenarios(count=1), policy)
        self.assertEqual("ValueError", report["cases"][0]["failure"]["kind"])
        self.assertNotIn(sentinel, json.dumps(report))
        self.assertEqual(1, report["usage"]["request_count"])

    def test_missing_cost_stays_unknown_and_usage_coverage_is_explicit(self):
        opener = Mock()
        opener.open.side_effect = [
            _response("not json", {"prompt_tokens": 5, "cost": 0.0}),
            _response("not json"),
        ]
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=2)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model(build_scenarios(count=2), policy)
        self.assertEqual(0.0, report["usage"]["cost_usd"])
        self.assertEqual(1, report["usage"]["cost_usd_reported_requests"])
        self.assertFalse(report["usage"]["cost_complete"])
        self.assertIsNone(report["usage"]["completion_tokens"])

    def test_bad_endpoint_response_usage_is_retained(self):
        opener = Mock()
        opener.open.return_value = io.BytesIO(json.dumps({"usage": {"cost": 0.2}}).encode())
        policy = ChatPolicy("https://example.com/v1", "model", request_limit=1)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = evaluate_model(build_scenarios(count=1), policy)
        self.assertEqual("response_error", report["cases"][0]["failure"]["kind"])
        self.assertEqual(0.2, report["usage"]["cost_usd"])

    def test_nonpositive_limits_are_rejected_before_network_access(self):
        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ChatPolicy("https://example.com/v1", "model", request_limit=value)


class HostedCliTests(unittest.TestCase):
    def test_model_policy_requires_an_explicit_request_limit(self):
        argv = ["ledgerpay", "evaluate", "--policy", "model", "--base-url", "https://example.com/v1", "--model", "m"]
        with patch("sys.argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(2, error.exception.code)

    def test_rules_output_artifact_matches_stdout(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            argv = ["ledgerpay", "evaluate", "--count", "2", "--output", str(output)]
            stdout = io.StringIO()
            with patch("sys.argv", argv), redirect_stdout(stdout):
                self.assertEqual(0, main())
            self.assertEqual(stdout.getvalue(), output.read_text())
            report = json.loads(output.read_text())
            self.assertEqual("rules", report["policy"])
            self.assertEqual(2, report["case_count"])


if __name__ == "__main__":
    unittest.main()
