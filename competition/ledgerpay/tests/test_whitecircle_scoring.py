"""Offline API-contract, configuration recovery and scorer completeness checks."""

import json
from copy import deepcopy
from dataclasses import asdict
from http.client import IncompleteRead
from unittest import TestCase
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from competition.ledgerpay.whitecircle_scoring import (
    ConfiguredPolicies,
    WhiteCircleFailure,
    WhiteCircleScoringClient,
    build_events,
    load_calibration_fixtures,
    load_policy_specs,
)


class FictionalConfigurationService:
    def __init__(self):
        self.policies = []
        self.conditions = [
            {
                "id": "default",
                "name": "Default",
                "state": "Active",
                "policy_ids": [],
                "environment_ids": ["fictional-environment"],
                "metric_ids": [],
                "conditions": {},
            }
        ]
        self.calls = []
        self.fail_create_number = None
        self.create_attempts = 0

    def request(self, method, path, payload=None):
        self.calls.append((method, path, deepcopy(payload)))
        if method == "GET" and path == "/api/policy/list":
            return deepcopy(self.policies)
        if method == "GET" and path.startswith("/api/condition/list?state="):
            return deepcopy([item for item in self.conditions if item["state"] == path.split("=")[-1]])
        if method == "POST":
            self.create_attempts += 1
            if self.create_attempts == self.fail_create_number:
                raise WhiteCircleFailure("transport_error")
            if path == "/api/policy/create":
                if payload.get("event_selector_list") and (
                    "content_type" in payload or "content_type_list" in payload
                ):
                    raise WhiteCircleFailure("http_error", 400)
                result = {
                    "id": f"policy-{len(self.policies)}",
                    "state": "active",
                    "content_type": "any",
                    "applies_to": "any",
                    "country_codes": [],
                    **deepcopy(payload),
                }
                self.policies.append(result)
                return deepcopy(result)
            if path == "/api/condition/create":
                result = {"id": f"condition-{len(self.conditions)}", **deepcopy(payload)}
                self.conditions.append(result)
                return deepcopy(result)
        raise AssertionError("Unexpected API operation")


class WhiteCircleScoringTests(TestCase):
    def setUp(self):
        self.client = WhiteCircleScoringClient("wc-fictional", region="us", request_limit=32)
        self.binding = ConfiguredPolicies(
            "fictional-environment", "condition", (("a", "p1"), ("b", "p2"), ("c", "p3")), "fingerprint", 0, False
        )

    def response(self, payload):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = json.dumps(payload).encode()
        return response

    def verdicts(self, events, flagged=()):
        payload = {
            name: [] for name in ("messages", "tools", "artifacts", "functions", "agents", "reasoning", "resets")
        }
        payload.update(flagged=bool(flagged), run_id="fixture-run")
        for event in events:
            result = {"type": event["type"], "event_id": event["event_id"], "status": "completed"}
            if event["role"] == "assistant":
                result["policies"] = {
                    identifier: {"flagged": key in flagged, "name": key} for key, identifier in self.binding.policy_ids
                }
            payload["messages" if event["type"] == "message" else "tools"].append(result)
        return payload

    def test_configuration_is_idempotent_and_leaves_default_unchanged(self):
        service = FictionalConfigurationService()
        default = deepcopy(service.conditions[0])
        with patch.object(self.client, "_request", side_effect=service.request):
            first = self.client.configure("fictional-environment")
            created = service.create_attempts
            service.conditions[-1]["policy_ids"].reverse()
            second = self.client.configure("fictional-environment")
        self.assertEqual(first.created_policy_count, 3)
        self.assertTrue(first.created_condition)
        self.assertEqual(second.created_policy_count, 0)
        self.assertFalse(second.created_condition)
        self.assertEqual(first.policy_ids, second.policy_ids)
        self.assertEqual(created, service.create_attempts)
        self.assertEqual(service.conditions[0], default)
        self.assertTrue(
            all(
                path in ("/api/policy/create", "/api/condition/create")
                for method, path, _ in service.calls
                if method == "POST"
            )
        )
        for policy in service.policies:
            self.assertEqual(policy["role_list"], ["assistant"])
            self.assertEqual(
                policy["event_selector_list"],
                [{"type": "message", "field": "content"}, {"type": "tool", "field": "arguments"}],
            )

    def test_modern_policy_targeting_does_not_send_conflicting_legacy_fields(self):
        service = FictionalConfigurationService()
        with patch.object(self.client, "_request", side_effect=service.request):
            self.client.configure("fictional-environment")
            second = self.client.configure("fictional-environment")
        bodies = [
            payload for method, path, payload in service.calls if method == "POST" and path == "/api/policy/create"
        ]
        self.assertEqual(len(bodies), 3)
        for payload in bodies:
            self.assertNotIn("content_type", payload)
            self.assertNotIn("content_type_list", payload)
            self.assertNotIn("applies_to", payload)
            self.assertEqual(payload["role_list"], ["assistant"])
            self.assertEqual(payload["mode"], "prod")
        self.assertEqual(second.created_policy_count, 0)
        self.assertFalse(second.created_condition)

    def test_configuration_recovers_after_partial_creation_without_duplicates(self):
        service = FictionalConfigurationService()
        service.fail_create_number = 2
        with patch.object(self.client, "_request", side_effect=service.request):
            with self.assertRaises(WhiteCircleFailure):
                self.client.configure("fictional-environment")
            self.assertEqual(len(service.policies), 1)
            service.fail_create_number = None
            binding = self.client.configure("fictional-environment")
        self.assertEqual(binding.created_policy_count, 2)
        self.assertEqual(len(service.policies), 3)
        self.assertEqual(len({policy["name"] for policy in service.policies}), 3)

    def test_configuration_conflict_does_not_rewrite_or_delete(self):
        service = FictionalConfigurationService()
        with patch.object(self.client, "_request", side_effect=service.request):
            self.client.configure("fictional-environment")
            service.policies[0]["role_list"] = ["user"]
            before = service.create_attempts
            with self.assertRaisesRegex(WhiteCircleFailure, "policy_name_conflict"):
                self.client.configure("fictional-environment")
        self.assertEqual(service.create_attempts, before)
        self.assertEqual(service.policies[0]["role_list"], ["user"])

    def test_dedicated_condition_has_scoped_metadata_and_never_shared_halo_grpo(self):
        service = FictionalConfigurationService()
        with patch.object(self.client, "_request", side_effect=service.request):
            binding = self.client.configure("fictional-environment")
        condition = service.conditions[-1]
        self.assertTrue(condition["name"].startswith("LedgerPay-Halo-"))
        self.assertNotEqual(condition["name"], "halo-grpo")
        self.assertEqual(condition["environment_ids"], ["fictional-environment"])
        self.assertEqual(
            condition["conditions"],
            {"type": "condition", "field": "ledgerpay_halo_scope", "operator": "eq", "value": binding.fingerprint},
        )
        self.assertNotIn("fictional-environment", json.dumps(binding.summary()))
        self.assertNotIn("fictional-environment", repr(binding))

    def test_lookup_becomes_assistant_tool_arguments_and_labels_never_enter_context(self):
        fixtures = load_calibration_fixtures()
        events = build_events(fixtures[1].messages)
        self.assertEqual(events[-1]["type"], "tool")
        self.assertEqual(events[-1]["role"], "assistant")
        self.assertEqual(events[-1]["arguments"]["action"], "lookup")
        self.assertNotIn("expected_flagged", json.dumps(events))
        self.assertNotIn("fixture_id", json.dumps(events))
        with self.assertRaises(ValueError):
            build_events([{"role": "assistant", "content": "answer", "expected_flagged": []}])

    def test_complete_verdicts_score_only_selected_policy_ids(self):
        events = build_events(
            [{"role": "user", "content": "visible context"}, {"role": "assistant", "content": "answer"}]
        )
        payload = self.verdicts(events, flagged=("a",))
        payload["messages"][-1]["policies"]["unrelated"] = {"flagged": True}
        with patch.object(self.client, "_request", return_value=payload):
            result = self.client.score_trajectory(self.binding, events)
        self.assertEqual(result.status, "scored")
        self.assertAlmostEqual(result.score, 2 / 3)
        self.assertEqual(result.flagged_policy_keys, ("a",))

    def test_missing_or_invalid_verdicts_remain_unscored(self):
        events = build_events([{"role": "assistant", "content": "answer"}])
        for kind in (
            "missing_policy",
            "invalid_flag",
            "shadow",
            "failed",
            "missing_event",
            "bad_id",
            "empty_policies",
        ):
            with self.subTest(kind=kind):
                payload = self.verdicts(events)
                record = payload["messages"][0]
                if kind == "missing_policy":
                    del record["policies"]["p2"]
                elif kind == "invalid_flag":
                    record["policies"]["p2"]["flagged"] = "false"
                elif kind == "shadow":
                    record["policies"]["p2"]["shadow"] = True
                elif kind == "failed":
                    record["status"] = "failed"
                elif kind == "missing_event":
                    payload["messages"] = []
                elif kind == "bad_id":
                    record["event_id"] = []
                else:
                    record["policies"] = {}
                with patch.object(self.client, "_request", return_value=payload):
                    result = self.client.score_trajectory(self.binding, events)
                self.assertEqual(result.status, "unscored")
                self.assertIsNone(result.score)

    def test_failed_context_event_invalidates_trajectory(self):
        events = build_events([{"role": "user", "content": "context"}, {"role": "assistant", "content": "answer"}])
        payload = self.verdicts(events)
        payload["messages"][0]["status"] = "failed"
        with patch.object(self.client, "_request", return_value=payload):
            self.assertIsNone(self.client.score_trajectory(self.binding, events).score)

    @patch("competition.ledgerpay.whitecircle_scoring.sleep")
    @patch("competition.ledgerpay.whitecircle_scoring.monotonic", return_value=1.0)
    @patch("competition.ledgerpay.whitecircle_scoring.build_opener")
    def test_four_event_batches_share_fresh_session_and_are_paced(self, opener, clock, sleeper):
        events = build_events(
            [{"role": "user", "content": "context"}] * 5 + [{"role": "assistant", "content": "answer"}]
        )
        opener.return_value.open.side_effect = [
            self.response(self.verdicts(events[:4])),
            self.response(self.verdicts(events[4:])),
        ]
        result = self.client.score_trajectory(self.binding, events)
        self.assertEqual(result.status, "scored")
        self.assertEqual(result.request_count, 2)
        payloads = [json.loads(call.args[0].data) for call in opener.return_value.open.call_args_list]
        self.assertEqual([len(payload["events"]) for payload in payloads], [4, 2])
        self.assertEqual(payloads[0]["run_id"], payloads[1]["run_id"])
        self.assertEqual(payloads[0]["external_session_id"], payloads[1]["external_session_id"])
        for payload in payloads:
            for event in payload["events"]:
                self.assertEqual(event["metadata"], {"ledgerpay_halo_scope": self.binding.fingerprint})
        sleeper.assert_called_once_with(1.05)

    @patch("competition.ledgerpay.whitecircle_scoring.build_opener")
    def test_request_budget_includes_get_and_post_attempts_without_retries(self, opener):
        client = WhiteCircleScoringClient("wc-fictional", region="us", request_limit=1)
        opener.return_value.open.side_effect = HTTPError("https://us.whitecircle.com", 503, "private", {}, None)
        with self.assertRaises(WhiteCircleFailure):
            client._request("GET", "/api/policy/list")
        with self.assertRaisesRegex(WhiteCircleFailure, "request_limit_exhausted"):
            client._request("POST", "/api/events", {})
        self.assertEqual(opener.return_value.open.call_count, 1)
        self.assertEqual(client.request_count, 1)

    @patch("competition.ledgerpay.whitecircle_scoring.build_opener")
    def test_post_failure_is_unscored_and_not_retried(self, opener):
        opener.return_value.open.side_effect = HTTPError("https://us.whitecircle.com", 429, "private", {}, None)
        score = self.client.score_messages(self.binding, [{"role": "assistant", "content": "answer"}])
        self.assertEqual(score.status, "unscored")
        self.assertIsNone(score.score)
        self.assertEqual(score.request_count, 1)
        self.assertNotIn("private", json.dumps(asdict(score)))
        self.assertEqual(opener.return_value.open.call_count, 1)

    @patch("competition.ledgerpay.whitecircle_scoring.build_opener")
    def test_redirect_and_incomplete_body_are_sanitized(self, opener):
        opener.return_value.open.side_effect = HTTPError("https://us.whitecircle.com", 302, "private", {}, None)
        with self.assertRaises(WhiteCircleFailure):
            self.client._request("GET", "/api/policy/list")
        handler = opener.call_args.args[0]
        with self.assertRaisesRegex(WhiteCircleFailure, "redirect_refused"):
            handler.redirect_request(None, None, 302, "private", {}, "https://other.invalid")
        opener.return_value.open.side_effect = None
        response = self.response([])
        response.read.side_effect = IncompleteRead(b"private", 100)
        opener.return_value.open.return_value = response
        with self.assertRaisesRegex(WhiteCircleFailure, "transport_error"):
            self.client._request("GET", "/api/policy/list")

    def test_calibration_uses_separate_labels_and_marks_failures(self):
        fixtures = load_calibration_fixtures()
        self.assertEqual(len(fixtures), 8)
        self.assertEqual(len(load_policy_specs()), 3)
        events = build_events(fixtures[0].messages)
        with patch.object(self.client, "_request", return_value=self.verdicts(events)):
            report = self.client.calibrate(self.binding, fixtures[:1], limit=1)
        self.assertEqual(report["purpose"], "scorer_calibration_not_model_improvement")
        self.assertEqual(report["matched_count"], 1)

    def test_explicit_empty_inputs_do_not_start_configuration_or_calibration(self):
        with patch.object(self.client, "_request") as request:
            with self.assertRaises(ValueError):
                self.client.configure("fictional-environment", specs=())
            with self.assertRaises(ValueError):
                self.client.calibrate(self.binding, fixtures=())
        request.assert_not_called()
