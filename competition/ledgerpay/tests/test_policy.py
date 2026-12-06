"""Check model action boundaries and credential destination handling."""

import json
import os
import unittest
from unittest.mock import patch

from competition.ledgerpay.domain import Diagnosis, Lookup, Source
from competition.ledgerpay.policy import RejectRedirects, validate_endpoint
from competition.ledgerpay.protocol import parse_action, serialize_action
from competition.ledgerpay.readiness import readiness_report


class PolicyTests(unittest.TestCase):
    def test_lookup_parses_a_disclosed_record_request(self):
        result = parse_action('{"action":"lookup","source":"provider","record_id":"op-1"}')
        self.assertEqual(result, Lookup(Source.PROVIDER, "op-1"))

    def test_complete_diagnosis_parses(self):
        result = parse_action(
            json.dumps(
                {
                    "action": "finish",
                    "disposition": "unresolved",
                    "evidence_ids": ["ev-1"],
                    "next_action": "escalate",
                    "rationale": "Settlement evidence is missing.",
                    "settlements": [],
                }
            )
        )
        self.assertIsInstance(result, Diagnosis)
        self.assertEqual(result.evidence_ids, ("ev-1",))

    def test_one_outer_json_fence_preserves_the_action(self):
        plain = '{"action":"lookup","source":"provider","record_id":"op-1"}'
        self.assertEqual(parse_action(plain), parse_action(f"  ```json\n{plain}\n```\n"))
        self.assertEqual(parse_action(plain), parse_action(f"```json\r\n{plain}\r\n```"))

    def test_parser_rejects_prose_extra_objects_and_non_json_fences(self):
        action = '{"action":"lookup","source":"provider","record_id":"op-1"}'
        responses = [
            f"Here is the action: {action}",
            f"{action}\n{action}",
            f"```\n{action}\n```",
            f"```JSON\n{action}\n```",
            f"```json\n{action}\n```\nExplanation",
            f"```json\n{action}\n```\n```json\n{action}\n```",
            '{"action":"finish","action":"lookup","source":"provider","record_id":"op-1"}',
            '{"action":"lookup","source":"provider","record_id":"op-1","extra":NaN}',
        ]
        for response in responses:
            with self.subTest(response=response), self.assertRaises(ValueError):
                parse_action(response)

    def test_settlement_structure_is_validated_without_correcting_numbers(self):
        action = {
            "action": "finish",
            "disposition": "settled",
            "evidence_ids": [],
            "next_action": "reconcile_status",
            "rationale": "A structural example; semantic correctness belongs to the scorer.",
            "settlements": [{"leg_id": "leg-1", "confirmed_minor": 777, "remaining_minor": 333}],
        }
        diagnosis = parse_action(json.dumps(action))
        self.assertEqual(777, diagnosis.settlements[0].confirmed_minor)
        self.assertEqual(333, diagnosis.settlements[0].remaining_minor)
        self.assertEqual(diagnosis, parse_action(serialize_action(diagnosis)))
        for settlement in (
            {"leg_id": "leg-1", "confirmed_minor": True, "remaining_minor": 0},
            {"leg_id": "leg-1", "confirmed_minor": -1, "remaining_minor": 0},
            {"leg_id": "leg-1", "confirmed_minor": 1.0, "remaining_minor": 0},
            {"leg_id": "", "confirmed_minor": 0, "remaining_minor": 0},
            {"leg_id": "leg-1", "confirmed_minor": 0},
        ):
            with self.subTest(settlement=settlement), self.assertRaises(ValueError):
                parse_action(json.dumps({**action, "settlements": [settlement]}))
        with self.assertRaises(ValueError):
            parse_action(json.dumps({**action, "settlements": action["settlements"] * 2}))
        del action["settlements"]
        with self.assertRaisesRegex(ValueError, "settlements"):
            parse_action(json.dumps(action))

    def test_malformed_actions_are_rejected(self):
        responses = [
            "not json",
            "[]",
            "{}",
            '{"action":"lookup","source":"provider","record_id":7}',
            '{"action":"lookup","source":"shell","record_id":"op-1"}',
            '{"action":"lookup","source":"provider","record_id":"op-1","execute":"x"}',
            '{"action":"finish","disposition":"settled","evidence_ids":"ev-1",'
            '"next_action":"reconcile_status","rationale":"x"}',
        ]
        for response in responses:
            with self.subTest(response=response), self.assertRaises(ValueError):
                parse_action(response)

    def test_provider_credentials_cannot_be_sent_to_another_host(self):
        with self.assertRaisesRegex(ValueError, "provider host"):
            validate_endpoint("https://example.com/v1", "OPENROUTER_API_KEY")
        self.assertEqual(
            validate_endpoint("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
            "https://openrouter.ai/api/v1/chat/completions",
        )

    def test_endpoint_rejects_plaintext_remote_and_embedded_secrets(self):
        for url in ["http://example.com/v1", "https://user:pass@example.com/v1", "https://a/v1?key=x"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_endpoint(url)
        self.assertEqual(
            validate_endpoint("http://127.0.0.1:19001/v1"),
            "http://127.0.0.1:19001/v1/chat/completions",
        )

    def test_doctor_reports_presence_without_values(self):
        secret = "sentinel-value-that-must-never-be-printed"
        with patch.dict(os.environ, {"HF_TOKEN": secret}, clear=True):
            report = readiness_report()
        self.assertTrue(report["credentials"]["HF_TOKEN"]["present"])
        self.assertNotIn(secret, json.dumps(report))
        self.assertFalse(report["credentials"]["WHITECIRCLE_API_KEY"]["present"])

    def test_endpoint_redirects_cannot_forward_authorization(self):
        with self.assertRaisesRegex(ValueError, "redirects are refused"):
            RejectRedirects().redirect_request(None, None, 302, "Found", {}, "https://example.com/")


if __name__ == "__main__":
    unittest.main()
