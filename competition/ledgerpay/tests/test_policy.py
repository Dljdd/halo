"""Check model action boundaries and credential destination handling."""

import json
import os
import unittest
from unittest.mock import patch

from competition.ledgerpay.domain import Diagnosis, Lookup, Source
from competition.ledgerpay.policy import RejectRedirects, parse_action, validate_endpoint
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
                }
            )
        )
        self.assertIsInstance(result, Diagnosis)
        self.assertEqual(result.evidence_ids, ("ev-1",))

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
