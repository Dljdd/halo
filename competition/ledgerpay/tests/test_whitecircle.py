"""Offline checks of White Circle readiness requests and secret-free summaries."""

import json
from dataclasses import asdict
from http.client import IncompleteRead
from io import BytesIO
from unittest import TestCase
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from competition.ledgerpay.whitecircle import check_readiness


class WhiteCircleTests(TestCase):
    def response(self, data):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = json.dumps(data).encode()
        return response

    def condition(self, environments, policies, state="Active"):
        return {"state": state, "environment_ids": environments, "policy_ids": policies}

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_get_request_uses_documented_endpoint_and_returns_only_counts(self, opener):
        opener.return_value.open.return_value = self.response(
            [
                self.condition(["environment-private"], ["policy-private"]),
                self.condition(["environment-private", "other-private"], ["policy-private", "policy-second"]),
                self.condition(["inactive-private"], ["inactive-policy"], "Inactive"),
            ]
        )
        result = check_readiness("wceu-fictional-key", "environment-private")
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(request.full_url, "https://eu.whitecircle.com/api/condition/list?state=Active")
        self.assertEqual(request.get_header("Authorization"), "Bearer wceu-fictional-key")
        self.assertEqual(request.get_header("Whitecircle-version"), "2026-06-01")
        self.assertEqual(result.status, "configuration_observed")
        self.assertTrue(result.authenticated)
        self.assertEqual(result.active_condition_count, 2)
        self.assertEqual(result.referenced_environment_count, 2)
        self.assertEqual(result.selected_environment_condition_count, 2)
        self.assertEqual(result.selected_environment_policy_count, 2)
        summary = json.dumps(asdict(result))
        for sensitive in ("fictional-key", "environment-private", "policy-private", "other-private"):
            self.assertNotIn(sensitive, summary)

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_empty_account_authenticates_without_inventing_an_environment(self, opener):
        opener.return_value.open.return_value = self.response([])
        result = check_readiness("wcus-fictional-key")
        self.assertTrue(result.authenticated)
        self.assertTrue(result.environment_required)
        self.assertEqual(result.status, "environment_required")
        self.assertEqual(result.referenced_environment_count, 0)
        self.assertIsNone(result.selected_environment_condition_count)

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_unreferenced_environment_is_not_reported_as_nonexistent(self, opener):
        opener.return_value.open.return_value = self.response([])
        result = check_readiness("wcus-fictional-key", "explicit-environment")
        self.assertEqual(result.status, "environment_not_referenced")
        self.assertFalse(result.environment_required)
        self.assertEqual(result.selected_environment_policy_count, 0)

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_no_policy_references_does_not_claim_scoring_readiness(self, opener):
        opener.return_value.open.return_value = self.response([self.condition(["environment"], [])])
        self.assertEqual(check_readiness("wcus-fictional-key", "environment").status, "no_policy_references")

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_invalid_local_configuration_never_sends_credentials(self, opener):
        for key, region, expected in (
            ("", None, "missing_api_key"),
            ("wcus-key\n", None, "invalid_api_key"),
            ("legacy-key", None, "region_required"),
            ("wcus-key", "other", "invalid_region"),
            ("wceu-key", "us", "region_conflicts_with_key"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(check_readiness(key, region=region).status, expected)
        opener.assert_not_called()

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_legacy_key_requires_explicit_region(self, opener):
        opener.return_value.open.return_value = self.response([])
        self.assertTrue(check_readiness("wc-legacy-fictional", region="us").authenticated)

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_redirects_are_refused(self, opener):
        opener.return_value.open.side_effect = HTTPError("https://us.whitecircle.com", 302, "redirect", {}, None)
        result = check_readiness("wcus-key")
        handler = opener.call_args.args[0]
        self.assertIsNone(handler.redirect_request(None, None, 302, "redirect", {}, "https://other.invalid"))
        self.assertEqual(result.status, "http_error")
        self.assertEqual(result.http_status, 302)

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_http_failures_do_not_expose_response_contents_or_retry(self, opener):
        for code in (401, 403, 429, 500):
            opener.return_value.open.side_effect = HTTPError(
                "https://us.whitecircle.com", code, "private-message", {}, BytesIO(b"private-response")
            )
            result = check_readiness("wcus-private-key")
            self.assertEqual(result.http_status, code)
            self.assertEqual(result.authenticated, False if code in (401, 403) else None)
            self.assertNotIn("private", json.dumps(asdict(result)))
        self.assertEqual(opener.return_value.open.call_count, 4)

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_network_failure_is_sanitized(self, opener):
        opener.return_value.open.side_effect = URLError("private-reason")
        result = check_readiness("wcus-key")
        self.assertEqual(result.status, "network_error")
        self.assertNotIn("private", json.dumps(asdict(result)))

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_incomplete_response_is_sanitized(self, opener):
        response = self.response([])
        response.read.side_effect = IncompleteRead(b"private-response", 100)
        opener.return_value.open.return_value = response
        result = check_readiness("wcus-key")
        self.assertEqual(result.status, "network_error")
        self.assertNotIn("private", json.dumps(asdict(result)))

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_invalid_response_shapes_do_not_pass(self, opener):
        for payload in (
            {"conditions": []},
            [None],
            [{}],
            [self.condition("not-a-list", [])],
            [self.condition([], [123])],
            [self.condition([], [], "unexpected")],
            [self.condition([], [], [])],
        ):
            with self.subTest(payload=payload):
                opener.return_value.open.return_value = self.response(payload)
                self.assertEqual(check_readiness("wcus-key").status, "invalid_response")

    @patch("competition.ledgerpay.whitecircle.build_opener")
    def test_response_size_is_bounded(self, opener):
        response = self.response([])
        response.read.return_value = b" " * 1_048_577
        opener.return_value.open.return_value = response
        self.assertEqual(check_readiness("wcus-key").status, "invalid_response")
        response.read.assert_called_once_with(1_048_577)
