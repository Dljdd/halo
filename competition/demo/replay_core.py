"""Offline raw-response replay, adapted from the independent DEV reviewer.

This demo-local copy does not alter the frozen scorer or perform HTTP calls.
Evidence mismatches must escape hosted.evaluate_model model-failure handling.
"""

import json
import math
from collections import deque

from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.policy import ChatPolicy, PolicyFailure


class ReviewError(RuntimeError):
    """Evidence mismatch must escape the evaluator's model-failure handlers."""


def need(value, message):
    if not value:
        raise ReviewError(message)


TRANSPORT = {
    "HTTPException",
    "IncompleteRead",
    "RemoteDisconnected",
    "BadStatusLine",
    "LineTooLong",
    "UnknownProtocol",
    "UnknownTransferEncoding",
    "UnimplementedFileMode",
    "ImproperConnectionState",
    "CannotSendRequest",
    "CannotSendHeader",
    "ResponseNotReady",
    "NotConnected",
    "InvalidURL",
}
ORDINARY = {
    "ValueError",
    "JSONDecodeError",
    "UnicodeDecodeError",
    "OSError",
    "URLError",
    "HTTPError",
    "TimeoutError",
    "ConnectionError",
    "ConnectionResetError",
    "ConnectionAbortedError",
    "ConnectionRefusedError",
    "BrokenPipeError",
    "FileNotFoundError",
    "PermissionError",
}
CANONICAL_FIELDS = (
    "policy",
    "model",
    "endpoint",
    "request_parameters",
    "evaluation_contract",
    "case_count",
    "aggregate",
    "by_family",
    "cases",
    "completed_evaluation",
    "investigations",
    "request_traces",
    "usage",
)


class ReplayPolicy(ChatPolicy):
    def __init__(self, report, case_count, seed):
        endpoint = report["endpoint"]
        suffix = "/chat/completions"
        need(
            isinstance(endpoint, str) and endpoint.endswith(suffix),
            "Endpoint contract missing",
        )
        super().__init__(
            endpoint[: -len(suffix)],
            report["model"],
            seed=seed,
            request_limit=3 * case_count,
            max_output_tokens=768,
        )
        need(
            report["request_parameters"] == self.parameters,
            "Generation parameters differ",
        )
        self.pending = deque(report["request_traces"])
        need(len(self.pending) <= self.request_limit, "Request limit exceeded")

    def complete(self, messages, *, seed=None, temperature=None, case_id=None):
        # No parent HTTP method is called. A malformed evidence record aborts the review.
        need(
            seed is None and temperature is None and case_id is None,
            "Unexpected payment override",
        )
        need(bool(self.pending), "Raw request trace missing")
        trace = self.pending.popleft()
        need(
            trace["request_index"] == len(self._request_traces) + 1,
            "Request indices changed",
        )
        need(
            trace["messages"] == messages and trace["case_id"] == self._case_id,
            "Visible request history changed",
        )
        need(
            trace["requested_model"] == self.model and trace["endpoint"] == self.endpoint,
            "Requested identity changed",
        )
        need(
            trace["request_parameters"] == self.parameters and trace["protocol_version"] == 2,
            "Request parameters/protocol changed",
        )
        need(
            set(trace["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens", "cost_usd"},
            "Usage fields differ",
        )
        for name, value in trace["usage"].items():
            need(
                value is None
                or (
                    type(value) in (int, float)
                    and math.isfinite(value)
                    and value >= 0
                    and (name == "cost_usd" or type(value) is int)
                ),
                "Invalid usage scalar",
            )
        self._request_traces.append(trace)
        error = trace["error_type"]
        if error is None:
            need(
                trace["returned_model"] == self.model and isinstance(trace["response"], str),
                "Returned identity or content differs",
            )
            return trace["response"]
        if error in TRANSPORT:
            raise PolicyFailure("transport_error")
        if error == "PolicyFailure":
            raise PolicyFailure("response_error")
        need(error in ORDINARY, "Unreviewed transport/error type")
        # hosted.evaluate_model stores only the exception class for these sanitized failures.
        parent = OSError if error not in {"ValueError", "JSONDecodeError", "UnicodeDecodeError"} else ValueError
        raise type(error, (parent,), {})("Offline replay of recorded request failure")


def replay_payment(scenarios, report, seed, alias):
    need(
        report["model"] == alias and report.get("seed") == seed,
        "Phase alias/seed mismatch",
    )
    need(report["case_count"] == len(scenarios), "Full case denominator differs")
    policy = ReplayPolicy(report, len(scenarios), seed)
    replayed = json.loads(json.dumps(evaluate_model(scenarios, policy)))
    need(not policy.pending, "Unconsumed raw responses")
    for field in CANONICAL_FIELDS:
        need(report[field] == replayed[field], "Canonical replay mismatch: " + field)
    return replayed
