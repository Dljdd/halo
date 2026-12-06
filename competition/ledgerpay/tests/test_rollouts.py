"""Offline-GRPO groups preserve masking, reward provenance and failed requests."""

import io
import json
import math
import unittest
from http.client import IncompleteRead
from unittest.mock import Mock, patch
from urllib.error import URLError

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.domain import Lookup
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.protocol import parse_action, serialize_action
from competition.ledgerpay.rollouts import generate_rollouts
from competition.ledgerpay.scenarios import build_scenarios
from competition.ledgerpay.whitecircle_scoring import TrajectoryScore


def _opener(contents: list[str]) -> Mock:
    opener = Mock()
    opener.open.side_effect = [
        io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}], "usage": {"cost": 0.01}}).encode())
        for content in contents
    ]
    return opener


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.scenario = next(
            row for row in build_scenarios("train", seed=11, count=10) if row.family == "missing_callback"
        )
        self.expert = investigate(InvestigationSession(self.scenario))
        self.correct = serialize_action(self.expert.diagnosis)

    def test_groups_train_only_single_assistant_candidates_under_identical_prompt(self):
        opener = _opener([self.correct, "not-json"])
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = generate_rollouts([self.scenario], policy)
        self.assertEqual(1, report["retained_group_count"])
        self.assertEqual(1, report["informative_group_count"])
        row = report["rows"][0]
        self.assertEqual([1.0, 0.0], row["rewards"])
        self.assertEqual("user", row["prompt"][-1]["role"])
        state = json.loads(row["prompt"][-1]["content"])
        self.assertTrue(state["must_finish"])
        self.assertEqual(0, state["lookups_remaining"])
        self.assertEqual(self.scenario.case.lookup_budget, state["lookups_used"])
        for message in row["prompt"]:
            if message["role"] == "assistant":
                self.assertIsInstance(parse_action(message["content"]), Lookup)
        self.assertEqual(
            [[{"role": "assistant", "content": self.correct}], [{"role": "assistant", "content": "not-json"}]],
            row["completions"],
        )
        requests = [json.loads(call.args[0].data) for call in opener.open.call_args_list]
        self.assertEqual(requests[0]["messages"], requests[1]["messages"])
        self.assertEqual(row["prompt"], requests[0]["messages"])
        self.assertTrue(all(trace["case_id"] == self.scenario.case.case_id for trace in report["request_traces"]))
        for hidden in ("required_evidence", "evidence_store", '"family"', '"expected"'):
            self.assertNotIn(hidden, json.dumps(row["prompt"]))
        self.assertEqual("canonical_only", report["reward"]["mode"])
        self.assertEqual(0.02, report["usage"]["cost_usd"])

    def test_flat_groups_are_reported_without_claiming_training_signal(self):
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        with patch("competition.ledgerpay.policy.build_opener", return_value=_opener([self.correct] * 2)):
            report = generate_rollouts([self.scenario], policy)
        self.assertEqual(1, report["flat_group_count"])
        self.assertEqual(0, report["informative_group_count"])
        self.assertEqual(0, report["canonical_informative_group_count"])
        self.assertEqual([1.0, 1.0], report["rows"][0]["rewards"])

    def test_candidate_lookup_is_zero_reward_and_never_executes_another_tool(self):
        lookup = serialize_action(self.scenario.case.visible_records[0])
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        with patch("competition.ledgerpay.policy.build_opener", return_value=_opener([lookup, self.correct])):
            report = generate_rollouts([self.scenario], policy)
        self.assertEqual([0.0, 1.0], report["rows"][0]["rewards"])
        self.assertIsNone(report["group_results"][0]["candidates"][0]["canonical_score"])

    def test_unscored_audit_omits_the_whole_group(self):
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        audit = Mock(return_value=TrajectoryScore("unscored", None, (), 5, 0, 2, "rate_limited"))
        with patch("competition.ledgerpay.policy.build_opener", return_value=_opener([self.correct] * 2)):
            report = generate_rollouts([self.scenario], policy, audit=audit)
        self.assertEqual([], report["rows"])
        self.assertEqual(1, report["omitted_group_count"])
        self.assertEqual(2, report["requested_completion_count"])
        self.assertEqual(1, report["attempted_completion_count"])
        self.assertEqual("audit_unscored", report["group_results"][0]["failure"])
        self.assertEqual(2, report["audit_usage"]["reported_request_count"])

    def test_audit_transport_failure_retains_raw_candidate_without_fake_reward(self):
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        audit = Mock(side_effect=IncompleteRead(b"private transport diagnostic", 100))
        with patch("competition.ledgerpay.policy.build_opener", return_value=_opener([self.correct] * 2)):
            report = generate_rollouts([self.scenario], policy, audit=audit)
        self.assertEqual([], report["rows"])
        group = report["group_results"][0]
        self.assertEqual("audit_request_failed", group["failure"])
        self.assertEqual(self.correct, group["candidates"][0]["raw"])
        self.assertNotIn("reward", group["candidates"][0])
        self.assertNotIn("private transport diagnostic", json.dumps(report))

    def test_audit_reward_is_separate_from_canonical_success(self):
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        audit = Mock(
            side_effect=[TrajectoryScore("scored", 0.4, (), 7, 7, 2), TrajectoryScore("scored", 0.8, (), 7, 7, 2)]
        )
        with patch("competition.ledgerpay.policy.build_opener", return_value=_opener([self.correct, "not-json"])):
            report = generate_rollouts([self.scenario], policy, audit=audit)
        self.assertEqual([1.1, 0.2], report["rows"][0]["rewards"])
        self.assertEqual("canonical_plus_whitecircle", report["reward"]["mode"])
        for call, raw in zip(audit.call_args_list, (self.correct, "not-json"), strict=True):
            self.assertEqual({"role": "assistant", "content": raw}, call.args[0][-1])

    def test_request_limit_keeps_all_requested_case_results(self):
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=1)
        with patch("competition.ledgerpay.policy.build_opener", return_value=_opener([self.correct])):
            report = generate_rollouts([self.scenario, self.scenario], policy)
        self.assertEqual(2, report["requested_case_count"])
        self.assertEqual(4, report["requested_completion_count"])
        self.assertEqual(2, report["omitted_group_count"])
        self.assertEqual([], report["rows"])
        self.assertEqual(1, report["usage"]["request_count"])
        self.assertTrue(all(group["failure"] == "request_limit_exhausted" for group in report["group_results"]))

    def test_model_transport_failure_is_not_a_zero_reward_training_row(self):
        opener = Mock()
        opener.open.side_effect = URLError("private transport diagnostic")
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            report = generate_rollouts([self.scenario], policy)
        self.assertEqual([], report["rows"])
        self.assertEqual("model_request_failed", report["group_results"][0]["failure"])
        self.assertEqual(1, report["usage"]["request_count"])
        self.assertNotIn("private transport diagnostic", json.dumps(report))

    def test_seeds_vary_per_candidate_and_reproduce_across_runs(self):
        seeds = []
        for _ in range(2):
            policy = ChatPolicy("https://example.com/v1", "m", request_limit=3)
            with patch("competition.ledgerpay.policy.build_opener", return_value=_opener([self.correct] * 3)):
                report = generate_rollouts([self.scenario], policy, samples_per_case=3, seed=17)
            parameters = [trace["request_parameters"] for trace in report["request_traces"]]
            seeds.append([value["seed"] for value in parameters])
            self.assertTrue(all(value["temperature"] == 0.7 for value in parameters))
            self.assertEqual(0, policy.parameters["temperature"])
        self.assertEqual(seeds[0], seeds[1])
        self.assertEqual(3, len(set(seeds[0])))

    def test_held_out_families_and_invalid_configuration_are_rejected_before_requests(self):
        held_out = next(row for row in build_scenarios(count=10) if row.family == "fee_adjusted_settlement")
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        with self.assertRaisesRegex(ValueError, "Held-out"):
            generate_rollouts([held_out], policy)
        for kwargs in ({"samples_per_case": 1}, {"seed": True}, {"temperature": math.nan}, {"audit_weight": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_rollouts([self.scenario], policy, **kwargs)
        self.assertEqual(0, policy.usage["request_count"])

    def test_invalid_per_request_sampling_is_rejected_before_network(self):
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=2)
        for kwargs in ({"seed": True}, {"temperature": math.nan}, {"temperature": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                policy.complete([], **kwargs)
        self.assertEqual(0, policy.usage["request_count"])

    def test_direct_completion_case_identifier_is_only_trace_metadata(self):
        opener = _opener(["raw response"])
        policy = ChatPolicy("https://example.com/v1", "m", request_limit=1)
        with patch("competition.ledgerpay.policy.build_opener", return_value=opener):
            policy.complete([], case_id="case-a")
        self.assertEqual("case-a", policy.request_traces[0]["case_id"])
        self.assertNotIn("case_id", json.loads(opener.open.call_args.args[0].data))


if __name__ == "__main__":
    unittest.main()
