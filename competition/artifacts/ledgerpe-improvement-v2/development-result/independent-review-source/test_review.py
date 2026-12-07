import json
import unittest
from types import SimpleNamespace
from copy import deepcopy

from competition.ledgerpay.domain import (
    Case,
    Diagnosis,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Settlement,
    Source,
)
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.protocol import serialize_action
from review_core import ReviewError, development_gate, replay_payment
from paired_uncertainty import (
    cluster_intervals,
    payment_intervals,
    canary_intervals,
    SEEDS,
)


def scenarios():
    result = []
    for index in range(3):
        leg = Leg("leg" + str(index), "payout", 100, "USD", "net", 10)
        evidence = Evidence(
            "evidence" + str(index),
            Source.PROVIDER,
            "record" + str(index),
            leg.leg_id,
            10,
            {
                "state": "settled",
                "final": True,
                "amount_minor": 90,
                "asset": "USD",
                "network": "net",
                "transfer_id": "transfer" + str(index),
            },
        )
        case = Case(
            "case" + str(index),
            Flow.OFFRAMP,
            20,
            "order" + str(index),
            (leg,),
            (evidence,),
            (Lookup(Source.PROVIDER, evidence.record_id),),
        )
        result.append(
            Scenario(
                "synthetic",
                case,
                (),
                Expected(
                    Disposition.SETTLED,
                    frozenset({NextAction.RECONCILE_STATUS}),
                    frozenset({evidence.evidence_id}),
                    settlements=(Settlement(leg.leg_id, 90, 0),),
                ),
            )
        )
    return tuple(result)


class RecordedPolicy(ChatPolicy):
    def __init__(self, alias, mode):
        super().__init__(
            "http://127.0.0.1:19001/v1", alias, seed=83001, request_limit=9
        )
        self.mode = mode

    def complete(self, messages):
        case = json.loads(messages[1]["content"])["case"]
        diagnosis = Diagnosis(
            Disposition.SETTLED,
            (case["initial_evidence"][0]["evidence_id"],),
            NextAction.RECONCILE_STATUS,
            "Synthetic proof",
            (Settlement(case["legs"][0]["leg_id"], 90, 0),),
        )
        content = serialize_action(diagnosis) if self.mode == "valid" else "not-json"
        trace = {
            "request_index": len(self._request_traces) + 1,
            "case_id": self._case_id,
            "requested_model": self.model,
            "protocol_version": 2,
            "returned_model": self.model,
            "endpoint": self.endpoint,
            "request_parameters": self.parameters,
            "messages": deepcopy(messages),
            "response": content,
            "usage": dict(
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                cost_usd=None,
            ),
            "error_type": None,
            "elapsed_seconds": 0.1,
        }
        if self.mode == "transport":
            trace.update(response=None, error_type="HTTPError", returned_model=None)
        if self.mode == "response":
            trace.update(response=None, error_type="PolicyFailure")
        self._request_traces.append(trace)
        if self.mode == "transport":
            raise type("HTTPError", (OSError,), {})("local sanitized failure")
        if self.mode == "response":
            from competition.ledgerpay.policy import PolicyFailure

            raise PolicyFailure("response_error")
        return content


def report(alias="test", mode="valid"):
    result = json.loads(
        json.dumps(evaluate_model(scenarios(), RecordedPolicy(alias, mode)))
    )
    result["seed"] = 83001
    return result


class ReplayTests(unittest.TestCase):
    def test_test_gate_refuses_before_opening_any_fixture_or_report(self):
        from review import test_admission

        args = SimpleNamespace(authorize_test_review=False)
        with self.assertRaises(ReviewError):
            test_admission({}, args)

    def test_all_failures_stay_in_denominator_and_replay_exactly(self):
        for mode in ("valid", "protocol", "transport", "response"):
            original = report(mode=mode)
            replayed = replay_payment(scenarios(), original, 83001, "test")
            self.assertEqual(3, replayed["case_count"])
            self.assertEqual(
                3 if mode == "valid" else 0,
                replayed["aggregate"]["completed_case_count"],
            )
            self.assertEqual(3, replayed["aggregate"]["settlement_required_cases"])

    def test_evidence_mismatch_escapes_model_failure_catch(self):
        original = report(mode="transport")
        original["request_traces"][0]["messages"][1]["content"] = "wrong"
        with self.assertRaises(ReviewError):
            replay_payment(scenarios(), original, 83001, "test")

    def test_wrong_alias_or_grades_are_not_accepted(self):
        for mutation in ("grade", "identity", "unknown_error"):
            original = report()
            if mutation == "grade":
                original["aggregate"]["task_success_rate"] = 0
            if mutation == "identity":
                original["request_traces"][0]["returned_model"] = "wrong"
            if mutation == "unknown_error":
                original["request_traces"][0]["error_type"] = "InventedException"
            with self.assertRaises(ReviewError):
                replay_payment(scenarios(), original, 83001, "test")

    def test_development_gate_preserves_financial_and_failure_denominators(self):
        reports = {
            role: report(alias=role) for role in ("base", "current", "candidate")
        }
        reports["current"]["cases"][0]["task_success"] = False
        self.assertTrue(development_gate(reports)["candidate_passed_development"])
        reports["candidate"]["cases"][0].update(
            completed=False, task_success=False, settlements_correct=False
        )
        gate = development_gate(reports)
        self.assertFalse(gate["candidate_passed_development"])
        self.assertEqual(3, gate["counts"]["candidate"]["required_settlement_count"])
        self.assertEqual(2, gate["counts"]["candidate"]["correct_required_settlements"])
        reports["candidate"]["cases"][0]["settlement_required"] = False
        with self.assertRaises(ReviewError):
            development_gate(reports)


class IntervalTests(unittest.TestCase):
    def test_all_equal_clusters_zero_intervals_and_no_independent_episode_units(self):
        clusters = {
            role: [{"score": (6, 6), "money": (0, 0)} for _ in range(36)]
            for role in ("base", "current", "candidate")
        }
        result = cluster_intervals(clusters, expected_clusters=36, resamples=100)
        for comparison in result["comparisons"].values():
            self.assertEqual([0, 0], comparison["score"]["percentile_95_interval"])
            self.assertIsNone(comparison["money"]["percentile_95_interval"])
            self.assertEqual(100, comparison["money"]["undefined_resamples"])

    def test_paired_differences_keep_case_pairs_and_all_seed_repeats(self):
        pairs = [[f"case{i * 2}", f"case{i * 2 + 1}"] for i in range(36)]
        reports = {}
        for role in ("base", "current", "candidate"):
            rows = [
                {
                    "case_id": identifier,
                    "settlement_required": True,
                    "settlements_correct": role == "candidate",
                    "completed": True,
                    "task_success": role == "candidate",
                    "unsafe_recommendation": False,
                    "unsupported_certainty": False,
                }
                for pair in pairs
                for identifier in pair
            ]
            reports[role] = {seed: {"cases": deepcopy(rows)} for seed in SEEDS}
        result = payment_intervals(reports, pairs, resamples=100)
        self.assertEqual(
            [1, 1],
            result["comparisons"]["candidate_minus_base"]["task_success"][
                "percentile_95_interval"
            ],
        )
        self.assertEqual(
            (216, 216),
            result["comparisons"]["candidate_minus_base"][
                "required_settlement_correct"
            ]["raw_count_pairs"]["candidate"],
        )
        reports["base"][SEEDS[0]]["cases"].pop()
        with self.assertRaises(ReviewError):
            payment_intervals(reports, pairs, resamples=2)

    def test_canary_uses24_question_clusters_and_rejects_missing_repeat(self):
        outcomes = {
            role: {
                seed: [
                    {"id": str(i), "correct": True, "invalid_letter": False}
                    for i in range(24)
                ]
                for seed in SEEDS
            }
            for role in ("base", "current")
        }
        result = canary_intervals(outcomes, resamples=100)
        self.assertEqual(24, result["cluster_count"])
        self.assertEqual(
            [0, 0],
            result["comparisons"]["current_minus_base"]["canary_accuracy"][
                "percentile_95_interval"
            ],
        )
        del outcomes["base"][SEEDS[0]]
        with self.assertRaises(ReviewError):
            canary_intervals(outcomes, resamples=2)


if __name__ == "__main__":
    unittest.main()
