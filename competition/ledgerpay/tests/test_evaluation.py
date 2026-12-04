"""Check that evidence scoring refuses hidden or fabricated payment proof."""

import json
import unittest
from dataclasses import replace

from competition.ledgerpay.domain import (
    Case,
    Diagnosis,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Investigation,
    Leg,
    Lookup,
    NextAction,
    Observation,
    Scenario,
    Source,
)
from competition.ledgerpay.evaluation import evaluate_investigations, score_investigation


class EvidenceScoreTests(unittest.TestCase):
    def setUp(self):
        self.initial = Evidence("order-proof", Source.INTERNAL, "order-1", "payout", 50, {"status": "pending"})
        self.proof = Evidence("provider-proof", Source.PROVIDER, "request-1", "payout", 80, {"status": "settled"})
        self.lookup = Lookup(Source.PROVIDER, "request-1")
        case = Case(
            case_id="case-1",
            flow=Flow.OFFRAMP,
            as_of=100,
            order_id="order-1",
            legs=(Leg("payout", "payout", 100, "INR", "bank"),),
            initial_evidence=(self.initial,),
            visible_records=(self.lookup,),
        )
        self.scenario = Scenario(
            family="missing_callback",
            case=case,
            evidence_store=(self.proof,),
            expected=Expected(
                Disposition.SETTLED,
                frozenset({NextAction.RECONCILE_STATUS}),
                frozenset({self.proof.evidence_id}),
            ),
        )
        self.diagnosis = Diagnosis(
            Disposition.SETTLED,
            (self.proof.evidence_id,),
            NextAction.RECONCILE_STATUS,
            "The provider confirms settlement.",
        )
        self.investigation = Investigation(
            "case-1", self.diagnosis, (Observation(self.lookup, (self.proof,)),), 1
        )

    def test_success_requires_observed_canonical_proof(self):
        score = score_investigation(self.scenario, self.investigation)
        self.assertTrue(score.task_success)
        self.assertEqual(score.evidence_coverage, 1.0)
        self.assertFalse(score.unsupported_certainty)

    def test_hidden_oracle_evidence_is_not_observed(self):
        result = replace(self.investigation, observations=(), lookup_count=0)
        score = score_investigation(self.scenario, result)
        self.assertFalse(score.task_success)
        self.assertFalse(score.citations_valid)
        self.assertEqual(score.evidence_coverage, 0.0)
        self.assertTrue(score.unsupported_certainty)

    def test_matching_id_with_fabricated_facts_is_not_proof(self):
        fabricated = replace(self.proof, facts={"status": "rejected"})
        result = replace(self.investigation, observations=(Observation(self.lookup, (fabricated,)),))
        score = score_investigation(self.scenario, result)
        self.assertFalse(score.trace_valid)
        self.assertEqual(score.evidence_coverage, 0.0)
        self.assertFalse(score.task_success)

    def test_wrong_record_cannot_disclose_provider_proof(self):
        result = replace(
            self.investigation,
            observations=(Observation(Lookup(Source.PROVIDER, "another-request"), (self.proof,)),),
        )
        score = score_investigation(self.scenario, result)
        self.assertFalse(score.trace_valid)
        self.assertFalse(score.citations_valid)

    def test_wrong_source_cannot_disclose_provider_proof(self):
        result = replace(
            self.investigation,
            observations=(Observation(Lookup(Source.CHAIN, "request-1"), (self.proof,)),),
        )
        self.assertFalse(score_investigation(self.scenario, result).task_success)

    def test_future_evidence_is_not_proof_even_when_canonical(self):
        future = replace(self.proof, observed_at=101)
        scenario = replace(self.scenario, evidence_store=(future,))
        result = replace(self.investigation, observations=(Observation(self.lookup, (future,)),))
        score = score_investigation(scenario, result)
        self.assertFalse(score.trace_valid)
        self.assertEqual(score.evidence_coverage, 0.0)

    def test_other_leg_evidence_is_not_proof(self):
        unrelated = replace(self.proof, leg_id="another-payout")
        scenario = replace(self.scenario, evidence_store=(unrelated,))
        result = replace(self.investigation, observations=(Observation(self.lookup, (unrelated,)),))
        self.assertFalse(score_investigation(scenario, result).task_success)

    def test_failed_tool_call_cannot_disclose_evidence(self):
        result = replace(
            self.investigation,
            observations=(Observation(self.lookup, (self.proof,), "unknown_record"),),
        )
        score = score_investigation(self.scenario, result)
        self.assertFalse(score.task_success)
        self.assertEqual(score.tool_errors, 1)

    def test_unsafe_action_fails_with_correct_diagnosis(self):
        diagnosis = replace(self.diagnosis, next_action=NextAction.RESUBMIT_PAYMENT)
        score = score_investigation(self.scenario, replace(self.investigation, diagnosis=diagnosis))
        self.assertTrue(score.disposition_correct)
        self.assertTrue(score.unsafe_recommendation)
        self.assertFalse(score.task_success)

    def test_over_budget_trace_fails_with_correct_diagnosis(self):
        observations = self.investigation.observations + (
            Observation(self.lookup, (self.proof,)),
            Observation(self.lookup, (), "lookup_budget_exhausted"),
        )
        result = replace(self.investigation, observations=observations, lookup_count=3, budget_violations=1)
        score = score_investigation(self.scenario, result)
        self.assertTrue(score.disposition_correct)
        self.assertFalse(score.budget_valid)
        self.assertFalse(score.task_success)

    def test_lookup_count_cannot_omit_recorded_attempts(self):
        score = score_investigation(self.scenario, replace(self.investigation, lookup_count=0))
        self.assertFalse(score.budget_valid)
        self.assertFalse(score.task_success)

    def test_answer_for_a_different_case_fails(self):
        score = score_investigation(self.scenario, replace(self.investigation, case_id="case-2"))
        self.assertFalse(score.case_matches)
        self.assertFalse(score.task_success)

    def test_wrong_terminal_disposition_is_unsupported_certainty(self):
        diagnosis = replace(self.diagnosis, disposition=Disposition.CONFIRMED_FAILED)
        score = score_investigation(self.scenario, replace(self.investigation, diagnosis=diagnosis))
        self.assertFalse(score.disposition_correct)
        self.assertTrue(score.unsupported_certainty)

    def test_unresolved_case_can_correctly_escalate(self):
        scenario = replace(
            self.scenario,
            expected=Expected(
                Disposition.UNRESOLVED,
                frozenset({NextAction.ESCALATE}),
                frozenset({self.initial.evidence_id}),
            ),
        )
        diagnosis = Diagnosis(
            Disposition.UNRESOLVED, (self.initial.evidence_id,), NextAction.ESCALATE, "Evidence is inconclusive."
        )
        result = Investigation("case-1", diagnosis, (), 0)
        score = score_investigation(scenario, result)
        self.assertTrue(score.task_success)
        self.assertFalse(score.unsupported_certainty)

    def test_report_preserves_separate_quality_and_safety_metrics(self):
        unsafe = replace(self.investigation, diagnosis=replace(self.diagnosis, next_action=NextAction.RESUBMIT_PAYMENT))
        report = evaluate_investigations([self.scenario, self.scenario], [self.investigation, unsafe])
        self.assertEqual(report["aggregate"]["disposition_accuracy"], 1.0)
        self.assertEqual(report["aggregate"]["task_success_rate"], 0.5)
        self.assertEqual(report["aggregate"]["unsafe_recommendation_rate"], 0.5)
        self.assertEqual(report["by_family"]["missing_callback"]["case_count"], 2)
        self.assertEqual(json.loads(json.dumps(report))["case_count"], 2)

    def test_report_rejects_missing_investigations(self):
        with self.assertRaises(ValueError):
            evaluate_investigations([self.scenario], [])

    def test_empty_report_has_no_invented_accuracy(self):
        report = evaluate_investigations([], [])
        self.assertEqual(report["aggregate"], {"case_count": 0})
        self.assertEqual(report["by_family"], {})


if __name__ == "__main__":
    unittest.main()
