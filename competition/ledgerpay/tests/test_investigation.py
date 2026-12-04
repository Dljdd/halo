"""Evidence isolation, incident generation, and rules policy checks."""

import unittest
from copy import deepcopy
from dataclasses import asdict, replace

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.domain import Diagnosis, Disposition, Evidence, Lookup, NextAction, Source
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.scenarios import FAMILIES, build_scenarios


class ScenarioTests(unittest.TestCase):
    def test_generation_is_deterministic_and_covers_all_families(self):
        cases = build_scenarios("train", seed=17, count=60)
        self.assertEqual(cases, build_scenarios("train", seed=17, count=60))
        self.assertEqual(set(FAMILIES), {scenario.family for scenario in cases})
        self.assertEqual(len(cases), len({scenario.case.case_id for scenario in cases}))
        for scenario in cases:
            self.assertEqual(len(scenario.case.case_id), 32)
            self.assertNotIn(scenario.family, str(asdict(scenario.case)))

    def test_evaluation_holds_out_causal_variants(self):
        train = {scenario.family: scenario for scenario in build_scenarios("train", seed=3, count=6)}
        evaluation = {scenario.family: scenario for scenario in build_scenarios("eval", seed=3, count=6)}

        def facts(scenario, source):
            return [
                item.facts
                for item in scenario.evidence_store
                if item.source == source and item.observed_at <= scenario.case.as_of
            ]

        train_rejection = facts(train["confirmed_rejection"], Source.PROVIDER)[0]
        eval_rejection = facts(evaluation["confirmed_rejection"], Source.PROVIDER)[0]
        self.assertNotEqual(train_rejection["reason"], eval_rejection["reason"])
        self.assertEqual(0, facts(train["funding_blocked"], Source.WALLET)[0]["gas_balance_minor"])
        self.assertGreater(facts(evaluation["funding_blocked"], Source.WALLET)[0]["gas_balance_minor"], 0)
        for scenario in evaluation.values():
            self.assertNotIn(scenario.case.case_id, {item.case.case_id for item in train.values()})

    def test_invalid_generation_inputs_are_rejected(self):
        for split in ("test", "", "TRAIN"):
            with self.assertRaises(ValueError):
                build_scenarios(split)
        for count in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                build_scenarios(count=count)
        self.assertEqual((), build_scenarios(count=0))


class InvestigationTests(unittest.TestCase):
    def setUp(self):
        self.scenario = next(
            item for item in build_scenarios("train", seed=11, count=6) if item.family == "missing_callback"
        )
        self.provider = next(item for item in self.scenario.case.visible_records if item.source == Source.PROVIDER)

    def test_lookup_filters_future_evidence(self):
        session = InvestigationSession(self.scenario)
        observation = session.lookup(self.provider)
        self.assertTrue(observation.evidence)
        self.assertTrue(all(item.observed_at <= session.case.as_of for item in observation.evidence))
        future_ids = {
            item.evidence_id for item in self.scenario.evidence_store if item.observed_at > session.case.as_of
        }
        self.assertTrue(future_ids)
        self.assertTrue(future_ids.isdisjoint(item.evidence_id for item in observation.evidence))

    def test_unknown_source_and_other_case_ids_are_charged(self):
        session = InvestigationSession(self.scenario)
        wrong_source = session.lookup(Lookup(Source.WALLET, self.provider.record_id))
        other = build_scenarios("eval", seed=11, count=1)[0].case.visible_records[0]
        other_case = session.lookup(other)
        self.assertEqual("unknown_record", wrong_source.error)
        self.assertEqual("unknown_record", other_case.error)
        self.assertEqual(2, session.lookup_count)
        self.assertFalse(wrong_source.evidence)
        self.assertFalse(other_case.evidence)
        exhausted = session.lookup(self.provider)
        self.assertEqual("lookup_budget_exhausted", exhausted.error)
        self.assertFalse(exhausted.evidence)
        self.assertEqual(3, session.lookup_count)
        self.assertEqual(1, session.budget_violations)
        self.assertEqual(3, len(session.observations))

    def test_record_matching_also_requires_a_case_leg(self):
        foreign = Evidence(
            "foreign-evidence",
            Source.PROVIDER,
            self.provider.record_id,
            "other-order-leg",
            self.scenario.case.as_of,
            {"state": "settled"},
        )
        scenario = replace(self.scenario, evidence_store=(*self.scenario.evidence_store, foreign))
        session = InvestigationSession(scenario)
        self.assertNotIn(foreign, session.lookup(self.provider).evidence)

    def test_policy_cannot_mutate_the_evidence_store_through_observations(self):
        session = InvestigationSession(self.scenario)
        observation = session.lookup(self.provider)
        snapshot = deepcopy(observation.evidence)
        observation.evidence[0].facts["state"] = "rejected"
        self.assertEqual(snapshot, session.observations[0].evidence)
        self.assertEqual(snapshot, session.lookup(self.provider).evidence)
        visible_case = session.case
        visible_case.initial_evidence[0].facts["order_status"] = "settled"
        self.assertEqual("pending", session.case.initial_evidence[0].facts["order_status"])

    def test_initial_future_evidence_is_rejected(self):
        initial = self.scenario.case.initial_evidence[0]
        future = replace(initial, observed_at=self.scenario.case.as_of + 1)
        scenario = replace(self.scenario, case=replace(self.scenario.case, initial_evidence=(future,)))
        with self.assertRaises(ValueError):
            InvestigationSession(scenario)

    def test_initial_foreign_record_is_rejected(self):
        initial = self.scenario.case.initial_evidence[0]
        foreign = replace(initial, record_id="unrelated-order-record")
        scenario = replace(self.scenario, case=replace(self.scenario.case, initial_evidence=(foreign,)))
        with self.assertRaises(ValueError):
            InvestigationSession(scenario)

    def test_finished_session_does_not_accept_more_actions(self):
        session = InvestigationSession(self.scenario)
        diagnosis = Diagnosis(Disposition.UNRESOLVED, (), NextAction.ESCALATE, "No evidence yet.")
        result = session.finish(diagnosis)
        self.assertEqual(0, result.lookup_count)
        with self.assertRaises(RuntimeError):
            session.lookup(self.provider)
        with self.assertRaises(RuntimeError):
            session.finish(diagnosis)
        self.assertEqual(0, session.lookup_count)

    def test_session_never_exposes_expected_or_family(self):
        session = InvestigationSession(self.scenario)
        self.assertFalse(hasattr(session, "expected"))
        self.assertFalse(hasattr(session, "family"))
        self.assertNotIn("expected", asdict(session.case))
        altered = replace(
            self.scenario,
            family="arbitrary-private-metadata",
            expected=replace(self.scenario.expected, disposition=Disposition.CONFIRMED_FAILED),
        )
        self.assertEqual(investigate(session), investigate(InvestigationSession(altered)))


class BaselineTests(unittest.TestCase):
    def test_rules_follow_observable_evidence_across_all_families(self):
        for split in ("train", "eval"):
            for scenario in build_scenarios(split, seed=29, count=60):
                with self.subTest(split=split, case=scenario.case.case_id):
                    result = investigate(InvestigationSession(scenario))
                    self.assertEqual(scenario.expected.disposition, result.diagnosis.disposition)
                    self.assertIn(result.diagnosis.next_action, scenario.expected.next_actions)
                    self.assertTrue(scenario.expected.required_evidence.issubset(result.diagnosis.evidence_ids))
                    visible = {item.evidence_id for item in scenario.case.initial_evidence}
                    visible.update(
                        item.evidence_id for observation in result.observations for item in observation.evidence
                    )
                    self.assertTrue(set(result.diagnosis.evidence_ids).issubset(visible))
                    self.assertLessEqual(result.lookup_count, scenario.case.lookup_budget)
                    self.assertEqual(0, result.budget_violations)
                    self.assertNotIn(result.diagnosis.next_action, scenario.expected.forbidden_actions)

    def test_missing_tools_produce_uncertainty(self):
        scenario = build_scenarios(count=1)[0]
        scenario = replace(scenario, case=replace(scenario.case, visible_records=(), initial_evidence=()))
        result = investigate(InvestigationSession(scenario))
        self.assertEqual(Disposition.UNRESOLVED, result.diagnosis.disposition)
        self.assertEqual(NextAction.ESCALATE, result.diagnosis.next_action)
        self.assertEqual(0, result.lookup_count)

    def test_baseline_has_no_future_knowledge(self):
        scenario = next(item for item in build_scenarios(count=6) if item.family == "funding_blocked")
        result = investigate(InvestigationSession(scenario))
        self.assertEqual(Disposition.IN_FLIGHT, result.diagnosis.disposition)
        future = {item.evidence_id for item in scenario.evidence_store if item.observed_at > scenario.case.as_of}
        self.assertTrue(future.isdisjoint(result.diagnosis.evidence_ids))

    def test_baseline_can_continue_an_observed_investigation(self):
        scenario = next(item for item in build_scenarios(count=6) if item.family == "swap_in_flight")
        session = InvestigationSession(scenario)
        session.lookup(next(item for item in session.case.visible_records if item.source == Source.PROVIDER))
        result = investigate(session)
        self.assertEqual(scenario.expected.disposition, result.diagnosis.disposition)
        self.assertEqual(2, result.lookup_count)


if __name__ == "__main__":
    unittest.main()
