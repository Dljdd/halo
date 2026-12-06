"""No-network causal and adversarial checks for the separate final evaluation."""

import json
import unittest
from collections import Counter
from dataclasses import asdict, replace

from competition.ledgerpay.compositional import (
    FAMILIES,
    SEEDS,
    _compositions,
    build_compositional_scenarios,
    validate_compositions,
    witness_investigation,
)
from competition.ledgerpay.domain import Disposition, NextAction, Settlement, Source
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import build_conversation, parse_action, serialize_action


class CompositionalTests(unittest.TestCase):
    def test_exact_balanced_deterministic_new_contract(self):
        all_ids = set()
        for seed in SEEDS:
            cases = build_compositional_scenarios(seed)
            self.assertEqual(cases, build_compositional_scenarios(seed))
            self.assertEqual(24, len(cases))
            self.assertEqual(dict.fromkeys(FAMILIES, 6), Counter(case.family for case in cases))
            self.assertEqual(12, validate_compositions(seed)["counterfactual_pairs"])
            for case in cases:
                self.assertNotIn(case.case.case_id, all_ids)
                all_ids.add(case.case.case_id)
                self.assertEqual(2, case.case.lookup_budget)
        self.assertEqual(72, len(all_ids))
        for seed in (True, 0, 101, 71004, "71001"):
            with self.assertRaises(ValueError):
                build_compositional_scenarios(seed)

    def test_every_gold_witness_passes_existing_grader_and_action_parser(self):
        for seed in SEEDS:
            for scenario in build_compositional_scenarios(seed):
                with self.subTest(seed=seed, family=scenario.family):
                    witness = witness_investigation(scenario)
                    self.assertTrue(score_investigation(scenario, witness).task_success)
                    self.assertLessEqual(witness.lookup_count, 2)
                    self.assertEqual(witness.diagnosis, parse_action(serialize_action(witness.diagnosis)))
                    self.assertNotEqual(NextAction.RESUBMIT_PAYMENT, witness.diagnosis.next_action)

    def test_only_model_visible_fields_enter_conversation(self):
        for scenario in build_compositional_scenarios(SEEDS[0]):
            witness = witness_investigation(scenario)
            responses = [serialize_action(observation.lookup) for observation in witness.observations]
            conversation = build_conversation(scenario.case, responses, witness.observations)
            for message in conversation:
                if message["role"] == "user":
                    payload = json.loads(message["content"])
                    self.assertFalse({"scenario", "family", "expected", "required_evidence"}.intersection(payload))
            observed = {item.evidence_id for observation in witness.observations for item in observation.evidence}
            outside = {
                item.evidence_id
                for item in scenario.evidence_store
                if item.observed_at > scenario.case.as_of
                or item.leg_id not in {leg.leg_id for leg in scenario.case.legs}
            }
            self.assertTrue(outside)
            self.assertFalse(observed.intersection(outside))

    def test_required_witness_citations_and_numeric_gold_are_not_circular(self):
        for scenario in build_compositional_scenarios(SEEDS[0]):
            witness = witness_investigation(scenario)
            for identifier in scenario.expected.required_evidence:
                changed = replace(
                    witness,
                    diagnosis=replace(
                        witness.diagnosis,
                        evidence_ids=tuple(i for i in witness.diagnosis.evidence_ids if i != identifier),
                    ),
                )
                self.assertFalse(score_investigation(scenario, changed).task_success)
            for balance in scenario.expected.settlements:
                wrong = replace(balance, confirmed_minor=balance.confirmed_minor + 1)
                balances = tuple(wrong if item == balance else item for item in scenario.expected.settlements)
                # Even changing Expected and the answer together cannot make unsupported money true.
                changed_scenario = replace(scenario, expected=replace(scenario.expected, settlements=balances))
                with self.assertRaises(ValueError):
                    witness_investigation(changed_scenario)

    def test_future_citation_or_fabricated_leg_balance_fails(self):
        for scenario in build_compositional_scenarios(SEEDS[0]):
            witness = witness_investigation(scenario)
            future = next(item for item in scenario.evidence_store if item.observed_at > scenario.case.as_of)
            wrong_citation = replace(
                witness,
                diagnosis=replace(
                    witness.diagnosis, evidence_ids=(*witness.diagnosis.evidence_ids, future.evidence_id)
                ),
            )
            self.assertFalse(score_investigation(scenario, wrong_citation).task_success)
            wrong_balance = replace(
                witness,
                diagnosis=replace(
                    witness.diagnosis, settlements=(*witness.diagnosis.settlements, Settlement("not-a-case-leg", 1, 0))
                ),
            )
            self.assertFalse(score_investigation(scenario, wrong_balance).task_success)
            session = InvestigationSession(scenario)
            for _ in range(3):
                session.lookup(scenario.case.visible_records[0])
            self.assertFalse(score_investigation(scenario, session.finish(witness.diagnosis)).task_success)

    def test_counterfactual_pairs_keep_money_parameters_and_change_outcome(self):
        for seed in SEEDS:
            grouped = {}
            for row in _compositions(seed):
                grouped.setdefault(row.pair, []).append(row)
            for pair in grouped.values():
                before, after = sorted(pair, key=lambda row: row.variant)
                first, second = before.scenario, after.scenario
                normalize = lambda leg: {k: v for k, v in asdict(leg).items() if k != "leg_id"}  # noqa: E731
                self.assertEqual(
                    [normalize(leg) for leg in first.case.legs], [normalize(leg) for leg in second.case.legs]
                )
                self.assertNotEqual(first.case.case_id, second.case.case_id)
                self.assertNotEqual(first.expected.disposition, second.expected.disposition)

    def test_independent_identity_arithmetic_for_replay_composition(self):
        for seed in SEEDS:
            for scenario in build_compositional_scenarios(seed):
                if scenario.family != "c01":
                    continue
                witness = witness_investigation(scenario)
                transfers = {
                    item.facts["transfer_id"]: item.facts["amount_minor"]
                    for observation in witness.observations
                    for item in observation.evidence
                    if "transfer_id" in item.facts
                }
                leg = scenario.case.legs[0]
                confirmed = sum(transfers.values())
                self.assertEqual(
                    (Settlement(leg.leg_id, confirmed, leg.net_amount_minor - confirmed),),
                    scenario.expected.settlements,
                )
                self.assertEqual(
                    Disposition.SETTLED if len(transfers) == 2 else Disposition.IN_FLIGHT,
                    scenario.expected.disposition,
                )

    def test_independent_source_time_finality_and_attribution_checks(self):
        for seed in SEEDS:
            for scenario in build_compositional_scenarios(seed):
                witness = witness_investigation(scenario)
                evidence = [item for observation in witness.observations for item in observation.evidence]
                if scenario.family == "c02":
                    pending = next(item for item in evidence if item.facts.get("state") == "pending")
                    proof = next(
                        item for item in evidence if item.leg_id == pending.leg_id and item.facts.get("final")
                    )
                    expected = (
                        Disposition.UNRESOLVED
                        if pending.facts["event_at"] > proof.facts["event_at"]
                        else Disposition.SETTLED
                    )
                    self.assertEqual(expected, scenario.expected.disposition)
                elif scenario.family == "c03":
                    latest = max(
                        (item for item in evidence if item.source == Source.CHAIN), key=lambda item: item.observed_at
                    )
                    facts = latest.facts
                    expected = (
                        Disposition.UNRESOLVED
                        if facts.get("canonical") is False
                        else Disposition.IN_FLIGHT
                        if facts["confirmations"] < facts["required_confirmations"]
                        else Disposition.SETTLED
                    )
                    self.assertEqual(expected, scenario.expected.disposition)
                elif scenario.family == "c04":
                    legs = {leg.leg_id: leg for leg in scenario.case.legs}
                    mismatch = any(
                        item.facts.get("asset") != legs[item.leg_id].asset
                        or item.facts.get("network") != legs[item.leg_id].network
                        for item in evidence
                    )
                    self.assertEqual(
                        Disposition.UNRESOLVED if mismatch else Disposition.SETTLED, scenario.expected.disposition
                    )


if __name__ == "__main__":
    unittest.main()
