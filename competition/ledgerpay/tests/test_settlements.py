"""Settlement arithmetic, duplicate evidence and source-event ordering."""

import unittest
from dataclasses import replace

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.domain import Disposition, Leg, Lookup, NextAction, Settlement, Source
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.scenarios import FAMILIES, build_scenarios


def scenario_for(family, split="train", seed=7):
    for offset in range(32):
        scenario = next(row for row in build_scenarios(split, seed + offset, len(FAMILIES)) if row.family == family)
        if (
            family not in {"partial_settlement", "fee_adjusted_settlement", "reordered_webhooks"}
            or scenario.expected.settlements
        ):
            return scenario
    raise AssertionError("No supported-balance test fixture was generated")


class SettlementValueTests(unittest.TestCase):
    def test_fee_is_explicit_and_net_uses_integer_minor_units(self):
        leg = Leg("payout", "payout", 10001, "USD_STABLE_A", "network_a", 103)
        self.assertEqual(9898, leg.net_amount_minor)
        self.assertEqual(0, replace(leg, fee_minor=10001).net_amount_minor)

    def test_invalid_fee_and_gross_values_are_rejected(self):
        for amount, fee in ((True, 0), (100, True), (100.0, 0), (100, 0.5), (-1, 0), (100, -1), (100, 101)):
            with self.subTest(amount=amount, fee=fee), self.assertRaises(ValueError):
                Leg("payout", "payout", amount, "USD_STABLE_A", "network_a", fee)

    def test_settlement_rejects_boolean_fractional_and_negative_amounts(self):
        for confirmed, remaining in ((True, 1), (1, False), (-1, 1), (1, -1), (1.5, 0)):
            with self.subTest(confirmed=confirmed, remaining=remaining), self.assertRaises(ValueError):
                Settlement("payout", confirmed, remaining)


class OperationalIncidentTests(unittest.TestCase):
    def test_financial_family_shape_does_not_determine_disposition(self):
        cases = build_scenarios("train", seed=43, count=600)
        for family in ("partial_settlement", "fee_adjusted_settlement", "reordered_webhooks"):
            dispositions = {row.expected.disposition for row in cases if row.family == family}
            self.assertIn(Disposition.UNRESOLVED, dispositions)
            self.assertTrue(dispositions & {Disposition.SETTLED, Disposition.IN_FLIGHT})
        for scenario in cases:
            if scenario.family in {"partial_settlement", "fee_adjusted_settlement", "reordered_webhooks"}:
                result = investigate(InvestigationSession(scenario))
                self.assertTrue(score_investigation(scenario, result).task_success)

    def test_partial_settlement_reports_confirmed_and_remaining_amounts(self):
        for split in ("train", "eval"):
            scenario = scenario_for("partial_settlement", split)
            result = investigate(InvestigationSession(scenario))
            summary = result.diagnosis.settlements[0]
            self.assertEqual(Disposition.IN_FLIGHT, result.diagnosis.disposition)
            self.assertGreater(summary.confirmed_minor, 0)
            self.assertGreater(summary.remaining_minor, 0)
            self.assertEqual(scenario.case.legs[0].net_amount_minor, summary.confirmed_minor + summary.remaining_minor)
            self.assertTrue(score_investigation(scenario, result).task_success)

    def test_duplicate_transfer_receipts_are_not_counted_as_new_money(self):
        scenario = scenario_for("partial_settlement", "eval")
        receipts = [
            item for item in scenario.evidence_store if item.source == Source.PROVIDER and "transfer_id" in item.facts
        ]
        self.assertGreater(len(receipts), len({item.facts["transfer_id"] for item in receipts}))
        result = investigate(InvestigationSession(scenario))
        unique = {item.facts["transfer_id"]: item.facts["amount_minor"] for item in receipts}
        self.assertEqual(sum(unique.values()), result.diagnosis.settlements[0].confirmed_minor)

    def test_fee_adjusted_receipt_is_compared_with_net_instead_of_gross(self):
        scenario = scenario_for("fee_adjusted_settlement", "eval")
        result = investigate(InvestigationSession(scenario))
        leg = scenario.case.legs[0]
        self.assertGreater(leg.fee_minor, 0)
        self.assertEqual(Disposition.SETTLED, result.diagnosis.disposition)
        self.assertEqual((Settlement(leg.leg_id, leg.amount_minor - leg.fee_minor, 0),), result.diagnosis.settlements)
        self.assertTrue(score_investigation(scenario, result).task_success)

    def test_receipt_overpaying_fee_adjusted_net_is_not_marked_settled(self):
        scenario = scenario_for("fee_adjusted_settlement")
        leg = scenario.case.legs[0]
        store = tuple(
            replace(item, facts={**item.facts, "amount_minor": leg.amount_minor})
            if "transfer_id" in item.facts
            else item
            for item in scenario.evidence_store
        )
        result = investigate(InvestigationSession(replace(scenario, evidence_store=store)))
        self.assertEqual(Disposition.UNRESOLVED, result.diagnosis.disposition)
        self.assertFalse(result.diagnosis.settlements)

    def test_delayed_old_pending_webhooks_do_not_reverse_settlement(self):
        scenario = scenario_for("reordered_webhooks", "eval")
        result = investigate(InvestigationSession(scenario))
        self.assertEqual(Disposition.SETTLED, result.diagnosis.disposition)
        self.assertEqual(0, result.diagnosis.settlements[0].remaining_minor)
        self.assertTrue(score_investigation(scenario, result).task_success)

    def test_record_and_arrival_order_do_not_replace_source_event_time(self):
        scenario = scenario_for("reordered_webhooks", "eval")
        now = scenario.case.as_of
        changed = []
        for index, item in enumerate(reversed(scenario.evidence_store)):
            changed.append(
                replace(item, observed_at=now - index - 1)
                if item.source == Source.PROVIDER and item.observed_at <= now
                else item
            )
        changed_scenario = replace(scenario, evidence_store=tuple(changed))
        result = investigate(InvestigationSession(changed_scenario))
        self.assertEqual(Disposition.SETTLED, result.diagnosis.disposition)
        self.assertTrue(score_investigation(changed_scenario, result).task_success)

    def test_same_transfer_id_with_conflicting_amounts_is_unresolved(self):
        scenario = scenario_for("reordered_webhooks")
        receipt = next(
            item for item in scenario.evidence_store if item.facts.get("kind") == "webhook" and item.facts.get("final")
        )
        corrupted = replace(receipt, facts={**receipt.facts, "amount_minor": receipt.facts["amount_minor"] - 1})
        store = tuple(corrupted if item == receipt else item for item in scenario.evidence_store)
        result = investigate(InvestigationSession(replace(scenario, evidence_store=store)))
        self.assertEqual(Disposition.UNRESOLVED, result.diagnosis.disposition)

    def test_final_rejection_cannot_coexist_with_confirmed_provider_movement(self):
        scenario = scenario_for("fee_adjusted_settlement")
        proof = next(item for item in scenario.evidence_store if "transfer_id" in item.facts)
        rejection = replace(
            proof,
            evidence_id="final-rejection",
            observed_at=scenario.case.as_of - 1,
            facts={"state": "rejected", "final": True, "accepted": False},
        )
        changed = replace(scenario, evidence_store=(*scenario.evidence_store, rejection))
        result = investigate(InvestigationSession(changed))
        self.assertEqual(Disposition.UNRESOLVED, result.diagnosis.disposition)
        self.assertEqual(NextAction.VERIFY_PROVIDER_HISTORY, result.diagnosis.next_action)
        self.assertFalse(result.diagnosis.settlements)

    def test_partial_provider_total_must_agree_with_unique_transfer_sum(self):
        scenario = scenario_for("partial_settlement")
        store = tuple(
            replace(item, facts={**item.facts, "remaining_minor": item.facts["remaining_minor"] + 1})
            if item.facts.get("state") == "partial"
            else item
            for item in scenario.evidence_store
        )
        result = investigate(InvestigationSession(replace(scenario, evidence_store=store)))
        self.assertEqual(Disposition.UNRESOLVED, result.diagnosis.disposition)
        self.assertFalse(result.diagnosis.settlements)

    def test_wrong_asset_or_network_cannot_support_partial_balance(self):
        scenario = scenario_for("partial_settlement")
        for field, value in (("asset", "OTHER_ASSET"), ("network", "foreign_network")):
            store = tuple(
                replace(item, facts={**item.facts, field: value}) if "transfer_id" in item.facts else item
                for item in scenario.evidence_store
            )
            result = investigate(InvestigationSession(replace(scenario, evidence_store=store)))
            self.assertEqual(Disposition.UNRESOLVED, result.diagnosis.disposition)

    def test_reorg_invalidates_old_final_receipt(self):
        scenario = scenario_for("chain_reorg", "eval")
        result = investigate(InvestigationSession(scenario))
        self.assertEqual(Disposition.UNRESOLVED, result.diagnosis.disposition)
        self.assertEqual(NextAction.VERIFY_CHAIN_FINALITY, result.diagnosis.next_action)
        self.assertFalse(result.diagnosis.settlements)
        self.assertTrue(score_investigation(scenario, result).task_success)

    def test_reorg_after_cutoff_does_not_change_current_observable_state(self):
        scenario = scenario_for("chain_reorg")
        store = tuple(
            replace(item, observed_at=scenario.case.as_of + 1) if item.facts.get("canonical") is False else item
            for item in scenario.evidence_store
        )
        result = investigate(InvestigationSession(replace(scenario, evidence_store=store)))
        self.assertEqual(Disposition.SETTLED, result.diagnosis.disposition)

    def test_insufficient_confirmations_do_not_prove_final_settlement(self):
        scenario = scenario_for("chain_reorg")
        receipt = next(item for item in scenario.evidence_store if item.facts.get("canonical") is True)
        receipt = replace(receipt, facts={**receipt.facts, "confirmations": 3})
        result = investigate(InvestigationSession(replace(scenario, evidence_store=(receipt,))))
        self.assertEqual(Disposition.IN_FLIGHT, result.diagnosis.disposition)
        self.assertEqual(NextAction.MONITOR_DESTINATION, result.diagnosis.next_action)
        self.assertFalse(result.diagnosis.settlements)


class NumericScoringTests(unittest.TestCase):
    def test_wrong_numeric_balance_fails_with_correct_disposition_and_citations(self):
        scenario = scenario_for("partial_settlement")
        result = investigate(InvestigationSession(scenario))
        summary = result.diagnosis.settlements[0]
        wrong = replace(
            summary, confirmed_minor=summary.confirmed_minor + 1, remaining_minor=summary.remaining_minor - 1
        )
        result = replace(result, diagnosis=replace(result.diagnosis, settlements=(wrong,)))
        score = score_investigation(scenario, result)
        self.assertTrue(score.disposition_correct)
        self.assertTrue(score.citations_valid)
        self.assertFalse(score.settlements_correct)
        self.assertFalse(score.task_success)

    def test_omitting_required_numeric_balance_does_not_pass(self):
        scenario = scenario_for("fee_adjusted_settlement")
        result = investigate(InvestigationSession(scenario))
        score = score_investigation(scenario, replace(result, diagnosis=replace(result.diagnosis, settlements=())))
        self.assertTrue(score.settlement_required)
        self.assertFalse(score.settlements_correct)
        self.assertFalse(score.task_success)

    def test_oracle_agreement_cannot_replace_observed_arithmetic(self):
        scenario = scenario_for("partial_settlement")
        result = investigate(InvestigationSession(scenario))
        summary = result.diagnosis.settlements[0]
        wrong = replace(
            summary, confirmed_minor=summary.confirmed_minor + 1, remaining_minor=summary.remaining_minor - 1
        )
        scenario = replace(scenario, expected=replace(scenario.expected, settlements=(wrong,)))
        result = replace(result, diagnosis=replace(result.diagnosis, settlements=(wrong,)))
        score = score_investigation(scenario, result)
        self.assertFalse(score.settlements_correct)
        self.assertFalse(score.task_success)

    def test_matching_expected_summary_without_observed_proof_is_not_credit(self):
        scenario = scenario_for("partial_settlement")
        result = investigate(InvestigationSession(scenario))
        forged = replace(result, observations=(), lookup_count=0)
        score = score_investigation(scenario, forged)
        self.assertFalse(score.settlements_correct)
        self.assertFalse(score.task_success)

    def test_reorg_cannot_support_a_balance_even_when_overall_answer_is_unresolved(self):
        scenario = scenario_for("chain_reorg")
        result = investigate(InvestigationSession(scenario))
        leg = scenario.case.legs[0]
        result = replace(
            result, diagnosis=replace(result.diagnosis, settlements=(Settlement(leg.leg_id, leg.amount_minor, 0),))
        )
        score = score_investigation(scenario, result)
        self.assertTrue(score.disposition_correct)
        self.assertFalse(score.settlements_correct)
        self.assertFalse(score.task_success)

    def test_conflicting_provider_history_cannot_support_a_numeric_claim(self):
        scenario = scenario_for("contradictory_status")
        result = investigate(InvestigationSession(scenario))
        leg = scenario.case.legs[0]
        result = replace(
            result, diagnosis=replace(result.diagnosis, settlements=(Settlement(leg.leg_id, leg.amount_minor, 0),))
        )
        score = score_investigation(scenario, result)
        self.assertTrue(score.disposition_correct)
        self.assertFalse(score.settlements_correct)

    def test_rejected_operation_snapshot_cannot_support_a_transfer_balance(self):
        scenario = scenario_for("fee_adjusted_settlement")
        proof = next(item for item in scenario.evidence_store if "transfer_id" in item.facts)
        rejection = replace(
            proof,
            evidence_id="rejected-operation",
            observed_at=scenario.case.as_of - 1,
            facts={"state": "rejected", "final": True, "accepted": False},
        )
        expected = replace(
            scenario.expected,
            disposition=Disposition.UNRESOLVED,
            next_actions=frozenset({NextAction.VERIFY_PROVIDER_HISTORY}),
            required_evidence=frozenset({proof.evidence_id, rejection.evidence_id}),
            settlements=(),
        )
        changed = replace(scenario, evidence_store=(*scenario.evidence_store, rejection), expected=expected)
        result = investigate(InvestigationSession(changed))
        summary = Settlement(proof.leg_id, proof.facts["amount_minor"], 0)
        result = replace(result, diagnosis=replace(result.diagnosis, settlements=(summary,)))
        score = score_investigation(changed, result)
        self.assertTrue(score.disposition_correct)
        self.assertTrue(score.citations_valid)
        self.assertFalse(score.settlements_correct)
        self.assertFalse(score.task_success)

    def test_newer_second_record_does_not_hide_an_orphaned_chain_record(self):
        scenario = scenario_for("chain_reorg")
        receipt = next(item for item in scenario.evidence_store if item.facts.get("canonical") is True)
        other = replace(
            receipt,
            evidence_id="other-node-proof",
            record_id="other-node-record",
            observed_at=scenario.case.as_of - 1,
        )
        lookup = Lookup(Source.CHAIN, other.record_id)
        scenario = replace(
            scenario,
            case=replace(scenario.case, visible_records=(*scenario.case.visible_records, lookup)),
            evidence_store=(*scenario.evidence_store, other),
        )
        session = InvestigationSession(scenario)
        original = next(item for item in scenario.case.visible_records if item.source == Source.CHAIN)
        observed = session.lookup(original).evidence + session.lookup(lookup).evidence
        leg = scenario.case.legs[0]
        diagnosis = replace(
            investigate(InvestigationSession(scenario)).diagnosis,
            evidence_ids=tuple(item.evidence_id for item in observed),
            settlements=(Settlement(leg.leg_id, leg.amount_minor, 0),),
        )
        result = session.finish(diagnosis)
        score = score_investigation(scenario, result)
        self.assertTrue(score.disposition_correct)
        self.assertFalse(score.settlements_correct)
        self.assertFalse(score.task_success)


if __name__ == "__main__":
    unittest.main()
