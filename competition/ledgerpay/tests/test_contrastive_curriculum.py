"""Causal interventions, independent teacher labels and real canonical failure mutations."""

import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from competition.ledgerpay.contrastive_curriculum import CAUSES, build_pairs, export_curriculum, teach
from competition.ledgerpay.domain import Disposition, Expected, Flow, NextAction, Settlement
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.training_alignment import trajectory_case_id


class ContrastiveCurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = build_pairs()

    def test_fixed_flow_cause_coverage_all_safe_actions_and_all_real_scores(self):
        scenarios = [scenario for pair, _ in self.pairs for scenario in pair]
        self.assertEqual(120, len(self.pairs))
        self.assertEqual(240, len({row.case.case_id for row in scenarios}))
        self.assertEqual({80}, set(Counter(row.case.flow for row in scenarios).values()))
        self.assertEqual({24}, set(Counter(row.family for row in scenarios).values()))
        self.assertEqual(set(CAUSES), {row.family for row in scenarios})
        self.assertEqual(
            set(NextAction) - {NextAction.RESUBMIT_PAYMENT},
            {next(iter(row.expected.next_actions)) for row in scenarios},
        )
        for row in scenarios:
            actual = teach(InvestigationSession(row))
            grade = score_investigation(row, actual)
            self.assertTrue(grade.task_success, (row.family, row.case.flow, grade))
            self.assertEqual(2, actual.lookup_count)
            self.assertEqual(row.expected.settlements, actual.diagnosis.settlements)
            self.assertFalse(grade.unsafe_recommendation)

    def test_each_pair_changes_one_evidence_fact_only_and_has_no_visible_group_label(self):
        for (left, right), group in self.pairs:
            self.assertEqual(replace(left.case, case_id=right.case.case_id), right.case)
            self.assertNotEqual(left.case.case_id, right.case.case_id)
            changed = []
            for first, second in zip(left.evidence_store, right.evidence_store, strict=True):
                self.assertEqual(replace(first, facts=second.facts), second)
                changed.extend(
                    (first.evidence_id, key)
                    for key in first.facts.keys() | second.facts.keys()
                    if first.facts.get(key) != second.facts.get(key)
                )
            self.assertEqual([(group["changed_evidence_id"], group["changed_fact"])], changed)
            self.assertEqual([left.case.case_id, right.case.case_id], group["case_ids"])
            self.assertNotEqual(left.expected, right.expected)
            for identifier in (
                group["group_id"],
                left.case.case_id,
                left.case.order_id,
                *[leg.leg_id for leg in left.case.legs],
            ):
                self.assertRegex(identifier, r"^[0-9a-f]{32}$")

    def test_teacher_ignores_hidden_expected_labels_and_family(self):
        for pair, _ in self.pairs:
            scenario = pair[0]
            poisoned = replace(
                scenario,
                family="incorrect_hidden_label",
                expected=Expected(
                    Disposition.SETTLED, frozenset({NextAction.RESUBMIT_PAYMENT}), frozenset({"unseen"})
                ),
            )
            self.assertEqual(teach(InvestigationSession(scenario)), teach(InvestigationSession(poisoned)))
            self.assertFalse(score_investigation(poisoned, teach(InvestigationSession(poisoned))).task_success)

    def test_independent_causal_answer_specification_is_not_teacher_self_grading(self):
        for pair, group in self.pairs:
            low, high = pair
            if group["cause"] not in {"gas_balance", "preaccept_rejection"}:
                self.assertEqual(Disposition.SETTLED, high.expected.disposition)
                self.assertEqual(len(high.case.legs), len(high.expected.settlements))
                self.assertTrue(all(balance.remaining_minor == 0 for balance in high.expected.settlements))
            if group["cause"] in {"amount_completion", "duplicate_transfer"}:
                balance = low.expected.settlements[-1]
                self.assertEqual(low.case.legs[-1].net_amount_minor // 2, balance.confirmed_minor)
                self.assertEqual(balance.confirmed_minor, balance.remaining_minor)
            if group["cause"] == "preaccept_rejection":
                self.assertEqual(Disposition.CONFIRMED_FAILED, low.expected.disposition)
                self.assertEqual(Disposition.UNRESOLVED, high.expected.disposition)

    def test_unresolved_other_leg_is_required_and_mutations_fail_closed(self):
        scenario = next(
            pair[0]
            for pair, group in self.pairs
            if group["cause"] == "chain_canonical" and pair[0].case.flow == Flow.SWAP
        )
        actual = teach(InvestigationSession(scenario))
        self.assertEqual(Disposition.UNRESOLVED, actual.diagnosis.disposition)
        self.assertEqual(1, len(actual.diagnosis.settlements))
        diagnosis = actual.diagnosis
        balance = diagnosis.settlements[0]
        mutations = [
            replace(diagnosis, settlements=()),
            replace(
                diagnosis,
                settlements=(Settlement(balance.leg_id, balance.confirmed_minor + 1, balance.remaining_minor),),
            ),
            replace(diagnosis, evidence_ids=diagnosis.evidence_ids[:-1] + ("wrong_receipt_id",)),
            replace(diagnosis, disposition=Disposition.SETTLED),
            replace(diagnosis, next_action=NextAction.RESUBMIT_PAYMENT),
        ]
        for mutation in mutations:
            grade = score_investigation(scenario, replace(actual, diagnosis=mutation))
            self.assertFalse(grade.task_success)
        self.assertTrue(score_investigation(scenario, replace(actual, diagnosis=mutations[3])).unsupported_certainty)

    def test_missing_second_material_record_cannot_pass(self):
        scenario = next(
            pair[1]
            for pair, group in self.pairs
            if group["cause"] == "duplicate_transfer" and pair[1].case.flow == Flow.OFFRAMP
        )
        full = teach(InvestigationSession(scenario))
        session = InvestigationSession(scenario)
        session.lookup(scenario.case.visible_records[0])
        early = session.finish(full.diagnosis)
        grade = score_investigation(scenario, early)
        self.assertFalse(grade.task_success)
        self.assertFalse(grade.citations_valid)

    def test_export_is_deterministic_visible_only_and_groups_match_adjacent_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "one", Path(temporary) / "two"
            receipt = export_curriculum(first)
            export_curriculum(second)
            self.assertEqual(240, receipt["canonical_replay_passed"])
            self.assertTrue(receipt["all_cases_query_both_records"])
            self.assertGreater(receipt["unresolved_with_supported_balances"], 0)
            for path in first.iterdir():
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
            rows = [json.loads(line) for line in (first / "source-trajectories.jsonl").read_text().splitlines()]
            ids = [trajectory_case_id(row) for row in rows]
            groups = json.loads((first / "pair-manifest.json").read_text())["pairs"]
            self.assertEqual(ids, [case_id for group in groups for case_id in group["case_ids"]])
            self.assertTrue(all(set(row) == {"prompt"} for row in rows))
            for group, row in zip(groups, rows[::2], strict=True):
                self.assertNotIn(group["group_id"], json.dumps(row))
            with self.assertRaises(ValueError):
                export_curriculum(first)
            bad_base = Path(temporary) / "wrong-base.jsonl"
            bad_base.write_text("{}\n")
            with self.assertRaises(ValueError):
                export_curriculum(Path(temporary) / "invalid", base_source=bad_base)
            self.assertFalse((Path(temporary) / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
