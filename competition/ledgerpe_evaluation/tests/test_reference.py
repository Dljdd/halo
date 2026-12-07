import unittest
from dataclasses import replace

from competition.ledgerpay.domain import Disposition, Settlement
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpe_evaluation.cases import build_pairs
from competition.ledgerpe_evaluation.reference import witness


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = build_pairs(982451653)
        cls.rows = tuple(row for pair in cls.pairs for row in pair.cases)

    def test_balanced_pairs_have_non_gold_directed_scored_witnesses(self):
        self.assertEqual((len(self.pairs), len(self.rows)), (36, 72))
        self.assertEqual(len({pair.group_id for pair in self.pairs}), 36)
        for row in self.rows:
            result = witness(InvestigationSession(row))
            self.assertTrue(score_investigation(row, result).task_success)
            self.assertEqual(result.lookup_count, 2)
            hostile = replace(row, expected=replace(row.expected, disposition=Disposition.UNRESOLVED, settlements=()))
            self.assertEqual(witness(InvestigationSession(hostile)).diagnosis, result.diagnosis)

    def test_off_by_one_and_omitted_other_leg_fail_unchanged_grader(self):
        row = next(row for row in self.rows if row.expected.disposition == Disposition.SETTLED)
        result = witness(InvestigationSession(row))
        one = result.diagnosis.settlements[0]
        for summaries in (
            result.diagnosis.settlements[1:],
            (Settlement(one.leg_id, one.confirmed_minor + 1, 0), *result.diagnosis.settlements[1:]),
        ):
            bad = replace(result, diagnosis=replace(result.diagnosis, settlements=summaries))
            self.assertFalse(score_investigation(row, bad).task_success)

    def test_essential_citation_and_unsupported_certainty_fail(self):
        for row in self.rows:
            result = witness(InvestigationSession(row))
            missing = next(iter(row.expected.required_evidence))
            bad = replace(
                result,
                diagnosis=replace(
                    result.diagnosis,
                    evidence_ids=tuple(item for item in result.diagnosis.evidence_ids if item != missing),
                ),
            )
            self.assertFalse(score_investigation(row, bad).task_success)
            if row.expected.disposition == Disposition.UNRESOLVED:
                bad = replace(result, diagnosis=replace(result.diagnosis, disposition=Disposition.SETTLED))
                self.assertTrue(score_investigation(row, bad).unsupported_certainty)

    def test_future_proof_and_foreign_record_receive_no_credit(self):
        row = next(row for row in self.rows if any(item.observed_at > row.case.as_of for item in row.evidence_store))
        future = next(item for item in row.evidence_store if item.observed_at > row.case.as_of)
        result = witness(InvestigationSession(row))
        bad = replace(
            result,
            diagnosis=replace(result.diagnosis, evidence_ids=(*result.diagnosis.evidence_ids, future.evidence_id)),
        )
        self.assertFalse(score_investigation(row, bad).citations_valid)
        altered = replace(
            row,
            evidence_store=tuple(
                replace(item, record_id="foreign") if item.evidence_id in row.expected.required_evidence else item
                for item in row.evidence_store
            ),
        )
        self.assertFalse(score_investigation(altered, witness(InvestigationSession(altered))).task_success)

    def test_reordered_evidence_preserves_outcome_and_pair_changes_one_fact(self):
        for pair in self.pairs:
            left, right = pair.cases
            material = 0
            self.assertEqual(left.case.legs, right.case.legs)
            for a, b in zip(left.evidence_store, right.evidence_store, strict=True):
                material += a.observed_at != b.observed_at
                material += sum(a.facts.get(k) != b.facts.get(k) for k in a.facts.keys() | b.facts.keys())
            self.assertEqual(material, 1)
            for row in pair.cases:
                shuffled = replace(row, evidence_store=tuple(reversed(row.evidence_store)))
                self.assertTrue(score_investigation(shuffled, witness(InvestigationSession(shuffled))).task_success)


if __name__ == "__main__":
    unittest.main()
