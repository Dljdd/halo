import unittest
from collections import Counter
from dataclasses import replace

from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpe_evaluation.development import build_development_pairs, development_witness
from competition.ledgerpe_evaluation.reference import derive


class DevelopmentTests(unittest.TestCase):
    def test_coverage_and_independent_witness(self):
        pairs = build_development_pairs(2026120705)
        rows = tuple(row for pair in pairs for row in pair.cases)
        self.assertEqual(len(pairs), 18)
        self.assertEqual(set(Counter(row.case.flow for row in rows).values()), {12})
        self.assertEqual(sum(len(row.expected.settlements) > 1 for row in rows), 12)
        self.assertEqual(
            sum(row.expected.disposition == "unresolved" and bool(row.expected.settlements) for row in rows), 24
        )
        for row in rows:
            result = development_witness(InvestigationSession(row))
            self.assertTrue(score_investigation(row, result).task_success)
            unrelated = replace(row, expected=replace(row.expected, settlements=()))
            self.assertEqual(development_witness(InvestigationSession(unrelated)).diagnosis, result.diagnosis)
            for lookup in row.case.visible_records:
                session = InvestigationSession(row)
                observation = session.lookup(lookup)
                incomplete = session.finish(derive(session.case, observation.evidence).diagnosis)
                self.assertFalse(score_investigation(row, incomplete).task_success)


if __name__ == "__main__":
    unittest.main()
