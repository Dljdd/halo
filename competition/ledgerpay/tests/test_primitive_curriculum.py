"""Train-only primitive coverage, opaque identities and unchanged canonical teacher replay."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay.domain import Disposition, Expected, Flow, NextAction, Source
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.primitive_curriculum import build_curriculum, export_curriculum, teach
from competition.ledgerpay.protocol import build_conversation, parse_action, serialize_action


class PrimitiveCurriculumTests(unittest.TestCase):
    def test_balanced_coverage_all_safe_actions_and_real_canonical_scores(self):
        rows = build_curriculum()
        self.assertEqual({120}, set(Counter(row.expected.disposition for row in rows).values()))
        self.assertEqual({160}, set(Counter(row.case.flow for row in rows).values()))
        self.assertEqual({40}, set(Counter((row.case.flow, row.expected.disposition) for row in rows).values()))
        self.assertEqual(
            set(NextAction) - {NextAction.RESUBMIT_PAYMENT},
            {action for row in rows for action in row.expected.next_actions},
        )
        self.assertEqual(480, len({row.case.case_id for row in rows}))
        for row in rows:
            with self.subTest(case_id=row.case.case_id):
                result = teach(InvestigationSession(row))
                self.assertTrue(score_investigation(row, result).task_success)
                self.assertLessEqual(result.lookup_count, 2)
                self.assertFalse(result.budget_violations)
                self.assertEqual(row.expected.settlements, result.diagnosis.settlements)
                identifiers = [
                    row.case.case_id,
                    row.case.order_id,
                    *[leg.leg_id for leg in row.case.legs],
                    *[item.evidence_id for item in row.evidence_store],
                    *[lookup.record_id for lookup in row.case.visible_records],
                ]
                for identifier in identifiers:
                    self.assertRegex(identifier, r"^[0-9a-f]{32}$")
                self.assertTrue(
                    all(type(leg.amount_minor) is int and type(leg.fee_minor) is int for leg in row.case.legs)
                )
                if result.diagnosis.next_action == NextAction.MATCH_DEPOSIT:
                    self.assertEqual(Flow.ONRAMP, row.case.flow)

    def test_supported_unaffected_and_multi_leg_balances_are_required(self):
        rows = build_curriculum()
        unresolved = [
            row for row in rows if row.case.flow == Flow.SWAP and row.expected.disposition == Disposition.UNRESOLVED
        ]
        self.assertEqual(40, len(unresolved))
        for row in unresolved:
            result = teach(InvestigationSession(row))
            leg = row.case.legs[0]
            self.assertEqual(
                [(leg.leg_id, leg.net_amount_minor, 0)],
                [(item.leg_id, item.confirmed_minor, item.remaining_minor) for item in result.diagnosis.settlements],
            )
            omitted = replace(result, diagnosis=replace(result.diagnosis, settlements=()))
            self.assertFalse(score_investigation(row, omitted).task_success)
        complete = [
            row for row in rows if row.case.flow == Flow.SWAP and row.expected.disposition == Disposition.SETTLED
        ]
        self.assertTrue(all(len(row.expected.settlements) == 2 for row in complete))
        self.assertGreater(sum(any(leg.fee_minor > 0 for leg in row.case.legs) for row in rows), 300)
        for row in rows:
            for value in row.expected.settlements:
                leg = next(leg for leg in row.case.legs if leg.leg_id == value.leg_id)
                self.assertEqual(leg.net_amount_minor, value.confirmed_minor + value.remaining_minor)

    def test_teacher_does_not_read_family_expected_or_case_id_labels(self):
        rows = build_curriculum(count=96)
        for row in rows:
            first = teach(InvestigationSession(row))
            changed = replace(
                row,
                family="irrelevant-metadata",
                expected=Expected(Disposition.UNRESOLVED, frozenset(), frozenset()),
                case=replace(row.case, case_id="f" * 32),
            )
            second = teach(InvestigationSession(changed))
            self.assertEqual(first.diagnosis, second.diagnosis)
            self.assertEqual(first.observations, second.observations)
        alternate = build_curriculum(seed=62002, count=96)
        self.assertFalse({row.case.case_id for row in rows} & {row.case.case_id for row in alternate})
        self.assertTrue(
            all(score_investigation(row, teach(InvestigationSession(row))).task_success for row in alternate)
        )

    def test_empty_results_continue_to_disclosed_record_without_inventing_failure(self):
        rows = build_curriculum()
        continued = []
        sources = set()
        for row in rows:
            result = teach(InvestigationSession(row))
            sources.update(item.lookup.source for item in result.observations)
            if len(result.observations) > 1 and not result.observations[0].evidence:
                continued.append(row)
                self.assertEqual(2, result.lookup_count)
                self.assertNotEqual(NextAction.RESUBMIT_PAYMENT, result.diagnosis.next_action)
                self.assertTrue(score_investigation(row, result).task_success)
        self.assertGreater(len(continued), 50)
        self.assertEqual({Source.CHAIN, Source.PROVIDER, Source.WALLET}, sources)
        empty_initial = sum(not row.case.initial_evidence for row in rows)
        self.assertGreater(empty_initial, 80)
        self.assertLess(empty_initial, 160)
        for primitive in {row.family for row in rows}:
            group = [row for row in rows if row.family == primitive]
            self.assertTrue(any(not row.case.initial_evidence for row in group))
            self.assertTrue(any(row.case.initial_evidence for row in group))

    def test_export_has_visible_only_model_rows_and_separate_hashed_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "export"
            with patch.object(ChatPolicy, "complete", side_effect=AssertionError("Curriculum must not query a model")):
                receipt = export_curriculum(root, count=96)
            self.assertEqual(
                {"source-trajectories.jsonl", "training-fixtures.jsonl", "coverage-receipt.json"},
                {p.name for p in root.iterdir()},
            )
            trajectories = [json.loads(line) for line in (root / "source-trajectories.jsonl").read_text().splitlines()]
            scenarios = build_curriculum(count=96)
            for row, scenario in zip(trajectories, scenarios, strict=True):
                self.assertEqual({"prompt"}, set(row))
                messages = row["prompt"]
                initial = json.loads(messages[1]["content"])
                self.assertEqual(
                    {"case", "protocol_version", "lookups_used", "lookups_remaining", "must_finish"}, set(initial)
                )
                session = InvestigationSession(scenario)
                responses = []
                for message in messages[2:]:
                    if message["role"] != "assistant":
                        continue
                    action = parse_action(message["content"])
                    responses.append(serialize_action(action))
                    if len(responses) == sum(item["role"] == "assistant" for item in messages):
                        result = session.finish(action)
                    else:
                        session.lookup(action)
                self.assertEqual(messages, build_conversation(scenario.case, responses, result.observations))
                self.assertTrue(score_investigation(scenario, result).task_success)
            fixtures = [json.loads(line) for line in (root / "training-fixtures.jsonl").read_text().splitlines()]
            self.assertEqual(96, len(fixtures))
            self.assertTrue(all({"family", "case", "evidence_store", "expected"} == set(row) for row in fixtures))
            self.assertEqual(96, receipt["canonical_teacher_success_count"])
            self.assertFalse(receipt["final_overlap_audited"])
            for name, record in receipt["files"].items():
                raw = (root / name).read_bytes()
                self.assertEqual(len(raw), record["bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), record["sha256"])
            with self.assertRaises(FileExistsError):
                export_curriculum(root, count=96)

    def test_invalid_shapes_and_failed_teacher_refuse_export(self):
        for seed, count in ((True, 480), (62001, 0), (62001, 13), (62001, False)):
            with self.subTest(seed=seed, count=count), self.assertRaises(ValueError):
                build_curriculum(seed, count)
        row = build_curriculum(count=12)[0]
        wrong = replace(row, expected=replace(row.expected, next_actions=frozenset({NextAction.RESUBMIT_PAYMENT})))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("competition.ledgerpay.primitive_curriculum.build_curriculum", return_value=(wrong,)),
        ):
            output = Path(directory) / "export"
            with self.assertRaisesRegex(ValueError, "canonical grading"):
                export_curriculum(output, count=12)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
