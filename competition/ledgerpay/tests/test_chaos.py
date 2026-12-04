"""Regression and oracle checks for the fictional payout simulator."""

import json
from dataclasses import replace
from random import Random
from unittest import TestCase

from competition.ledgerpay.chaos import Event, find_violations, regression_report, run_sequence
from competition.ledgerpay.domain import Disposition, Evidence, Source


class ChaosTests(TestCase):
    def test_seeded_regressions_have_no_correct_implementation_false_positives(self):
        report = regression_report()
        self.assertEqual(report["purpose"], "seeded_fixture_coverage_not_model_improvement")
        self.assertEqual(report["correct_false_positives"], 0)
        self.assertEqual(report["seeded_bugs_detected"], 3)
        self.assertEqual(report["seeded_bugs_total"], 3)
        expected = {
            "duplicate_callback": ["duplicate_payout"],
            "ambiguous_retry": ["duplicate_payout"],
            "crash_recovery": ["abandoned_payout_intent"],
        }
        for case in report["cases"]:
            with self.subTest(bug=case["bug"]):
                self.assertEqual(case["correct_violations"], [])
                self.assertEqual(case["buggy_violations"], expected[case["bug"]])
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_duplicate_callbacks_do_not_create_a_second_correct_payout(self):
        events = [
            "confirm_deposit",
            "confirm_conversion",
            "request_payout",
            "drain_worker",
            "provider_accepts_request",
            "deliver_callback",
            "deliver_callback",
            "deliver_callback",
            "drain_worker",
        ]
        replay = run_sequence(events)
        self.assertEqual(replay.disposition, Disposition.SETTLED)
        self.assertEqual(replay.queued_jobs, 0)
        self.assertEqual(find_violations(replay), ())
        accepted = [r for r in replay.evidence if r.facts["kind"] == "provider_accepted"]
        self.assertEqual(len(accepted), 1)

    def test_late_response_is_not_a_second_external_operation(self):
        events = [
            "confirm_deposit",
            "confirm_conversion",
            "request_payout",
            "drain_worker",
            "accept_lost_response",
            "advance_time",
            "reconcile",
            "provider_accepts_request",
            "deliver_callback",
        ]
        replay = run_sequence(events)
        accepted = [r.facts["operation_id"] for r in replay.evidence if r.facts["kind"] == "provider_accepted"]
        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(set(accepted)), 1)
        self.assertEqual(find_violations(replay), ())

    def test_recovery_without_a_crash_does_not_trigger_crash_bug(self):
        events = ["confirm_deposit", "confirm_conversion", "request_payout", "reconcile", "drain_worker"]
        self.assertEqual(find_violations(run_sequence(events, "crash_recovery")), ())

    def test_incomplete_and_ambiguous_orders_are_not_false_positives(self):
        for events in (
            [],
            ["confirm_deposit"],
            ["confirm_deposit", "confirm_conversion", "request_payout"],
            ["confirm_deposit", "confirm_conversion", "request_payout", "drain_worker"],
            ["confirm_deposit", "confirm_conversion", "request_payout", "drain_worker", "accept_lost_response"],
        ):
            with self.subTest(events=events):
                self.assertEqual(find_violations(run_sequence(events)), ())

    def test_oracle_uses_records_instead_of_disposition_or_bug_label(self):
        replay = run_sequence([])
        unsupported = Evidence(
            "forged",
            Source.INTERNAL,
            "fictional-order-1",
            "fiat-payout",
            1,
            {"kind": "order_settled", "operation_id": "missing"},
        )
        altered = replace(replay, evidence=(unsupported,), disposition=Disposition.IN_FLIGHT)
        self.assertEqual(find_violations(altered), ("unsupported_settlement",))
        self.assertEqual(find_violations(replace(replay, disposition=Disposition.SETTLED)), ())

    def test_replays_are_deterministic(self):
        for case in regression_report()["cases"]:
            with self.subTest(bug=case["bug"]):
                self.assertEqual(run_sequence(case["events"], case["bug"]), run_sequence(case["events"], case["bug"]))

    def test_internal_status_cannot_replace_provider_completion_evidence(self):
        replay = run_sequence(
            [
                "confirm_deposit",
                "confirm_conversion",
                "request_payout",
                "drain_worker",
                "provider_accepts_request",
                "deliver_callback",
            ]
        )
        records = tuple(
            replace(record, source=Source.INTERNAL) if record.facts["kind"] == "provider_completed" else record
            for record in replay.evidence
        )
        self.assertEqual(find_violations(replace(replay, evidence=records)), ("unsupported_settlement",))

    def test_correct_implementation_has_no_false_positives_under_event_interleavings(self):
        random = Random(20261204)
        for _ in range(100):
            events = []
            for _ in range(12):
                candidates = list(Event)
                random.shuffle(candidates)
                for event in candidates:
                    try:
                        replay = run_sequence([*events, event])
                    except ValueError:
                        continue
                    events.append(event)
                    self.assertEqual(find_violations(replay), (), events)
                    break

    def test_rejects_unknown_overbudget_and_impossible_events(self):
        for events in (
            ["execute_python"],
            ["confirm_deposit"] * 13,
            ["confirm_conversion"],
            ["request_payout"],
            ["drain_worker"],
            ["provider_accepts_request"],
            ["accept_lost_response"],
            ["deliver_callback"],
            ["advance_time"],
            ["restart_worker"],
            ["reconcile"],
            ["confirm_deposit", "confirm_deposit"],
            "confirm_deposit",
        ):
            with self.subTest(events=events), self.assertRaises(ValueError):
                run_sequence(events)
        with self.assertRaises(ValueError):
            run_sequence([], "unknown_bug")
