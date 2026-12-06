"""Interrupted canary snapshots and purpose-scoped full-byte failure preservation."""

import hashlib
import inspect
import json
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from competition.ledgerpay import modal_evaluate, serve_evaluate
from competition.ledgerpay.policy import ChatPolicy, PolicyFailure
from competition.ledgerpay.tests import test_compositional_serving as fixtures
from competition.ledgerpay.tests import test_modal_evaluate
from competition.ledgerpay.training_diagnostic import PURPOSE


class ServingRetentionTests(unittest.TestCase):
    def setUp(self):
        fixtures.CompositionalServingTests.setUp(self)

    @staticmethod
    def interrupted_complete(stop_after, exception):
        completed = 0

        def complete(policy, messages, **unused):
            nonlocal completed
            if messages[0]["role"] == "system":
                raise PolicyFailure("transport_error")
            response = "A" if completed < stop_after else None
            policy._request_traces.append(
                {
                    "response": response,
                    "returned_model": policy.model if response else None,
                    "error_type": None,
                    "messages": messages,
                    "request_parameters": policy.parameters,
                    "usage": {
                        "prompt_tokens": 1 if response else None,
                        "completion_tokens": 1 if response else None,
                        "total_tokens": 2 if response else None,
                        "cost_usd": None,
                    },
                }
            )
            if response is None:
                raise exception("Offline canary interruption")
            completed += 1
            return response

        return complete

    def paired_args(self):
        source, provenance = fixtures.aligned_export(self.root)
        return SimpleNamespace(
            benchmark=serve_evaluate.COMPOSITIONAL_BENCHMARK,
            candidate_method="sft-aligned",
            frozen_eval_manifest=self.manifest,
            execution_protocol=self.execution,
            regression_jsonl=self.canary,
            output=self.root / "pair-run/reports",
            scratch_root=self.root / "scratch",
            merged_model=source,
            merge_provenance=provenance,
            image_id="image@sha256:" + "a" * 64,
            global_deadline_seconds=30,
        )

    def interrupt_pair(self, completed, exception):
        args = self.paired_args()
        lifecycle = []

        @contextmanager
        def server(model, alias, *unused):
            lifecycle.append("start-" + alias)
            try:
                yield {}
            finally:
                lifecycle.append("stop-" + alias)

        with (
            patch.object(serve_evaluate, "MERGED_MOUNT", args.merged_model.parent),
            patch.object(serve_evaluate, "running_server", side_effect=server),
            patch.object(serve_evaluate, "server_environment", return_value={}),
            patch.object(serve_evaluate, "base_inventory", return_value={}),
            patch.object(ChatPolicy, "complete", new=self.interrupted_complete(completed, exception)),
            self.assertRaises(exception),
        ):
            serve_evaluate.run(args)
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual("failed", summary["status"])
        self.assertFalse(summary["comparison_complete"])
        self.assertEqual(3, len(summary["reports"]))
        self.assertEqual(2, len(lifecycle))
        return args

    def test_deadline_keeps_first_response_and_inflight_trace_then_full_byte_failure_copy(self):
        args = self.interrupt_pair(1, serve_evaluate.RuntimeDeadline)
        path = args.output / "base-regression-interrupted.json"
        report = json.loads(path.read_text())
        self.assertFalse(report["complete"])
        self.assertIsNone(report["accuracy"])
        self.assertEqual(
            (72, 1, 71), (report["planned_episode_count"], report["episode_count"], report["unscored_episode_count"])
        )
        partial = report["seeds"][0]
        self.assertEqual(
            (24, 1, 23), (partial["planned_case_count"], partial["case_count"], partial["unscored_case_count"])
        )
        self.assertEqual("A", partial["cases"][0]["response"])
        self.assertEqual(2, len(partial["request_traces"]))
        self.assertEqual("A", partial["request_traces"][0]["response"])
        self.assertIsNone(partial["request_traces"][1]["response"])
        self.assertIn("Fixture question", partial["request_traces"][0]["messages"][0]["content"])
        destination = self.root / "durable/evaluation"
        failure = destination.with_name(destination.name + "-failure-artifacts")
        failure.mkdir(parents=True)
        (failure / "metadata.json").write_text('{"status":"failed"}')
        volume = Mock()
        inventory = modal_evaluate.build_failed_report_writer()(args.output.parent, destination, volume, 8_000_000)
        preserved = failure / "reports" / path.name
        self.assertEqual(path.read_bytes(), preserved.read_bytes())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), inventory["files"][path.name]["sha256"])
        self.assertFalse(inventory["comparison_complete"])
        self.assertFalse(inventory["automatic_retry"])
        volume.commit.assert_called_once()

    def test_keyboard_interrupt_keeps_previous_complete_seed_and_current_partial(self):
        args = self.interrupt_pair(25, KeyboardInterrupt)
        prior = json.loads((args.output / "base-regression.json").read_text())
        self.assertEqual(24, prior["episode_count"])
        self.assertEqual(1, len(prior["seeds"]))
        interrupted = json.loads((args.output / "base-regression-interrupted.json").read_text())
        self.assertEqual((25, 47), (interrupted["episode_count"], interrupted["unscored_episode_count"]))
        self.assertEqual(1, interrupted["completed_seed_count"])
        self.assertEqual(71002, interrupted["interrupted_seed"])
        self.assertEqual(prior["seeds"][0], interrupted["seeds"][0])
        self.assertEqual(1, interrupted["seeds"][1]["case_count"])
        self.assertEqual(2, len(interrupted["seeds"][1]["request_traces"]))

    def test_single_score_interruption_retains_raw_canary_without_comparison(self):
        args = SimpleNamespace(
            benchmark=serve_evaluate.COMPOSITIONAL_BENCHMARK,
            frozen_eval_manifest=self.manifest,
            execution_protocol=self.execution,
            regression_jsonl=self.canary,
            output=self.root / "single",
            base_url="http://127.0.0.1:19001/v1",
            model="fixture-model",
            api_key_env="",
            global_deadline_seconds=30,
        )
        with (
            patch.object(ChatPolicy, "complete", new=self.interrupted_complete(1, serve_evaluate.RuntimeDeadline)),
            self.assertRaises(serve_evaluate.RuntimeDeadline),
        ):
            serve_evaluate.score_single(args)
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual("failed", summary["status"])
        self.assertFalse(summary["comparison_complete"])
        self.assertEqual(1, len(summary["reports"]))
        report = json.loads((args.output / "model-regression-interrupted.json").read_text())
        self.assertEqual("A", report["seeds"][0]["cases"][0]["response"])
        self.assertEqual(1, report["episode_count"])
        self.assertFalse(report["complete"])

    def test_aligned_train_development_raw_retention_cannot_read_final_names_or_canary(self):
        run, destination = self.root / "dev-run", self.root / "persisted/development"
        reports = run / "reports"
        reports.mkdir(parents=True)
        raw = b'{"trace":"' + b"x" * 1_400_000 + b'"}\n'
        for name in ("base-seed61001.json", "trained-seed61001-interrupted.json"):
            (reports / name).write_bytes(raw)
        (reports / "base-seed71001.json").write_bytes(b'"do not read final data"')
        (reports / "base-regression-interrupted.json").write_bytes(b'"not a TRAIN artifact"')
        failure = destination.with_name(destination.name + "-failure-artifacts")
        failure.mkdir(parents=True)
        volume = Mock()
        writer = modal_evaluate.build_failed_report_writer(PURPOSE, "sft-aligned", serve_evaluate.LEGACY_BENCHMARK)
        original_read = Path.open

        def no_final_reads(path, *args, **kwargs):
            if path.name in {"base-seed71001.json", "base-regression-interrupted.json"}:
                raise AssertionError("TRAIN retention must not read final files")
            return original_read(path, *args, **kwargs)

        with patch.object(Path, "open", new=no_final_reads):
            inventory = writer(run, destination, volume, 4_000_000)
        self.assertTrue(inventory["not_valid_final_score"])
        self.assertFalse(inventory["comparison_complete"])
        self.assertEqual(PURPOSE, inventory["purpose"])
        self.assertEqual({"base-seed61001.json", "trained-seed61001-interrupted.json"}, set(inventory["files"]))
        self.assertEqual(raw, (failure / "reports/base-seed61001.json").read_bytes())
        legacy = modal_evaluate.make_evaluation_worker(Mock(), purpose=PURPOSE)
        aligned = modal_evaluate.make_evaluation_worker(Mock(), purpose=PURPOSE, candidate_method="sft-aligned")
        self.assertIsNone(inspect.getclosurevars(legacy).nonlocals["persist_reports"])
        self.assertTrue(callable(inspect.getclosurevars(aligned).nonlocals["persist_reports"]))
        for purpose, method, benchmark in (
            (PURPOSE, "sft", serve_evaluate.LEGACY_BENCHMARK),
            (PURPOSE, "sft-aligned", serve_evaluate.COMPOSITIONAL_BENCHMARK),
        ):
            with self.assertRaises(ValueError):
                modal_evaluate.build_failed_report_writer(purpose, method, benchmark)

    def test_schema2_billing_scope_and_client_validator_source_are_bound_only_for_new_schema(self):
        fixture = test_modal_evaluate.ModalEvaluationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        record_file = fixture.billing_file(free_volume_storage_headroom_gib=100)
        record = json.loads(record_file.read_text())
        record["schema"] = 2
        module = ModuleType("competition.ledgerpay.modal_billing")
        module.SCOPE = "fixture mixed API identity and manual spend-limit provenance"
        original_read = Path.read_bytes
        source = b"fixture client-only billing validator"

        def read(path):
            return source if path.name == "modal_billing.py" else original_read(path)

        with (
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(Path, "read_bytes", new=read),
            patch.object(modal_evaluate, "billing_evidence", return_value=record),
        ):
            plan = fixture.plan()
        self.assertEqual(module.SCOPE, plan["billing_verification_scope"])
        self.assertEqual(hashlib.sha256(source).hexdigest(), plan["billing_provenance_source_sha256"])
        legacy = fixture.plan()
        self.assertNotIn("billing_provenance_source_sha256", legacy)
        self.assertEqual("manual evidence; provider billing not API-verified", legacy["billing_verification_scope"])


if __name__ == "__main__":
    unittest.main()
