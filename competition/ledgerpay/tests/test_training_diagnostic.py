"""Offline development-only freezing, strict dispatch and matched serving lifecycle checks."""

import json
import shutil
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition.ledgerpay.datasets import HELD_OUT_FAMILIES
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.modal_evaluate import FROZEN_FILES, PACKAGE_FILES, build_input_reader, evaluation_plan
from competition.ledgerpay.policy import ChatPolicy, PolicyFailure
from competition.ledgerpay.serve_evaluate import TRAINED_ALIAS, run
from competition.ledgerpay.tests import test_modal_evaluate
from competition.ledgerpay.tests.test_serve_evaluate import merged_fixture
from competition.ledgerpay.training_diagnostic import (
    FILES,
    PURPOSE,
    SEED,
    check_development_pair,
    development_scenarios,
    freeze,
    verify_frozen_development,
)
from competition.ledgerpay.training_preflight import MODEL


class TrainingDiagnosticTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.frozen = self.root / "frozen"
        with patch.object(ChatPolicy, "complete", side_effect=AssertionError("Freeze must never query a model")):
            self.manifest = freeze(self.frozen)

    def test_freeze_is_fresh_balanced_train_only_and_refuses_overwrite(self):
        scenarios = development_scenarios()
        self.assertEqual(36, len(scenarios))
        self.assertEqual({6}, set(Counter(row.family for row in scenarios).values()))
        self.assertFalse({row.family for row in scenarios} & HELD_OUT_FAMILIES)
        self.assertEqual(61001, self.manifest["seed"])
        self.assertEqual(PURPOSE, self.manifest["purpose"])
        self.assertTrue(self.manifest["not_valid_final_score"])
        self.assertEqual(FILES, {path.name for path in self.frozen.iterdir()})
        self.assertEqual(self.manifest, verify_frozen_development(self.frozen / "development_manifest.json"))
        second = self.root / "second"
        freeze(second)
        self.assertEqual(
            {p.name: p.read_bytes() for p in self.frozen.iterdir()}, {p.name: p.read_bytes() for p in second.iterdir()}
        )
        with self.assertRaises(FileExistsError):
            freeze(self.frozen)

    def test_changed_seed_sources_and_gold_bytes_are_rejected(self):
        path = self.frozen / "development_manifest.json"
        for key, value in (("seed", 61002), ("not_valid_final_score", False), ("source_sha256", {})):
            with self.subTest(key=key):
                path.write_text(json.dumps({**self.manifest, key: value}))
                with self.assertRaisesRegex(ValueError, "manifest"):
                    verify_frozen_development(path)
        path.write_text(json.dumps(self.manifest))
        (self.frozen / "development_fixtures.jsonl").write_text("modified gold evidence\n")
        with self.assertRaisesRegex(ValueError, "fixture bytes"):
            verify_frozen_development(path)

    def _report(self, alias):
        policy = ChatPolicy("http://127.0.0.1:19001/v1", alias, seed=SEED, request_limit=108)
        with patch.object(ChatPolicy, "complete", side_effect=PolicyFailure("transport_error")):
            report = evaluate_model(development_scenarios(), policy)
        report.update(purpose=PURPOSE, not_valid_final_score=True, split="train", seed=SEED)
        return report

    def test_pair_requires_all_cases_matched_parameters_and_nonfinal_scope(self):
        base, trained = self._report(MODEL), self._report(TRAINED_ALIAS)
        result = check_development_pair(base, trained, TRAINED_ALIAS)
        self.assertTrue(result["not_valid_final_score"])
        self.assertEqual(1, result["pair_count"])
        self.assertEqual(36, base["aggregate"]["failure_count"])
        self.assertEqual(0, result["trained_task_success_rate"])
        variants = []
        for key, value in (
            ("split", "eval"),
            ("purpose", "final_evaluation"),
            ("not_valid_final_score", False),
            ("seed", 101),
        ):
            variants.append({**trained, key: value})
        changed = deepcopy(trained)
        changed["cases"].pop()
        variants.append(changed)
        changed = deepcopy(trained)
        changed["aggregate"]["task_success_rate"] = 1
        variants.append(changed)
        changed = deepcopy(trained)
        changed["request_parameters"]["max_tokens"] = 1024
        variants.append(changed)
        for candidate in variants:
            with self.assertRaises(ValueError):
                check_development_pair(base, candidate, TRAINED_ALIAS)

    def test_driver_plan_excludes_final_and_canary_inputs_and_hashes_source(self):
        fixture = test_modal_evaluate.ModalEvaluationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for name in FROZEN_FILES:
            (fixture.bundle / name).unlink()
        for name in FILES:
            shutil.copyfile(self.frozen / name, fixture.bundle / name)
        self.assertEqual(
            PACKAGE_FILES,
            {name for name in build_input_reader(PURPOSE)(fixture.bundle)["files"] if name.endswith(".py")},
        )
        plan = evaluation_plan(
            fixture.bundle, "development-61001", "private-merged", "export-20", "private-reports", purpose=PURPOSE
        )
        self.assertEqual(PURPOSE, plan["purpose"])
        self.assertTrue(plan["not_valid_final_score"])
        self.assertEqual(["--purpose", PURPOSE], plan["command"][-2:])
        self.assertIn("/inputs/development_manifest.json", plan["command"])
        self.assertNotIn("--regression-jsonl", plan["command"])
        for name in ("frozen_eval_cases.jsonl", "fresh_final_cases.jsonl", "regression/questions.jsonl"):
            path = fixture.bundle / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("not a development input")
            with self.assertRaisesRegex(ValueError, "allowlist"):
                build_input_reader(PURPOSE)(fixture.bundle)
            path.unlink()
        source = fixture.bundle / "competition/ledgerpay/policy.py"
        source.write_text(source.read_text() + "\n# changed source\n")
        with self.assertRaisesRegex(ValueError, "source bytes"):
            build_input_reader(PURPOSE)(fixture.bundle)
        with self.assertRaises(ValueError):
            build_input_reader("unrecognized")

    def _runtime(self, fail_trained=False):
        source, provenance = merged_fixture(self.root)
        args = SimpleNamespace(
            output=self.root / "reports",
            scratch_root=self.root / "scratch",
            frozen_eval_manifest=self.frozen / "development_manifest.json",
            merged_model=source,
            merge_provenance=provenance,
            image_id="image@sha256:" + "a" * 64,
            global_deadline_seconds=30,
            regression_jsonl=None,
            purpose=PURPOSE,
        )
        lifecycle = []

        @contextmanager
        def server(model, alias, *unused):
            phase = "trained" if alias == TRAINED_ALIAS else "base"
            if phase == "trained":
                self.assertEqual(["start-base", "stop-base"], lifecycle)
                if fail_trained:
                    raise RuntimeError("readiness failed")
            lifecycle.append("start-" + phase)
            try:
                yield {}
            finally:
                lifecycle.append("stop-" + phase)

        with (
            patch("competition.ledgerpay.serve_evaluate.MERGED_MOUNT", source.parent),
            patch("competition.ledgerpay.serve_evaluate.running_server", side_effect=server),
            patch("competition.ledgerpay.serve_evaluate.server_environment", return_value={}),
            patch("competition.ledgerpay.serve_evaluate.base_inventory", return_value={}),
            patch.object(ChatPolicy, "complete", side_effect=PolicyFailure("transport_error")),
            patch("competition.ledgerpay.serve_evaluate.check_comparison") as final_check,
        ):
            if fail_trained:
                with self.assertRaisesRegex(RuntimeError, "readiness failed"):
                    run(args)
            else:
                run(args)
            final_check.assert_not_called()
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual(PURPOSE, summary["purpose"])
        self.assertTrue(summary["not_valid_final_score"])
        self.assertEqual(not fail_trained, summary["comparison_complete"])
        self.assertEqual(1 if fail_trained else 2, len(summary["reports"]))
        for name in summary["reports"]:
            report = json.loads((args.output / name).read_text())
            self.assertEqual(36, report["aggregate"]["failure_count"])
            self.assertEqual(108, report["usage"]["request_limit"])
            self.assertEqual("train", report["split"])
            self.assertTrue(report["not_valid_final_score"])
        if not fail_trained:
            self.assertEqual(["start-base", "stop-base", "start-trained", "stop-trained"], lifecycle)

    def test_runtime_uses_one_sequential_pair_with_all_failures_and_never_final_checker(self):
        self._runtime()

    def test_failed_second_phase_retains_first_report_as_nonfinal(self):
        self._runtime(fail_trained=True)

    def test_runtime_rejects_canary_even_before_output_creation(self):
        with self.assertRaisesRegex(ValueError, "canary"):
            run(SimpleNamespace(purpose=PURPOSE, regression_jsonl=self.root / "questions.jsonl"))


if __name__ == "__main__":
    unittest.main()
