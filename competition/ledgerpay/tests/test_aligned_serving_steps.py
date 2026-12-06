"""Approved aligned recipe steps remain bound through review, copy and TRAIN-only serving."""

import json
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition.ledgerpay import modal_evaluate, serve_evaluate
from competition.ledgerpay.policy import ChatPolicy, PolicyFailure
from competition.ledgerpay.tests import test_arithmetic_serving
from competition.ledgerpay.tests.test_compositional_serving import aligned_export, rehash, write
from competition.ledgerpay.training_diagnostic import PURPOSE, freeze


def bind_step(provenance, step):
    """Build a complete synthetic training review for a distinct approved checkpoint."""
    plan = provenance["plan"]
    review = plan["training_provenance"]
    review["recipe"]["max_steps"] = step
    review["alignment_proof"]["gpu_config_sha256"] = serve_evaluate.hashlib.sha256(
        json.dumps(review["recipe"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    metadata = review["metadata"]
    metadata["steps"] = step
    metadata["commands"][1][-1] = f"--resume_from_checkpoint=/scratch/aligned-run/checkpoints/checkpoint-{step - 1}"
    metadata["alignment_runtime_proof"] = deepcopy(review["alignment_proof"])
    for name, key in (
        ("metadata.json", "metadata"),
        ("smoke.yaml", "recipe"),
        ("alignment-proof.json", "alignment_proof"),
    ):
        raw = json.dumps(review[key], sort_keys=True).encode()
        review["files"][name] = {"bytes": len(raw), "sha256": serve_evaluate.hashlib.sha256(raw).hexdigest()}
    plan["expected_step"] = step
    plan["source_checkpoint"] = f"/source/aligned-run/checkpoint-{step}"
    provenance["source_checkpoint"]["global_step"] = step
    return rehash(provenance)


class AlignedServingStepTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, step):
        source, path = aligned_export(self.root / str(step))
        write(path, bind_step(json.loads(path.read_text()), step))
        return source, path

    def bundle(self):
        bundle = self.root / "development-inputs"
        freeze(bundle)
        for relative in modal_evaluate.PACKAGE_FILES:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(serve_evaluate.__file__).with_name(target.name), target)
        return bundle

    def test_both_approved_recipes_copy_and_legacy_rejects_them(self):
        for step in (100, 500):
            with self.subTest(step=step):
                source, path = self.fixture(step)
                self.assertEqual(step, serve_evaluate.verify_aligned_candidate(json.loads(path.read_text())))
                copied = serve_evaluate.copy_verified_model(
                    source, path, self.root / f"copy-{step}", checkpoint_mode="sft-aligned"
                )
                self.assertEqual(step, copied["export_provenance"]["source_checkpoint"]["global_step"])
                with self.assertRaises(ValueError):
                    serve_evaluate.copy_verified_model(source, path, self.root / f"legacy-{step}")

    def test_unapproved_or_inconsistently_bound_steps_fail_before_copy(self):
        source, path = self.fixture(500)
        original = json.loads(path.read_text())
        mutants = []
        for step in (True, "500", 500.0, 2, 20, 101, 501):
            mutant = deepcopy(original)
            mutant["plan"]["training_provenance"]["recipe"]["max_steps"] = step
            mutants.append(mutant)
        for target, key, value in (
            ("metadata", "steps", 100),
            ("recipe", "max_steps", 100),
            ("alignment_proof", "gpu_config_sha256", "0" * 64),
        ):
            mutant = deepcopy(original)
            mutant["plan"]["training_provenance"][target][key] = value
            mutants.append(mutant)
        for key, value in (
            ("expected_step", 100),
            ("source_checkpoint", "/source/aligned-run/checkpoint-100"),
            ("aligned_validator_source_sha256", "0" * 64),
        ):
            mutant = deepcopy(original)
            mutant["plan"][key] = value
            mutants.append(mutant)
        mutant = deepcopy(original)
        mutant["source_checkpoint"]["global_step"] = 100
        mutants.append(mutant)
        mutant = deepcopy(original)
        mutant["plan"]["training_provenance"]["metadata"]["commands"][1][-1] = (
            "--resume_from_checkpoint=/scratch/aligned-run/checkpoints/checkpoint-99"
        )
        mutants.append(mutant)
        for index, mutant in enumerate(mutants):
            with self.subTest(index=index):
                write(path, rehash(mutant))
                destination = self.root / f"rejected-{index}"
                with self.assertRaises(ValueError):
                    serve_evaluate.copy_verified_model(source, path, destination, checkpoint_mode="sft-aligned")
                self.assertFalse(destination.exists())

    def test_development_plan_uses_reviewed_step_and_no_review_is_unknown_unready(self):
        bundle = self.bundle()
        for step in (100, 500):
            _, review = self.fixture(step)
            plan = modal_evaluate.evaluation_plan(
                bundle,
                f"dev-{step}",
                "private-merged",
                "export-100",
                "private-reports",
                export_review=review,
                purpose=PURPOSE,
                candidate_method="sft-aligned",
            )
            self.assertEqual(step, plan["expected_checkpoint_step"])
            self.assertFalse(plan["evaluation_ready"])
            self.assertNotIn("--execution-protocol", plan["command"])
        plan = modal_evaluate.evaluation_plan(
            bundle,
            "dev-unreviewed",
            "private-merged",
            "unknown-export",
            "private-reports",
            purpose=PURPOSE,
            candidate_method="sft-aligned",
        )
        self.assertIsNone(plan["expected_checkpoint_step"])
        self.assertFalse(plan["evaluation_ready"])

    def test_train_only_runtime_records_actual500_and_keeps_all_failed_cases(self):
        bundle = self.bundle()
        source, path = self.fixture(500)
        args = SimpleNamespace(
            purpose=PURPOSE,
            candidate_method="sft-aligned",
            frozen_eval_manifest=bundle / "development_manifest.json",
            regression_jsonl=None,
            output=self.root / "reports",
            scratch_root=self.root / "scratch",
            merged_model=source,
            merge_provenance=path,
            image_id="image@sha256:" + "a" * 64,
            global_deadline_seconds=30,
        )

        @contextmanager
        def server(*unused):
            yield {}

        with (
            patch.object(serve_evaluate, "MERGED_MOUNT", source.parent),
            patch.object(serve_evaluate, "running_server", side_effect=server),
            patch.object(serve_evaluate, "server_environment", return_value={}),
            patch.object(serve_evaluate, "base_inventory", return_value={}),
            patch.object(serve_evaluate, "compositional_batches", side_effect=AssertionError("No final reads")),
            patch.object(serve_evaluate, "verify_regression", side_effect=AssertionError("No canary reads")),
            patch.object(ChatPolicy, "complete", side_effect=PolicyFailure("transport_error")),
        ):
            summary = serve_evaluate.run(args)
        self.assertEqual(500, summary["expected_checkpoint_step"])
        self.assertTrue(summary["not_valid_final_score"])
        for name in summary["reports"]:
            report = json.loads((args.output / name).read_text())
            self.assertEqual(36, report["case_count"])
            self.assertEqual(36, report["aggregate"]["failure_count"])
            self.assertEqual(0, report["aggregate"]["task_success_rate"])
            self.assertEqual("train", report["split"])

    def test500_arithmetic_report_and_sidecars_must_match_validated_recipe(self):
        fixture = test_arithmetic_serving.ArithmeticServingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        source, path = fixture.required_export()
        provenance = bind_step(json.loads(path.read_text()), 500)
        snapshot_path = path.with_name("pre-arithmetic-provenance.json")
        snapshot = json.loads(snapshot_path.read_text())
        snapshot.update({key: deepcopy(provenance[key]) for key in ("plan", "source_checkpoint", "merged")})
        write(snapshot_path, snapshot)
        audit = provenance["arithmetic_audit"]
        audit["report"]["checkpoint_step"] = 500
        audit["structural_snapshot_sha256"] = serve_evaluate._sha(snapshot_path)
        audit["report"]["merge_provenance_sha256"] = audit["structural_snapshot_sha256"]
        report_path = path.with_name("arithmetic-audit.json")
        write(report_path, audit["report"])
        audit["report_sha256"] = serve_evaluate._sha(report_path)
        write(path, provenance)
        self.assertEqual(500, serve_evaluate.verify_aligned_candidate(provenance))
        serve_evaluate.copy_verified_model(source, path, self.root / "audited500", checkpoint_mode="sft-aligned")
        audit["report"]["checkpoint_step"] = 100
        write(path, provenance)
        with self.assertRaises(ValueError):
            serve_evaluate.copy_verified_model(source, path, self.root / "wrong-audit", checkpoint_mode="sft-aligned")
        self.assertFalse((self.root / "wrong-audit").exists())


if __name__ == "__main__":
    unittest.main()
