"""Offline checks for explicit final benchmark dispatch and aligned checkpoint review."""

import hashlib
import json
import shutil
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from competition.ledgerpay import modal_evaluate, serve_evaluate
from competition.ledgerpay.compositional_freeze import _frozen_contents
from competition.ledgerpay.policy import ChatPolicy, PolicyFailure
from competition.ledgerpay.tests import test_modal_evaluate
from competition.ledgerpay.tests.test_serve_evaluate import merged_fixture
from competition.ledgerpay.training_diagnostic import PURPOSE, freeze
from competition.ledgerpay.training_preflight import MODEL, REVISION


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def final_fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    original = Path(__file__).parents[2] / "artifacts/ledgerpay-compositional-v1/freeze-manifest.json"
    shutil.copyfile(original, root / "frozen_eval_manifest.json")
    shutil.copyfile(original.with_name("execution-protocol.json"), root / "execution_protocol.json")
    for name, raw in _frozen_contents().items():
        (root / name).write_bytes(raw)
    return root / "frozen_eval_manifest.json"


def canary_fixture(root):
    rows = [
        {"id": str(i), "question": "Fixture question", "choices": ["one", "two", "three", "four"], "answer": 0}
        for i in range(24)
    ]
    path = root / "regression/questions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    question_hash = digest(path.read_bytes())
    write(
        path.parent / "manifest.json",
        {
            "questions_sha256": question_hash,
            "source_revision": serve_evaluate.CANARY_SOURCE_REVISION,
            "source_dataset": "cais/mmlu",
            "source_path": "anatomy/test-00000-of-00001.parquet",
            "question_count": 24,
            "selection": "first_24_rows_in_published_file_order_without_filtering",
        },
    )
    return path, question_hash


def aligned_training_review():
    manifest = {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "datasets_version": "5.0.1",
        "split_seed": 42,
        "validation_cases": 1,
        "source_sha256": "1" * 64,
        "template_sha256": "2" * 64,
        "pristine_template_sha256": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
        "splits": {
            name: {
                "case_ids": [name + "-only"],
                "case_count": 1,
                "row_count": 3,
                "source_row_sha256": {name + "-only": str(index + 3) * 64},
            }
            for index, name in enumerate(("train", "test"))
        },
    }
    manifest["tokenizer_files"] = {
        "tokenizer.json": "5" * 64,
        "tokenizer_config.json": "6" * 64,
        "chat_template.jinja": manifest["pristine_template_sha256"],
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    source_files = {
        "alignment-manifest.json": {"bytes": len(manifest_bytes), "sha256": digest(manifest_bytes)},
        "source-trajectories.jsonl": {"bytes": 1, "sha256": "1" * 64},
        "gemma-aligned.jinja": {"bytes": 1, "sha256": "2" * 64},
        "competition/ledgerpay/training_alignment.py": {"bytes": 1, "sha256": "7" * 64},
    }
    proof = {
        "schema": 1,
        "passed": True,
        "case_disjoint": True,
        "production_and_training_prefix_byte_and_token_equal": True,
        "historical_turns_unchanged": True,
        "supervision_contract": "native_final_assistant_marker_json_terminator",
        "decision_rows": 6,
        "split_row_counts": {"train": 3, "test": 3},
        "split_case_counts": {"train": 1, "test": 1},
    }
    recipe = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "max_steps": 100,
        "test_size": None,
        "force_chat_template": True,
        "train_on_last_assistant_only": True,
        "train_on_completions_only": True,
        "assistant_message_template": "<|turn>model\n<|channel>thought\n<channel|>",
        "report_to": "none",
        "push_to_hub": False,
        "trust_remote_code": False,
        "lora_r": 16,
        "use_peft": True,
        "bf16": True,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "output_dir": "/scratch/aligned-run/checkpoints",
        "chat_template": "/inputs/gemma-aligned.jinja",
    }
    proof.update(
        gpu_config_sha256=digest(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()),
        verifier_sha256="7" * 64,
        tokenizer_files=dict(manifest["tokenizer_files"]),
        production_batch={"passed": True, "batch_size": 1, "decision_rows": 6, "ownership_mismatches": 0},
        padding_batch={"passed": True, "batch_size": 4, "decision_rows": 6, "ownership_mismatches": 0},
    )
    launch = ["halo", "launch", "sft", "/scratch/aligned-run/smoke.yaml", "-n", "1"]
    metadata = {
        "status": "complete",
        "training_verified": True,
        "method": "sft-aligned",
        "steps": 100,
        "commands": [launch, [*launch, "--resume_from_checkpoint=/scratch/aligned-run/checkpoints/checkpoint-99"]],
        "alignment_runtime_proof": deepcopy(proof),
        "preflight": {"dataset": {"row_count": 6, "split_row_counts": {"train": 3, "test": 3}}},
        "source": {
            "files": source_files,
            "sha256": digest(json.dumps(source_files, sort_keys=True, separators=(",", ":")).encode()),
        },
    }
    documents = {
        "metadata.json": metadata,
        "smoke.yaml": recipe,
        "alignment-proof.json": proof,
        "alignment-manifest.json": manifest,
    }
    files = {
        name: {"bytes": len(raw := json.dumps(document, sort_keys=True).encode()), "sha256": digest(raw)}
        for name, document in documents.items()
    }
    return {
        "files": files,
        "metadata": metadata,
        "recipe": recipe,
        "alignment_proof": proof,
        "alignment_manifest": manifest,
    }


def rehash(provenance):
    plan = provenance["plan"]
    plan.pop("sha256", None)
    plan["sha256"] = digest(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode())
    return provenance


def aligned_export(root):
    source, path = merged_fixture(root)
    provenance = json.loads(path.read_text())
    checkpoint_files = {
        name: {"bytes": 1, "sha256": str(index + 1) * 64}
        for index, name in enumerate(("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"))
    }
    provenance["source_checkpoint"] = {"passed": True, "global_step": 100}
    provenance["plan"].update(
        method="sft-aligned",
        expected_step=100,
        source_run="aligned-run",
        source_checkpoint="/source/aligned-run/checkpoint-100",
        export_ready=True,
        output_volume="private-merged",
        run_name="export-100",
        aligned_validator_source_sha256=digest(Path(serve_evaluate.__file__).read_bytes()),
        training_provenance=aligned_training_review(),
        checkpoint_inventory={
            "files": checkpoint_files,
            "sha256": digest(json.dumps(checkpoint_files, sort_keys=True).encode()),
        },
    )
    write(path, rehash(provenance))
    return source, path


class CompositionalServingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = final_fixture(self.root / "frozen")
        self.execution = self.manifest.parent / "execution_protocol.json"
        self.canary, question_hash = canary_fixture(self.root / "frozen")
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        for module in (serve_evaluate, modal_evaluate):
            self.patches.enter_context(patch.object(module, "CANARY_QUESTIONS_SHA256", question_hash))

    def test_exact_freeze_seeds_and_pinned_canary_fail_closed(self):
        manifest, execution, batches = serve_evaluate.compositional_batches(self.manifest, self.execution)
        self.assertEqual([71001, 71002, 71003], [seed for seed, _ in batches])
        self.assertEqual([72, 72, 72], [len(cases) for _, cases in batches])
        self.assertEqual(216, execution["episodes_per_model"])
        self.assertEqual([case.case.case_id for case in batches[0][1]], [case.case.case_id for case in batches[1][1]])
        self.assertEqual([case.case.case_id for case in batches[0][1]], [case.case.case_id for case in batches[2][1]])
        with self.assertRaisesRegex(ValueError, "execution protocol"):
            serve_evaluate.compositional_batches(self.manifest, None)
        self.assertEqual(72, manifest["case_count"])
        self.assertEqual(24, len(serve_evaluate.verify_compositional_canary(self.canary)[0]))
        with self.assertRaises(ValueError):
            serve_evaluate.verify_compositional_canary(None)
        current = json.loads((self.canary.parent / "manifest.json").read_text())
        write(self.canary.parent / "manifest.json", {**current, "source_revision": "wrong"})
        with self.assertRaisesRegex(ValueError, "source revision"):
            serve_evaluate.verify_compositional_canary(self.canary)
        changed = self.manifest.read_text().replace('"case_count": 72', '"case_count": 71')
        self.manifest.write_text(changed)
        with self.assertRaisesRegex(ValueError, "committed"):
            serve_evaluate.compositional_batches(self.manifest, self.execution)

    def test_execution_wrapper_rejects_replacement_and_keeps_original_budget_byte_exact(self):
        original = self.manifest.read_bytes()
        self.assertEqual(216, json.loads(original)["maximum_action_attempts_per_model"])
        execution = json.loads(self.execution.read_text())
        self.assertEqual(648, execution["maximum_investigation_action_attempts_per_model"])
        self.assertEqual(720, execution["maximum_total_action_attempts_per_model"])
        self.assertTrue(execution["supersedes_execution_multiplicity_only"])
        execution["episodes_per_model"] = 72
        write(self.execution, execution)
        with self.assertRaisesRegex(ValueError, "prospective execution"):
            serve_evaluate.compositional_batches(self.manifest, self.execution)
        self.assertEqual(original, self.manifest.read_bytes())

    def test_aligned_review_is_explicit_and_does_not_relax_legacy_step20(self):
        source, provenance = aligned_export(self.root)
        serve_evaluate.verify_aligned_candidate(json.loads(provenance.read_text()))
        with self.assertRaisesRegex(ValueError, "stock-merged"):
            serve_evaluate.copy_verified_model(source, provenance, self.root / "legacy-copy")
        copied = serve_evaluate.copy_verified_model(
            source, provenance, self.root / "aligned-copy", checkpoint_mode="sft-aligned"
        )
        self.assertEqual(100, copied["export_provenance"]["source_checkpoint"]["global_step"])
        original = json.loads(provenance.read_text())
        for label in ("step", "method", "path", "validator", "mask", "inventory"):
            candidate = deepcopy(original)
            if label == "step":
                candidate["source_checkpoint"]["global_step"] = 20
            elif label == "method":
                candidate["plan"]["method"] = "sft"
            elif label == "path":
                candidate["plan"]["source_checkpoint"] = "/source/aligned-run/checkpoint-99"
            elif label == "validator":
                candidate["plan"]["aligned_validator_source_sha256"] = "0" * 64
            elif label == "mask":
                candidate["plan"]["training_provenance"]["alignment_proof"]["passed"] = False
            else:
                candidate["plan"]["checkpoint_inventory"] = {}
            with self.subTest(label=label), self.assertRaises(ValueError):
                serve_evaluate.verify_aligned_candidate(rehash(candidate))

    def test_shared_validator_binds_actual_proof_config_source_assets_and_batch_coverage(self):
        original = aligned_training_review()
        validate = serve_evaluate.build_aligned_training_validator()
        self.assertIs(original, validate(original, "aligned-run"))
        for label in (
            "config",
            "verifier",
            "tokenizer",
            "extra_config",
            "production_passed",
            "padding_passed",
            "production_rows",
            "padding_rows",
            "production_mismatch",
            "padding_mismatch",
        ):
            candidate = deepcopy(original)
            proof = candidate["alignment_proof"]
            if label == "config":
                proof["gpu_config_sha256"] = "0" * 64
            elif label == "verifier":
                proof["verifier_sha256"] = "0" * 64
            elif label == "tokenizer":
                proof["tokenizer_files"]["tokenizer.json"] = "0" * 64
            elif label == "extra_config":
                proof["tokenizer_files"]["config.json"] = "0" * 64
            else:
                group, field = label.split("_", 1)
                target = proof[group + "_batch"]
                target[{"passed": "passed", "rows": "decision_rows", "mismatch": "ownership_mismatches"}[field]] = (
                    False if field == "passed" else 5 if field == "rows" else 1
                )
            # Keep the completion metadata's proof equal, so rejection tests the actual binding/coverage.
            candidate["metadata"]["alignment_runtime_proof"] = deepcopy(proof)
            with self.subTest(label=label), self.assertRaises(ValueError):
                validate(candidate, "aligned-run")
        with_config = deepcopy(original)
        with_config["alignment_proof"]["tokenizer_files"]["config.json"] = (
            "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3"
        )
        with_config["metadata"]["alignment_runtime_proof"] = deepcopy(with_config["alignment_proof"])
        validate(with_config, "aligned-run")

    def test_new_bundle_plan_is_explicit_hash_bound_and_canary_required(self):
        bundle = self.root / "bundle"
        source_root = Path(serve_evaluate.__file__).parent
        for relative in modal_evaluate.COMPOSITIONAL_PACKAGE_FILES:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_root / target.name, target)
        for name in modal_evaluate.FROZEN_FILES:
            shutil.copyfile(self.manifest.parent / name, bundle / name)
        shutil.copytree(self.canary.parent, bundle / "regression")
        shutil.copyfile(self.execution, bundle / "execution_protocol.json")
        _, review = aligned_export(self.root)
        plan = modal_evaluate.evaluation_plan(
            bundle,
            "final-candidate",
            "private-merged",
            "export-100",
            "private-reports",
            export_review=review,
            benchmark=serve_evaluate.COMPOSITIONAL_BENCHMARK,
            candidate_method="sft-aligned",
        )
        self.assertFalse(plan["evaluation_ready"])
        self.assertEqual(100, plan["expected_checkpoint_step"])
        self.assertEqual(["--benchmark", serve_evaluate.COMPOSITIONAL_BENCHMARK], plan["command"][-2:])
        self.assertIn("--regression-jsonl", plan["command"])
        with self.assertRaises(ValueError):
            modal_evaluate.build_input_reader()(bundle)
        (bundle / "regression/questions.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            modal_evaluate.build_input_reader(benchmark=serve_evaluate.COMPOSITIONAL_BENCHMARK)(bundle)

    def test_single_cli_preserves_all_failures_and_unverified_endpoint_scope(self):
        args = SimpleNamespace(
            benchmark=serve_evaluate.COMPOSITIONAL_BENCHMARK,
            candidate_method="sft-aligned",
            frozen_eval_manifest=self.manifest,
            execution_protocol=self.execution,
            regression_jsonl=self.canary,
            base_url="http://127.0.0.1:19001/v1",
            model="external-model",
            api_key_env="",
            output=self.root / "single",
            global_deadline_seconds=30,
        )
        with patch.object(ChatPolicy, "complete", side_effect=PolicyFailure("transport_error")):
            summary = serve_evaluate.score_single(args)
        self.assertEqual("complete", summary["status"])
        self.assertFalse(summary["serving_identity_verified"])
        self.assertFalse(summary["comparison_complete"])
        self.assertEqual((216, 0, 216), (summary["case_count"], summary["success_count"], summary["failure_count"]))
        self.assertEqual([71001, 71002, 71003], [point["seed"] for point in summary["points"]])
        self.assertEqual(3, len(summary["reports"]))
        for name in summary["reports"]:
            report = json.loads((args.output / name).read_text())
            self.assertEqual(72, report["case_count"])
            self.assertEqual(216, report["usage"]["request_limit"])
            self.assertEqual(serve_evaluate.COMPOSITIONAL_BENCHMARK, report["benchmark"])
        canary = json.loads((args.output / "model-regression.json").read_text())
        self.assertEqual(24, canary["unique_question_count"])
        self.assertEqual(72, canary["episode_count"])
        self.assertEqual(72, canary["failure_count"])

    def test_pair_keeps_all_six_points_sequential_identity_path_and_canary_seeds(self):
        source, provenance = aligned_export(self.root)
        args = SimpleNamespace(
            benchmark=serve_evaluate.COMPOSITIONAL_BENCHMARK,
            candidate_method="sft-aligned",
            frozen_eval_manifest=self.manifest,
            execution_protocol=self.execution,
            regression_jsonl=self.canary,
            output=self.root / "reports",
            scratch_root=self.root / "scratch",
            merged_model=source,
            merge_provenance=provenance,
            image_id="image@sha256:" + "a" * 64,
            global_deadline_seconds=30,
        )
        lifecycle = []

        @contextmanager
        def server(model, alias, *unused):
            phase = "base" if alias == MODEL else "trained"
            lifecycle.append("start-" + phase)
            try:
                yield {}
            finally:
                lifecycle.append("stop-" + phase)

        with (
            patch.object(serve_evaluate, "MERGED_MOUNT", source.parent),
            patch.object(serve_evaluate, "running_server", side_effect=server),
            patch.object(serve_evaluate, "server_environment", return_value={}),
            patch.object(serve_evaluate, "base_inventory", return_value={}),
            patch.object(ChatPolicy, "complete", side_effect=PolicyFailure("transport_error")),
        ):
            summary = serve_evaluate.run(args)
        self.assertTrue(summary["comparison_complete"])
        self.assertEqual(["start-base", "stop-base", "start-trained", "stop-trained"], lifecycle)
        self.assertEqual([71001, 71002, 71003], summary["comparison"]["seeds"])
        self.assertEqual(3, len(summary["comparison"]["points"]))
        self.assertEqual(216, summary["comparison"]["case_count_per_model"])
        self.assertEqual(72, summary["comparison"]["unique_case_count_per_model"])
        self.assertTrue(
            all(
                point["base"]["case_count"] == point["trained"]["case_count"] == 72
                for point in summary["comparison"]["points"]
            )
        )
        self.assertEqual(6, len(summary["reports"]))
        for phase in ("base", "trained"):
            report = json.loads((args.output / f"{phase}-regression.json").read_text())
            self.assertEqual(24, report["unique_question_count"])
            self.assertEqual(72, report["episode_count"])
            self.assertEqual([71001, 71002, 71003], [row["seed"] for row in report["seeds"]])

    def test_single_alias_failure_retains_raw_report_and_never_claims_comparison(self):
        args = SimpleNamespace(
            benchmark=serve_evaluate.COMPOSITIONAL_BENCHMARK,
            candidate_method="sft-aligned",
            frozen_eval_manifest=self.manifest,
            execution_protocol=self.execution,
            regression_jsonl=self.canary,
            base_url="http://127.0.0.1:19001/v1",
            model="requested-model",
            api_key_env="",
            output=self.root / "alias-failure",
            global_deadline_seconds=30,
        )
        original = serve_evaluate.evaluate_model

        def wrong_alias(cases, policy):
            report = original(cases, policy)
            report["request_traces"] = [{"returned_model": "wrong-model", "error_type": None}]
            return report

        with (
            patch.object(ChatPolicy, "complete", side_effect=PolicyFailure("transport_error")),
            patch.object(serve_evaluate, "evaluate_model", side_effect=wrong_alias),
            self.assertRaisesRegex(ValueError, "serving alias"),
        ):
            serve_evaluate.score_single(args)
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual("failed", summary["status"])
        self.assertFalse(summary["comparison_complete"])
        self.assertEqual(1, len(summary["reports"]))
        report = json.loads((args.output / summary["reports"][0]).read_text())
        self.assertEqual("wrong-model", report["request_traces"][0]["returned_model"])
        self.assertEqual(72, report["aggregate"]["failure_count"])

    def test_standalone_score_cli_selects_only_explicit_benchmark_without_server(self):
        with (
            patch.object(serve_evaluate, "score_single") as score,
            patch.object(serve_evaluate, "running_server") as server,
        ):
            serve_evaluate.main(
                [
                    "score",
                    "--benchmark",
                    serve_evaluate.COMPOSITIONAL_BENCHMARK,
                    "--frozen-eval-manifest",
                    str(self.manifest),
                    "--execution-protocol",
                    str(self.execution),
                    "--regression-jsonl",
                    str(self.canary),
                    "--base-url",
                    "http://127.0.0.1:19001/v1",
                    "--model",
                    "chosen-model",
                    "--output",
                    str(self.root / "cli"),
                ]
            )
        server.assert_not_called()
        self.assertEqual("chosen-model", score.call_args.args[0].model)
        self.assertEqual(serve_evaluate.COMPOSITIONAL_BENCHMARK, score.call_args.args[0].benchmark)

    def test_failed_final_reports_are_full_bytes_with_inventory_and_caps(self):
        run = self.root / "failed-run"
        reports = run / "reports"
        reports.mkdir(parents=True)
        full = ('{"fictional_trace":"' + "x" * 1_400_000 + '"}\n').encode()
        (reports / "base-seed71001.json").write_bytes(full)
        (reports / "serving-identity-base.json").write_bytes(b'{"ready":true}\n')
        (reports / "base-model-inventory.json").write_bytes(b'{"files":{}}\n')
        (reports / "source-gold.json").write_bytes(b'"never copy"')
        (reports / "trained-seed71002.json").write_bytes(b"x" * 10_000_001)
        destination = self.root / "persisted/final"
        failure = destination.with_name(destination.name + "-failure-artifacts")
        failure.mkdir(parents=True)
        (failure / "metadata.json").write_text('{"status":"failed"}')
        volume = Mock()
        inventory = modal_evaluate.build_failed_report_writer()(run, destination, volume, 4_000_000)
        self.assertEqual(full, (failure / "reports/base-seed71001.json").read_bytes())
        self.assertEqual(digest(full), inventory["files"]["base-seed71001.json"]["sha256"])
        self.assertFalse(inventory["comparison_complete"])
        self.assertFalse(inventory["automatic_retry"])
        self.assertNotIn("source-gold.json", inventory["files"])
        self.assertFalse((failure / "reports/source-gold.json").exists())
        self.assertFalse((failure / "reports/trained-seed71002.json").exists())
        self.assertEqual("exceeds_per_file_cap_not_truncated", inventory["unavailable"]["trained-seed71002.json"])
        volume.commit.assert_called_once()
        self.assertTrue((failure / "raw-report-inventory.json").is_file())

    def test_aligned100_development_reads_only_train_family_data(self):
        development = self.root / "development"
        freeze(development)
        source, provenance = aligned_export(self.root)
        bundle = self.root / "development-bundle"
        source_root = Path(serve_evaluate.__file__).parent
        for relative in modal_evaluate.PACKAGE_FILES:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_root / target.name, target)
        for path in development.iterdir():
            shutil.copyfile(path, bundle / path.name)
        with patch.object(modal_evaluate, "compositional_batches", side_effect=AssertionError("No final plan in dev")):
            plan = modal_evaluate.evaluation_plan(
                bundle,
                "development-aligned",
                "private-merged",
                "export-100",
                "private-reports",
                export_review=provenance,
                purpose=PURPOSE,
                candidate_method="sft-aligned",
            )
        self.assertTrue(plan["not_valid_final_score"])
        self.assertEqual("sft-aligned", plan["candidate_method"])
        self.assertNotIn("--execution-protocol", plan["command"])
        self.assertNotIn("--benchmark", plan["command"])
        self.assertNotIn("frozen_eval_manifest.json", {Path(name).name for name in plan["bundle_inventory"]["files"]})
        args = SimpleNamespace(
            purpose=PURPOSE,
            candidate_method="sft-aligned",
            frozen_eval_manifest=development / "development_manifest.json",
            regression_jsonl=None,
            output=self.root / "dev-reports",
            scratch_root=self.root / "dev-scratch",
            merged_model=source,
            merge_provenance=provenance,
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
            patch.object(serve_evaluate, "compositional_batches", side_effect=AssertionError("No final cases in dev")),
            patch.object(ChatPolicy, "complete", side_effect=PolicyFailure("transport_error")),
        ):
            summary = serve_evaluate.run(args)
        self.assertTrue(summary["not_valid_final_score"])
        self.assertEqual("sft-aligned", summary["candidate_method"])
        self.assertEqual(100, summary["expected_checkpoint_step"])
        self.assertEqual(2, len(summary["reports"]))
        self.assertNotIn("execution_protocol", summary)
        for name in summary["reports"]:
            report = json.loads((args.output / name).read_text())
            self.assertEqual(36, report["case_count"])
            self.assertEqual("train", report["split"])
            self.assertTrue(report["not_valid_final_score"])

    def test_old_modal_default_plan_does_not_gain_new_benchmark_fields(self):
        fixture = test_modal_evaluate.ModalEvaluationTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        plan = fixture.plan(billing=False)
        self.assertNotIn("benchmark", plan)
        self.assertNotIn("expected_checkpoint_step", plan)
        self.assertNotIn("--benchmark", plan["command"])


if __name__ == "__main__":
    unittest.main()
