"""Offline checks for the private CPU export boundary and complete shard persistence."""

import builtins
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpay.modal_export import (
    RESOURCE_PARAMETERS,
    build_checkpoint_reader,
    build_merged_reader,
    build_training_reader,
    export_plan,
    main,
    make_export_worker,
    submit,
)
from competition.ledgerpay.tests import test_modal_smoke, test_training_preflight
from competition.ledgerpay.training_preflight import MODEL, REVISION


def merged_fixture(root, base_index):
    root.mkdir(parents=True)
    name = "model.language_model.layers.0.self_attn.k_proj.weight"
    header = json.dumps({name: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    (root / "model-00001-of-00001.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
    (root / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]})
    )
    index = {"metadata": {"total_size": 2}, "weight_map": {name: "model-00001-of-00001.safetensors"}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    base_index.parent.mkdir(parents=True)
    base_index.write_text(json.dumps(index))


class ModalExportTests(unittest.TestCase):
    setUp = test_modal_smoke.ModalSmokeTests.setUp
    billing_file = test_modal_smoke.ModalSmokeTests.billing_file

    def prepare(self, billing=False):
        bundle = self.root / "helpers"
        package = bundle / "competition/ledgerpay"
        package.mkdir(parents=True, exist_ok=True)
        source = Path(__file__).resolve().parents[1]
        for name in ("__init__.py", "run_smoke.py", "training_preflight.py", "model_reference.py"):
            shutil.copyfile(source / name, package / name)
        checkpoint = self.root / "checkpoint-20"
        if not checkpoint.exists():
            test_training_preflight._checkpoint(checkpoint)
            (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 20}))
        review = self.root / "checkpoint-review.json"
        review.write_text(json.dumps(build_checkpoint_reader()(checkpoint)))
        plan = export_plan(
            bundle,
            "offline-export",
            "private-training",
            "private-export",
            self.billing_file(free_volume_storage_headroom_gib=100) if billing else None,
            "offline-workspace",
            review,
        )
        return plan, checkpoint

    def aligned_review(self, steps=100):
        root = self.root / "aligned-review"
        root.mkdir(exist_ok=True)
        recipe = {
            "model_name_or_path": MODEL,
            "model_revision": REVISION,
            "max_steps": steps,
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
        manifest = {
            "schema": 1,
            "model": MODEL,
            "revision": REVISION,
            "datasets_version": "5.0.1",
            "source_sha256": "1" * 64,
            "template_sha256": "2" * 64,
            "split_seed": 42,
            "validation_cases": 1,
            "pristine_template_sha256": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
            "splits": {
                name: {"case_ids": [name], "case_count": 1, "row_count": 2, "source_row_sha256": {name: "3" * 64}}
                for name in ("train", "test")
            },
        }
        manifest["tokenizer_files"] = {
            "tokenizer.json": "4" * 64,
            "tokenizer_config.json": "5" * 64,
            "chat_template.jinja": manifest["pristine_template_sha256"],
        }
        raw = json.dumps(manifest)
        (root / "alignment-manifest.json").write_text(raw)
        files = {
            "alignment-manifest.json": {"bytes": len(raw), "sha256": hashlib.sha256(raw.encode()).hexdigest()},
            "source-trajectories.jsonl": {"bytes": 1, "sha256": "1" * 64},
            "gemma-aligned.jinja": {"bytes": 1, "sha256": "2" * 64},
            "competition/ledgerpay/training_alignment.py": {"bytes": 1, "sha256": "6" * 64},
        }
        proof = {
            "schema": 1,
            "passed": True,
            "supervision_contract": "native_final_assistant_marker_json_terminator",
            "decision_rows": 4,
            "split_row_counts": {"train": 2, "test": 2},
            "split_case_counts": {"train": 1, "test": 1},
            "case_disjoint": True,
            "production_and_training_prefix_byte_and_token_equal": True,
            "historical_turns_unchanged": True,
            "gpu_config_sha256": hashlib.sha256(
                json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "verifier_sha256": "6" * 64,
            "tokenizer_files": dict(manifest["tokenizer_files"]),
            "production_batch": {"passed": True, "batch_size": 1, "decision_rows": 4, "ownership_mismatches": 0},
            "padding_batch": {"passed": True, "batch_size": 4, "decision_rows": 4, "ownership_mismatches": 0},
        }
        launch = ["halo", "launch", "sft", "/scratch/aligned-run/smoke.yaml", "-n", "1"]
        metadata = {
            "status": "complete",
            "training_verified": True,
            "method": "sft-aligned",
            "steps": steps,
            "commands": [
                launch,
                [*launch, f"--resume_from_checkpoint=/scratch/aligned-run/checkpoints/checkpoint-{steps - 1}"],
            ],
            "alignment_runtime_proof": proof,
            "preflight": {"dataset": {"row_count": 4, "split_row_counts": {"train": 2, "test": 2}}},
            "source": {
                "files": files,
                "sha256": hashlib.sha256(
                    json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            },
        }
        for name, value in (("metadata.json", metadata), ("smoke.yaml", recipe), ("alignment-proof.json", proof)):
            (root / name).write_text(json.dumps(value))
        return root

    def test_aligned_plan_requires_explicit_review_and_derives_step_and_checkpoint(self):
        legacy, _ = self.prepare()
        self.assertEqual("/source/ledgerpay-gemma-sft-20/checkpoint-20", legacy["source_checkpoint"])
        self.assertNotIn("method", legacy)
        root = self.aligned_review()
        plan = export_plan(
            Path(legacy["bundle"]),
            "aligned-export",
            "private-training",
            "private-export",
            method="sft-aligned",
            source_run="aligned-run",
            training_review=root,
        )
        self.assertEqual(100, plan["expected_step"])
        self.assertEqual("/source/aligned-run/checkpoint-100", plan["source_checkpoint"])
        self.assertIn(plan["source_checkpoint"], plan["command"])
        self.assertFalse(plan["export_ready"])
        with self.assertRaises(ValueError):
            export_plan(
                Path(legacy["bundle"]), "aligned-export", "private-training", "private-export", method="sft-aligned"
            )
        with self.assertRaises(ValueError):
            export_plan(
                Path(legacy["bundle"]), "aligned-export", "private-training", "private-export", training_review=root
            )

    def test_aligned_500_plan_derives_checkpoint_from_the_complete_training_recipe(self):
        legacy, _ = self.prepare()
        plan = export_plan(
            Path(legacy["bundle"]),
            "aligned-500-export",
            "private-training",
            "private-export",
            method="sft-aligned",
            source_run="aligned-run",
            training_review=self.aligned_review(500),
        )
        self.assertEqual(500, plan["expected_step"])
        self.assertEqual("/source/aligned-run/checkpoint-500", plan["source_checkpoint"])
        self.assertIn(plan["source_checkpoint"], plan["command"])
        self.assertEqual(500, plan["training_provenance"]["metadata"]["steps"])
        self.assertIn("checkpoint-499", plan["training_provenance"]["metadata"]["commands"][1][-1])
        self.assertEqual(dict(RESOURCE_PARAMETERS), plan["resources"])
        self.assertEqual(64 * 1024**3, plan["max_durable_artifact_bytes"])

    def test_coherent_but_unapproved_training_steps_do_not_become_export_steps(self):
        legacy, _ = self.prepare()
        for steps in (20, 99, 101, 499, 501, True, 100.0):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                export_plan(
                    Path(legacy["bundle"]),
                    "aligned-export",
                    "private-training",
                    "private-export",
                    method="sft-aligned",
                    source_run="aligned-run",
                    training_review=self.aligned_review(steps),
                )

    def test_aligned_review_accepts_only_the_selected_mount_alias(self):
        evidence = self.aligned_review()
        volume = self.root / "training-volume"
        target = volume / "aligned-run"
        target.parent.mkdir()
        shutil.copytree(evidence, target)
        mount = self.root / "source-mount"
        mount.symlink_to(volume, target_is_directory=True)
        reader = build_training_reader()
        self.assertEqual(reader(evidence, "aligned-run"), reader(mount / "aligned-run", "aligned-run", mount))
        with self.assertRaises(ValueError):
            reader(mount / "aligned-run", "aligned-run")
        nested = volume / "nested"
        nested.symlink_to(evidence, target_is_directory=True)
        with self.assertRaises(ValueError):
            reader(mount / "nested", "aligned-run", mount)
        with self.assertRaises(ValueError):
            reader(mount / "aligned-run/../aligned-run", "aligned-run", mount)

    def test_aligned_evidence_rejects_wrong_method_step_resume_masks_and_source(self):
        root = self.aligned_review()
        reader = build_training_reader()
        reader(root, "aligned-run")
        for name, key, value in (
            ("metadata.json", "method", "sft"),
            ("metadata.json", "steps", True),
            ("metadata.json", "status", "failed"),
            ("metadata.json", "commands", []),
            ("smoke.yaml", "max_steps", 20),
            ("smoke.yaml", "train_on_last_assistant_only", False),
            ("alignment-proof.json", "decision_rows", 3),
            ("alignment-manifest.json", "source_sha256", "0" * 64),
        ):
            with self.subTest(name=name, key=key):
                original = (root / name).read_text()
                changed = json.loads(original)
                changed[key] = value
                (root / name).write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    reader(root, "aligned-run")
                (root / name).write_text(original)
        with self.assertRaises(ValueError):
            reader(root, "other-run")
        (root / "smoke.yaml").unlink()
        (root / "smoke.yaml").symlink_to(root / "metadata.json")
        with self.assertRaises(ValueError):
            reader(root, "aligned-run")

    def test_staged_helpers_import_without_the_source_checkout(self):
        plan, _ = self.prepare()
        result = subprocess.run(
            [
                "python",
                "-c",
                "from competition.ledgerpay.run_smoke import verify_local_scratch; "
                "from competition.ledgerpay.training_preflight import check_checkpoint, MODEL; "
                "from competition.ledgerpay.model_reference import MODEL as pinned; assert MODEL == pinned",
            ],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": plan["bundle"], "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_dry_run_never_imports_modal_or_creates_account_resources(self):
        plan, _ = self.prepare()
        out = io.StringIO()
        with redirect_stdout(out), patch("builtins.__import__", wraps=builtins.__import__) as imports:
            self.assertEqual(
                0,
                main(
                    [
                        "--bundle",
                        plan["bundle"],
                        "--run-name",
                        "offline-export",
                        "--source-volume",
                        "private-training",
                        "--output-volume",
                        "private-export",
                        "--dry-run",
                    ]
                ),
            )
        self.assertFalse(any(call.args[0] == "modal" for call in imports.call_args_list))
        self.assertFalse(json.loads(out.getvalue())["plan"]["export_ready"])
        self.assertNotIn("gpu", dict(RESOURCE_PARAMETERS))
        self.assertEqual(524288, dict(RESOURCE_PARAMETERS)["ephemeral_disk"])

    def test_billing_headroom_missing_evidence_and_changed_source_block_submission(self):
        plan, _ = self.prepare()
        with self.assertRaisesRegex(ValueError, "complete unchanged"):
            submit(plan, plan["sha256"])
        with self.assertRaisesRegex(ValueError, "64 GiB"):
            export_plan(
                Path(plan["bundle"]),
                "offline-export",
                "private-training",
                "private-export",
                self.billing_file(free_volume_storage_headroom_gib=63),
                "offline-workspace",
            )
        plan, _ = self.prepare(billing=True)
        plan["resources"]["cpu"] = (1, 1)
        with self.assertRaises(ValueError):
            submit(plan, plan["sha256"])
        self.assertEqual((8.0, 8.0), dict(RESOURCE_PARAMETERS)["cpu"])

    def test_helper_and_checkpoint_inventories_reject_secrets_symlinks_and_mutations(self):
        plan, checkpoint = self.prepare()
        target = checkpoint / "extra"
        target.symlink_to(checkpoint / "trainer_state.json")
        with self.assertRaises(ValueError):
            build_checkpoint_reader()(checkpoint)
        target.unlink()
        (Path(plan["bundle"]) / ".env").write_text("offline fixture")
        with self.assertRaises(ValueError):
            export_plan(Path(plan["bundle"]), "offline-export", "private-training", "private-export")

    def test_only_the_explicit_platform_mount_alias_is_allowed(self):
        _, checkpoint = self.prepare()
        target = self.root / "volume/run/checkpoint-20"
        target.parent.mkdir(parents=True)
        shutil.copytree(checkpoint, target)
        mount = self.root / "source"
        mount.symlink_to(self.root / "volume", target_is_directory=True)
        logical = mount / "run/checkpoint-20"
        reader = build_checkpoint_reader()
        self.assertEqual(reader(checkpoint), reader(logical, trusted_mount=mount))
        for path in (
            logical,
            mount,
            mount / "run/../run/checkpoint-20",
            checkpoint,
            self.root / "source-sibling/run/checkpoint-20",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                reader(path) if path == logical else reader(path, trusted_mount=mount)
        escape = self.root / "volume/escape"
        escape.symlink_to(checkpoint.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            reader(mount / "escape/checkpoint-20", trusted_mount=mount)
        (target / "README.md").symlink_to(checkpoint / "trainer_state.json")
        with self.assertRaises(ValueError):
            reader(logical, trusted_mount=mount)

    def test_merged_reader_requires_complete_pinned_base_tensor_coverage(self):
        root, base = self.root / "merged", self.root / "base/index.json"
        merged_fixture(root, base)
        self.assertTrue(build_merged_reader()(root, base)["structural_verified"])
        base.write_text(json.dumps({"weight_map": {"missing": "other.safetensors"}}))
        with self.assertRaises(ValueError):
            build_merged_reader()(root, base)

    def test_truncated_merged_shard_and_output_symlinks_are_rejected(self):
        root, base = self.root / "merged", self.root / "base/index.json"
        merged_fixture(root, base)
        shard = root / "model-00001-of-00001.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            build_merged_reader()(root, base)
        link = self.root / "merged-link"
        link.symlink_to(root)
        with self.assertRaises(ValueError):
            build_merged_reader()(link, base)

    def test_root_gitattributes_is_hashed_but_other_hidden_files_are_rejected(self):
        root, base = self.root / "merged", self.root / "base/index.json"
        merged_fixture(root, base)
        (root / ".gitattributes").write_text("*.safetensors filter=lfs\n")
        report = build_merged_reader()(root, base)
        self.assertEqual(64, len(report["files"][".gitattributes"]["sha256"]))
        (root / ".env").write_text("offline fixture")
        with self.assertRaises(ValueError):
            build_merged_reader()(root, base)
        (root / ".env").unlink()
        nested = root / "original_adapter_config/.hidden"
        nested.mkdir(parents=True)
        with self.assertRaises(ValueError):
            build_merged_reader()(root, base)
        (nested / "file.json").write_text("{}")
        with self.assertRaises(ValueError):
            build_merged_reader()(root, base)

    def test_boolean_safetensors_offsets_are_not_certified_as_integers(self):
        root, base = self.root / "merged", self.root / "base/index.json"
        merged_fixture(root, base)
        shard = root / "model-00001-of-00001.safetensors"
        raw = shard.read_bytes()
        length = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8 : 8 + length])
        next(iter(header.values()))["data_offsets"] = [False, 2]
        encoded = json.dumps(header).encode()
        shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + length :])
        with self.assertRaises(ValueError):
            build_merged_reader()(root, base)

    def _worker(
        self, fail=False, oversized=False, probe_fail=False, aligned=False, evidence_changed=False, wrong_step=False
    ):
        plan, checkpoint = self.prepare(billing=True)
        if aligned:
            evidence = self.aligned_review()
            plan = export_plan(
                Path(plan["bundle"]),
                plan["run_name"],
                plan["source_volume"],
                plan["output_volume"],
                Path(plan["billing_evidence_file"]),
                plan["workspace"],
                Path(plan["checkpoint_review_file"]),
                "sft-aligned",
                "aligned-run",
                evidence,
            )
            target = self.root / "source-volume/aligned-run/checkpoint-100"
            target.parent.mkdir(parents=True)
            shutil.copytree(checkpoint, target)
            checkpoint = target
            for item in evidence.iterdir():
                shutil.copyfile(item, checkpoint.parent / item.name)
            (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 100}))
            plan["checkpoint_inventory"] = build_checkpoint_reader()(checkpoint)
            if evidence_changed:
                (checkpoint.parent / "alignment-proof.json").write_text("{}")
        if not aligned:
            plan["source_checkpoint"] = str(checkpoint)
        plan["artifact_path"] = str(self.root / "durable/offline-export")
        if oversized:
            plan["max_durable_artifact_bytes"] = 1
        run = self.root / "scratch/offline-export"
        volume = Mock()

        def command(arguments, **kwargs):
            if arguments[0] == "python":
                if probe_fail:
                    return subprocess.CompletedProcess(
                        arguments, 1, stdout="preflight stdout\n", stderr="failure offline-only-hf-key\n"
                    )
                return subprocess.CompletedProcess(
                    arguments,
                    0,
                    stdout=json.dumps({"global_step": 20 if wrong_step or not aligned else 100, "passed": True}),
                )
            if fail:
                raise subprocess.CalledProcessError(1, arguments)
            base = (
                run
                / "cache/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots"
                / REVISION
                / "model.safetensors.index.json"
            )
            merged_fixture(run / "merged", base)
            return subprocess.CompletedProcess(arguments, 0)

        with (
            patch(
                "competition.ledgerpay.modal_export.Path",
                side_effect=lambda value: self.root / "scratch"
                if value == "/tmp/ledgerpay-export"
                else self.root / "source-volume"
                if value == "/source" and aligned
                else self.root / "source-volume" / str(value).removeprefix("/source/")
                if aligned and str(value).startswith("/source/")
                else self.root
                if value == "/source"
                else Path(value),
            ),
            patch("competition.ledgerpay.modal_export.subprocess.run", side_effect=command),
        ):
            if fail or oversized or probe_fail or evidence_changed or wrong_step:
                with self.assertRaises(RuntimeError):
                    make_export_worker(volume)(plan)
                self.assertFalse(Path(plan["artifact_path"]).exists())
                self.assertTrue(Path(plan["artifact_path"] + "-failure-artifacts/metadata.json").exists())
                if probe_fail:
                    failure = Path(plan["artifact_path"] + "-failure-artifacts")
                    self.assertEqual(
                        "preflight", json.loads((failure / "metadata.json").read_text())["runner"]["status"]
                    )
                    self.assertIn("preflight stdout", (failure / "train.log").read_text())
                    self.assertNotIn("offline-only-hf-key", (failure / "train.log").read_text())
            else:
                result = make_export_worker(volume)(plan)
                self.assertTrue(result["structural_verified"])
                destination = Path(plan["artifact_path"])
                self.assertTrue((destination / "merged/model.safetensors.index.json").is_file())
                self.assertTrue((destination / "provenance.json").is_file())
                self.assertFalse((destination / "cache").exists())
        volume.commit.assert_called_once_with()

    def test_aligned_worker_checks_remote_evidence_and_step_before_persisting(self):
        self._worker(aligned=True)

    def test_aligned_worker_rejects_changed_remote_training_evidence(self):
        self._worker(aligned=True, evidence_changed=True)

    def test_aligned_worker_rejects_wrong_probe_step(self):
        self._worker(aligned=True, wrong_step=True)

    def test_worker_commits_only_verified_model_and_provenance(self):
        self._worker()

    def test_failed_merge_commits_only_sanitized_diagnostics(self):
        self._worker(fail=True)

    def test_output_budget_is_checked_before_durable_copy(self):
        self._worker(oversized=True)

    def test_failed_preflight_keeps_phase_and_redacted_captured_output(self):
        with patch.dict(os.environ, {"HF_TOKEN": "offline-only-hf-key"}), redirect_stderr(io.StringIO()):
            self._worker(probe_fail=True)


if __name__ == "__main__":
    unittest.main()
