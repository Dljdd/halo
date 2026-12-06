"""Offline checks for the private CPU export boundary and complete shard persistence."""

import builtins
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
    export_plan,
    main,
    make_export_worker,
    submit,
)
from competition.ledgerpay.tests import test_modal_smoke, test_training_preflight
from competition.ledgerpay.training_preflight import REVISION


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
        for name in ("__init__.py", "run_smoke.py", "training_preflight.py"):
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

    def _worker(self, fail=False, oversized=False, probe_fail=False):
        plan, checkpoint = self.prepare(billing=True)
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
                    arguments, 0, stdout=json.dumps({"global_step": 20, "passed": True})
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
                else self.root
                if value == "/source"
                else Path(value),
            ),
            patch("competition.ledgerpay.modal_export.subprocess.run", side_effect=command),
        ):
            if fail or oversized or probe_fail:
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
