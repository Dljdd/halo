"""Offline verified-checkpoint preservation after a failed aligned resume."""

import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import unittest
from contextlib import redirect_stderr
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpay.modal_smoke import _make_worker, build_recovery_writer, modal_plan
from competition.ledgerpay.run_smoke import build_plan, run_smoke
from competition.ledgerpay.tests import test_run_smoke, test_training_preflight
from competition.ledgerpay.training_preflight import check_checkpoint, check_dataset


@unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires pinned datasets SDK for genuine Arrow inputs")
class ResumeRecoveryTests(unittest.TestCase):
    setUp = test_run_smoke.SmokeRunnerTests.setUp

    def _failed_run(self, failure="resume", steps=100):
        bundle = test_training_preflight._aligned_bundle(self.root / "aligned-inputs")
        plan = build_plan(bundle, self.root, "aligned-recovery", self.halo, steps=steps, method="sft-aligned")
        output = Path(plan["output"])
        dataset = check_dataset(bundle / "aligned-dataset", "sft-aligned")
        proof = {
            "passed": True,
            "decision_rows": dataset["row_count"],
            "split_row_counts": dataset["split_row_counts"],
            "supervision_contract": "native_final_assistant_marker_json_terminator",
        }
        initial_bytes = {}
        calls = []

        def phase(command, root, environment, log, remaining):
            calls.append(command)
            log.write_text("Synthetic offline controller fixture; no model execution\n")
            if len(calls) == 2:
                if failure in ("mutated100", "mutated99"):
                    target = output / (
                        f"initial-checkpoint-{steps}"
                        if failure == "mutated100"
                        else f"checkpoints/checkpoint-{steps - 1}"
                    )
                    with (target / "adapter_model.safetensors").open("ab") as stream:
                        stream.write(b"changed after verification")
                raise TimeoutError("Synthetic failed resume")
            if failure == "initial":
                raise RuntimeError("Synthetic failed initial phase")
            (output / "checkpoints").mkdir()
            for step in (steps - 1, steps):
                if failure == "missing100" and step == steps:
                    continue
                checkpoint = output / f"checkpoints/checkpoint-{step}"
                test_training_preflight._checkpoint(checkpoint)
                (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                    (checkpoint / name).write_bytes(b"offline checkpoint fixture")
                if failure == "incomplete100" and step == steps:
                    (checkpoint / "optimizer.pt").unlink()
                if failure == "unknown100" and step == steps:
                    (checkpoint / "unexpected.env").write_text("unapproved file")
                if failure == "incomplete99" and step == steps - 1:
                    (checkpoint / "optimizer.pt").unlink()
                initial_bytes[step] = {path.name: path.read_bytes() for path in checkpoint.iterdir()}

        with (
            patch("competition.ledgerpay.run_smoke.machine_report", return_value={"dataset": dataset}),
            patch("competition.ledgerpay.run_smoke.verify_aligned_runtime", return_value=proof),
            patch("competition.ledgerpay.run_smoke._run_phase", side_effect=phase),
            self.assertRaises((RuntimeError, ValueError, OSError)),
        ):
            run_smoke(plan)
        self.assertFalse((output / "complete-artifacts").exists())
        writer_plan = {
            "bundle_inventory": plan["inventory"],
            "max_durable_artifact_bytes": 2 * 1024**3,
            "steps": steps,
            "method": "sft-aligned",
            "resources": {"timeout": 5400 if steps == 500 else 1800},
            "subprocess_timeout_seconds": 5100 if steps == 500 else 1500,
        }
        return output, writer_plan, initial_bytes, calls

    def _persist(self, output, plan, volume=None):
        volume = Mock() if volume is None else volume
        destination = self.root / "private-volume/run"
        build_recovery_writer()(output, destination, volume, plan)
        return destination.with_name(destination.name + "-recovery-artifacts"), volume

    def _rehash(self, release, name):
        path = release / name
        inventory_path = release / "recovery-inventory.json"
        inventory = json.loads(inventory_path.read_text())
        inventory["files"][name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        inventory_path.write_text(json.dumps(inventory))

    def test_verified_initial100_and99_survive_resume_failure_with_incomplete_provenance(self):
        output, plan, original, calls = self._failed_run()
        release = output / "recovery-artifacts"
        self.assertEqual(2, len(calls))
        self.assertTrue(calls[1][-1].endswith("checkpoint-99"))
        metadata = json.loads((release / "metadata.json").read_text())
        self.assertEqual("resume_failed", metadata["status"])
        self.assertTrue(metadata["initial_training_verified"])
        self.assertFalse(metadata["training_verified"])
        self.assertFalse(metadata["resume_verified"])
        self.assertIsNot(metadata.get("export_ready"), True)
        self.assertEqual([99, 100], metadata["recovery_checkpoint_steps"])
        target, volume = self._persist(output, plan)
        volume.commit.assert_called_once_with()
        for step in (99, 100):
            checkpoint = target / f"checkpoint-{step}"
            self.assertEqual(original[step], {path.name: path.read_bytes() for path in checkpoint.iterdir()})
            self.assertEqual(step, check_checkpoint(checkpoint, resume=True)["global_step"])
        self.assertEqual(metadata, json.loads((target / "metadata.json").read_text()))
        self.assertFalse((self.root / "private-volume/run").exists())
        self.assertTrue((target / "modal-plan.json").is_file())

    def test_failed_500_resume_preserves_verified500_and499_only_for_matching_plan(self):
        output, plan, original, calls = self._failed_run(steps=500)
        self.assertTrue(calls[1][-1].endswith("checkpoint-499"))
        metadata = json.loads((output / "recovery-artifacts/metadata.json").read_text())
        self.assertEqual([499, 500], metadata["recovery_checkpoint_steps"])
        with self.assertRaises(ValueError):
            self._persist(output, {**plan, "steps": 100})
        target, volume = self._persist(output, plan)
        for step in (499, 500):
            self.assertEqual(
                original[step], {p.name: p.read_bytes() for p in (target / f"checkpoint-{step}").iterdir()}
            )
        self.assertFalse(metadata["training_verified"])
        self.assertFalse(metadata["resume_verified"])
        volume.commit.assert_called_once()

    def test_initial_failure_missing_or_incomplete100_never_create_recovery(self):
        for index, failure in enumerate(("initial", "missing100", "incomplete100", "unknown100")):
            with self.subTest(failure=failure):
                if index:
                    self.setUp()
                output, plan, _, _ = self._failed_run(failure)
                self.assertFalse((output / "recovery-artifacts").exists())
                volume = Mock()
                target, _ = self._persist(output, plan, volume)
                self.assertFalse(target.exists())
                volume.commit.assert_not_called()

    def test_modified_initial100_is_not_recovered_and_modified99_is_omitted(self):
        output, plan, _, _ = self._failed_run("mutated100")
        self.assertFalse((output / "recovery-artifacts").exists())
        self.assertEqual("ValueError", json.loads((output / "metadata.json").read_text())["recovery_error_type"])
        self.setUp()
        output, plan, original, _ = self._failed_run("mutated99")
        target, _ = self._persist(output, plan)
        self.assertFalse((target / "checkpoint-99").exists())
        self.assertEqual(original[100], {p.name: p.read_bytes() for p in (target / "checkpoint-100").iterdir()})

    def test_valid100_is_retained_alone_when99_is_incomplete_before_resume(self):
        output, plan, original, calls = self._failed_run("incomplete99")
        self.assertEqual(1, len(calls))
        target, _ = self._persist(output, plan)
        self.assertFalse((target / "checkpoint-99").exists())
        self.assertEqual(original[100], {p.name: p.read_bytes() for p in (target / "checkpoint-100").iterdir()})
        metadata = json.loads((target / "metadata.json").read_text())
        self.assertEqual("train", metadata["failed_phase"])
        self.assertFalse(metadata["resume_verified"])
        self.assertFalse(metadata["training_verified"])
        self.assertTrue(metadata["initial_training_verified"])

    def test_unapproved_files_symlinks_and_mutated_inventory_fail_before_copy(self):
        mutations = ("extra", "symlink", "checkpoint_symlink", "release_symlink", "bytes", "schema", "traversal")
        for index, mutation in enumerate(mutations):
            with self.subTest(mutation=mutation):
                if index:
                    self.setUp()
                output, plan, _, _ = self._failed_run()
                release = output / "recovery-artifacts"
                inventory_path = release / "recovery-inventory.json"
                if mutation == "extra":
                    (release / "unexpected.env").write_text("unapproved file")
                elif mutation == "symlink":
                    path = release / "smoke.yaml"
                    path.unlink()
                    path.symlink_to(output / "smoke.yaml")
                elif mutation == "checkpoint_symlink":
                    path = release / "checkpoint-100"
                    shutil.rmtree(path)
                    path.symlink_to(output / "initial-checkpoint-100", target_is_directory=True)
                elif mutation == "release_symlink":
                    moved = output / "moved-recovery-artifacts"
                    release.rename(moved)
                    release.symlink_to(moved, target_is_directory=True)
                else:
                    inventory = json.loads(inventory_path.read_text())
                    if mutation == "bytes":
                        inventory["files"]["metadata.json"]["bytes"] = True
                    elif mutation == "schema":
                        inventory["schema"] = True
                    else:
                        inventory["files"]["../outside"] = {"bytes": 1, "sha256": "0" * 64}
                    inventory_path.write_text(json.dumps(inventory))
                volume = Mock()
                with self.assertRaises(ValueError):
                    self._persist(output, plan, volume)
                self.assertFalse((self.root / "private-volume/run-recovery-artifacts").exists())
                volume.commit.assert_not_called()

    def test_changed_bytes_or_false_completion_claims_are_rejected_even_with_receipt_changes(self):
        for index, field in enumerate(("status", "training_verified", "resume_verified", "source")):
            with self.subTest(field=field):
                if index:
                    self.setUp()
                output, plan, _, _ = self._failed_run()
                release = output / "recovery-artifacts"
                path = release / "metadata.json"
                metadata = json.loads(path.read_text())
                metadata[field] = "complete" if field == "status" else {} if field == "source" else True
                path.write_text(json.dumps(metadata))
                self._rehash(release, "metadata.json")
                with self.assertRaisesRegex(ValueError, "incomplete resume"):
                    self._persist(output, plan)
        self.setUp()
        output, plan, _, _ = self._failed_run()
        (output / "recovery-artifacts/checkpoint-100/adapter_model.safetensors").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "artifact bytes"):
            self._persist(output, plan)

    def test_combined_cap_reserves_space_for_failure_diagnostics(self):
        output, plan, _, _ = self._failed_run()
        plan["max_durable_artifact_bytes"] = 1024**2
        volume = Mock()
        with self.assertRaisesRegex(ValueError, "plus diagnostics"):
            self._persist(output, plan, volume)
        volume.commit.assert_not_called()
        self.assertFalse((self.root / "private-volume/run-recovery-artifacts").exists())

    def test_existing_recovery_destination_is_never_overwritten_or_removed(self):
        output, plan, _, _ = self._failed_run()
        target = self.root / "private-volume/run-recovery-artifacts"
        target.mkdir(parents=True)
        (target / "unowned-sentinel").write_text("preserve existing artifacts")
        volume = Mock()
        with self.assertRaisesRegex(ValueError, "destination exists"):
            self._persist(output, plan, volume)
        self.assertEqual("preserve existing artifacts", (target / "unowned-sentinel").read_text())
        volume.commit.assert_not_called()

    def test_worker_preserves_recovery_even_when_failure_diagnostics_raise(self):
        output, plan, _, _ = self._failed_run()
        destination = self.root / "private-volume/run"
        plan.update(
            billing_evidence={
                "verified_at_utc": datetime.now(UTC).isoformat(),
                "applicable_compute_credit_expires_at_utc": None,
            },
            credits_only_ready=True,
            minimum_free_local_disk_gib=0,
            artifact_path=str(destination),
            run_name=output.name,
            command=["synthetic-offline-failure"],
            environment={},
            method="sft-aligned",
            resume_failure_recovery=True,
        )
        volume = Mock()
        diagnostic_writer = Mock(side_effect=OSError("Synthetic diagnostic storage failure"))
        with patch("competition.ledgerpay.modal_smoke.build_failure_writer", return_value=diagnostic_writer):
            worker = _make_worker(volume)
        with (
            patch(
                "competition.ledgerpay.modal_smoke.Path",
                side_effect=lambda value: output.parent if value == "/tmp/ledgerpay-smoke" else Path(value),
            ),
            patch(
                "competition.ledgerpay.modal_smoke.subprocess.run",
                side_effect=subprocess.CalledProcessError(1, plan["command"]),
            ),
            redirect_stderr(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "Smoke worker failed"),
        ):
            worker(plan)
        target = destination.with_name(destination.name + "-recovery-artifacts")
        self.assertTrue((target / "checkpoint-100/adapter_model.safetensors").is_file())
        self.assertFalse(json.loads((target / "metadata.json").read_text())["resume_verified"])
        diagnostic_writer.assert_called_once()
        volume.commit.assert_called_once_with()

    def test_mkdir_collision_does_not_clean_another_attempts_new_directory(self):
        output, plan, _, _ = self._failed_run()
        target = self.root / "private-volume/run-recovery-artifacts"
        original_mkdir = Path.mkdir

        def collision(path, *args, **kwargs):
            result = original_mkdir(path, *args, **kwargs)
            if path == target:
                (path / "unowned-sentinel").write_text("created by another attempt")
                raise FileExistsError("Synthetic concurrent destination creation")
            return result

        volume = Mock()
        with patch.object(Path, "mkdir", new=collision), self.assertRaises(FileExistsError):
            self._persist(output, plan, volume)
        self.assertEqual("created by another attempt", (target / "unowned-sentinel").read_text())
        volume.commit.assert_not_called()

    def test_postcopy_tampering_removes_only_partial_target_and_commit_error_retains_full_copy(self):
        output, plan, _, _ = self._failed_run()
        original_copy = shutil.copytree

        def changed_copy(source, target, *args, **kwargs):
            result = original_copy(source, target, *args, **kwargs)
            if Path(source) == output / "recovery-artifacts":
                (Path(target) / "checkpoint-100/adapter_model.safetensors").write_bytes(b"altered copy")
            return result

        volume = Mock()
        with (
            patch("competition.ledgerpay.modal_smoke.shutil.copytree", side_effect=changed_copy),
            self.assertRaisesRegex(ValueError, "Durable recovery copy"),
        ):
            self._persist(output, plan, volume)
        volume.commit.assert_called_once_with()
        self.assertFalse((self.root / "private-volume/run-recovery-artifacts").exists())
        self.assertTrue((output / "recovery-artifacts/checkpoint-100/adapter_model.safetensors").is_file())
        volume = Mock()
        volume.commit.side_effect = OSError("Synthetic provider commit failure")
        with self.assertRaises(OSError):
            self._persist(output, plan, volume)
        self.assertTrue(
            (self.root / "private-volume/run-recovery-artifacts/checkpoint-100/adapter_model.safetensors").is_file()
        )

    def test_only_aligned100_plan_enables_recovery_and_shorter_run_does_not_stage_it(self):
        bundle = test_training_preflight._aligned_bundle(self.root / "aligned-inputs")
        enabled = modal_plan(bundle, "planned-100", "private-recovery", steps=100, method="sft-aligned")
        disabled = modal_plan(bundle, "planned-20", "private-recovery", steps=20, method="sft-aligned")
        ordinary = modal_plan(self.bundle, "ordinary-20", "private-recovery", steps=20, method="sft")
        extended = modal_plan(bundle, "planned-500", "private-recovery", steps=500, method="sft-aligned")
        self.assertTrue(extended["resume_failure_recovery"])
        self.assertTrue(enabled["resume_failure_recovery"])
        self.assertFalse(disabled["resume_failure_recovery"])
        self.assertFalse(ordinary["resume_failure_recovery"])
        self.assertNotEqual(enabled["sha256"], disabled["sha256"])
        self.setUp()
        output, plan, _, _ = self._failed_run(steps=20)
        self.assertFalse((output / "recovery-artifacts").exists())
        _, volume = self._persist(output, plan)
        volume.commit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
