"""Offline checks for the Modal submission boundary and durable artifact inventory."""

import builtins
import io
import json
import os
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpay.modal_smoke import RESOURCES, _make_worker, main, modal_plan, submit
from competition.ledgerpay.tests import test_run_smoke


class ModalSmokeTests(unittest.TestCase):
    setUp = test_run_smoke.SmokeRunnerTests.setUp

    def plan(self):
        return modal_plan(self.bundle, "offline-modal", "ledgerpay-private", None)

    def test_dry_run_never_imports_modal_or_starts_a_process(self):
        out = io.StringIO()
        with (
            redirect_stdout(out),
            patch("builtins.__import__", wraps=builtins.__import__) as imports,
            patch("competition.ledgerpay.modal_smoke.subprocess.run") as child,
        ):
            result = main(
                [
                    "--bundle",
                    str(self.bundle),
                    "--run-name",
                    "offline-modal",
                    "--volume",
                    "ledgerpay-private",
                    "--dry-run",
                ]
            )
        self.assertEqual(0, result)
        self.assertFalse(any(call.args[0] == "modal" for call in imports.call_args_list))
        child.assert_not_called()
        plan = json.loads(out.getvalue())["plan"]
        self.assertFalse(plan["training_verified"])
        self.assertIsNone(plan["hf_secret"])
        self.assertEqual("/inputs:/workspace", plan["environment"]["PYTHONPATH"])
        self.assertEqual("H200", plan["resources"]["gpu"])
        self.assertEqual([131072, 131072], plan["resources"]["memory"])
        self.assertEqual(262144, plan["resources"]["ephemeral_disk"])
        self.assertEqual(1800, plan["resources"]["timeout"])
        self.assertEqual(600, plan["resources"]["startup_timeout"])
        self.assertEqual(0, plan["resources"]["retries"])
        self.assertEqual(1, plan["resources"]["max_containers"])
        self.assertFalse(plan["resources"]["include_source"])

    def test_review_hash_covers_input_bytes_resource_names_and_backend(self):
        plan = self.plan()
        self.assertNotEqual(plan["sha256"], modal_plan(self.bundle, "other-run", "ledgerpay-private")["sha256"])
        self.assertNotEqual(plan["sha256"], modal_plan(self.bundle, "offline-modal", "other-volume")["sha256"])
        data = self.bundle / "train.jsonl"
        data.write_text(data.read_text().replace("case", "modified case"))
        with self.assertRaisesRegex(ValueError, "reviewed"):
            submit(plan, plan["sha256"])
        plan = self.plan()
        plan["backend_source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "reviewed"):
            submit(plan, plan["sha256"])

    def test_missing_auth_or_review_never_submits(self):
        plan = self.plan()
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "MODAL_TOKEN_ID"):
            submit(plan, plan["sha256"])
        with redirect_stderr(io.StringIO()), patch("competition.ledgerpay.modal_smoke.submit") as backend:
            self.assertEqual(
                1,
                main(["--bundle", str(self.bundle), "--run-name", "offline-modal", "--volume", "ledgerpay-private"]),
            )
        backend.assert_not_called()

    def test_secret_files_and_resource_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            modal_plan(self.bundle, "offline-modal", "../public")
        (self.bundle / ".env").write_text("offline fixture")
        with self.assertRaises(ValueError):
            self.plan()

    def _worker_run(self, failure=False, extra=False):
        plan = self.plan()
        scratch = self.root / "scratch"
        destination = self.root / "durable" / "offline-modal"
        plan["artifact_path"] = str(destination)
        volume = Mock()

        def run(*args, **kwargs):
            if failure:
                raise subprocess.CalledProcessError(1, args[0])
            release = scratch / plan["run_name"] / "complete-artifacts"
            (release / "checkpoint-2").mkdir(parents=True)
            (release / "checkpoint-2/adapter_model.safetensors").write_bytes(b"offline fixture")
            for name in ("smoke.yaml", "train.log", "resume.log"):
                (release / name).write_text("offline fixture")
            (release / "metadata.json").write_text(json.dumps({"status": "complete", "training_verified": True}))
            if extra:
                (release / "cache").mkdir()
            cache = scratch / plan["run_name"] / "cache"
            cache.mkdir()
            (cache / "base-weights").write_text("must remain ephemeral")

        with (
            patch(
                "competition.ledgerpay.modal_smoke.Path",
                side_effect=lambda value: scratch if value == "/tmp/ledgerpay-smoke" else Path(value),
            ),
            patch("competition.ledgerpay.modal_smoke.shutil.disk_usage", return_value=Mock(free=256 * 1024**3)),
            patch("competition.ledgerpay.modal_smoke.subprocess.run", side_effect=run) as child,
        ):
            if failure or extra:
                with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                    _make_worker(volume)(plan)
                volume.commit.assert_not_called()
                self.assertFalse(destination.exists())
                return
            result = _make_worker(volume)(plan)
        volume.commit.assert_called_once_with()
        self.assertTrue(result["training_verified"])
        self.assertTrue((destination / "checkpoint-2/adapter_model.safetensors").is_file())
        self.assertFalse((destination / "cache").exists())
        self.assertEqual(1500, child.call_args.kwargs["timeout"])
        self.assertEqual(plan["command"], child.call_args.args[0])
        self.assertEqual("/inputs:/workspace", child.call_args.kwargs["env"]["PYTHONPATH"])

    def test_worker_persists_only_completed_artifacts_then_commits(self):
        self._worker_run()

    def test_failed_training_never_commits_artifacts(self):
        self._worker_run(failure=True)

    def test_unexpected_completed_inventory_never_commits_artifacts(self):
        self._worker_run(extra=True)

    def test_resources_have_no_endpoint_or_schedule(self):
        self.assertEqual((8.0, 8.0), RESOURCES["cpu"])
        self.assertNotIn("schedule", RESOURCES)
        self.assertNotIn("region", RESOURCES)


if __name__ == "__main__":
    unittest.main()
