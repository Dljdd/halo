"""Offline checks for the Modal submission boundary and durable artifact inventory."""

import builtins
import io
import json
import os
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from competition.ledgerpay.modal_smoke import (
    RESOURCE_PARAMETERS,
    _make_worker,
    billing_evidence,
    main,
    modal_plan,
    submit,
)
from competition.ledgerpay.tests import test_run_smoke


class ModalSmokeTests(unittest.TestCase):
    setUp = test_run_smoke.SmokeRunnerTests.setUp

    def billing_file(self, **changes):
        now = datetime.now(UTC)
        record = {
            "schema": 1,
            "verification_method": "manual_modal_usage_and_billing",
            "workspace": "offline-workspace",
            "verified_at_utc": now.isoformat(),
            "token_workspace_verified": True,
            "compute_credit_active": True,
            "compute_credit_applicable": True,
            "applicable_compute_credit_remaining_usd": 230,
            "applicable_compute_credit_expires_at_utc": (now + timedelta(days=7)).isoformat(),
            "net_spend_limit_usd": 0,
            "net_spend_limit_explicitly_set": True,
            "usage_limit_usd": 200,
            "cycle_usage_usd": 0,
            "free_volume_storage_headroom_gib": 10,
            "storage_overage_usd": 0,
            "artifact_cleanup_planned_within_hours": 24,
        }
        record.update(changes)
        path = self.root / "offline-billing-fixture.json"
        path.write_text(json.dumps(record))
        return path

    def plan(self, billing=False):
        return modal_plan(
            self.bundle,
            "offline-modal",
            "ledgerpay-private",
            None,
            self.billing_file() if billing else None,
            "offline-workspace",
        )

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
        self.assertFalse(plan["credits_only_ready"])
        self.assertIsNone(plan["hf_secret"])
        self.assertEqual("/inputs:/workspace", plan["environment"]["PYTHONPATH"])
        self.assertEqual("H200", plan["resources"]["gpu"])
        self.assertEqual([131072, 131072], plan["resources"]["memory"])
        self.assertEqual(524288, plan["resources"]["ephemeral_disk"])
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
        plan = self.plan(billing=True)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "MODAL_TOKEN_ID"):
            submit(plan, plan["sha256"])
        with redirect_stderr(io.StringIO()), patch("competition.ledgerpay.modal_smoke.submit") as backend:
            self.assertEqual(
                1,
                main(["--bundle", str(self.bundle), "--run-name", "offline-modal", "--volume", "ledgerpay-private"]),
            )
        backend.assert_not_called()

    def test_missing_billing_record_refuses_even_with_tokens(self):
        plan = self.plan()
        with (
            patch.dict(os.environ, {"MODAL_TOKEN_ID": "offline", "MODAL_TOKEN_SECRET": "offline"}),
            self.assertRaisesRegex(ValueError, "billing evidence"),
        ):
            submit(plan, plan["sha256"])

    def test_stale_future_or_non_utc_verification_is_rejected(self):
        now = datetime.now(UTC)
        for instant in (now - timedelta(hours=2), now + timedelta(hours=1), now.replace(tzinfo=None)):
            with self.subTest(instant=instant), self.assertRaises(ValueError):
                billing_evidence(self.billing_file(verified_at_utc=instant.isoformat()), "offline-workspace", now)

    def test_credits_spend_limits_and_storage_fail_closed(self):
        invalid = (
            {"applicable_compute_credit_remaining_usd": 0},
            {"applicable_compute_credit_remaining_usd": 9},
            {"applicable_compute_credit_expires_at_utc": datetime.now(UTC).isoformat()},
            {"net_spend_limit_usd": 1},
            {"net_spend_limit_usd": None},
            {"net_spend_limit_explicitly_set": False},
            {"usage_limit_usd": 231},
            {"cycle_usage_usd": 195},
            {"compute_credit_active": False},
            {"compute_credit_applicable": False},
            {"token_workspace_verified": False},
            {"free_volume_storage_headroom_gib": 1},
            {"storage_overage_usd": 0.01},
            {"artifact_cleanup_planned_within_hours": 25},
            {"applicable_compute_credit_remaining_usd": float("nan")},
        )
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValueError):
                billing_evidence(self.billing_file(**change), "offline-workspace")

    def test_billing_record_workspace_and_bytes_are_reviewed(self):
        path = self.billing_file()
        with self.assertRaises(ValueError):
            billing_evidence(path, "different-workspace")
        plan = self.plan(billing=True)
        self.billing_file(usage_limit_usd=190)
        with self.assertRaisesRegex(ValueError, "reviewed"):
            submit(plan, plan["sha256"])

    def test_unknown_expiry_is_explicit_and_keeps_other_execution_guards(self):
        path = self.billing_file(applicable_compute_credit_expires_at_utc=None)
        plan = modal_plan(self.bundle, "offline-modal", "ledgerpay-private", None, path, "offline-workspace")
        self.assertTrue(plan["credits_only_ready"])
        self.assertEqual("unknown", plan["credit_expiry_status"])
        self.assertIsNone(plan["billing_evidence"]["applicable_compute_credit_expires_at_utc"])
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "MODAL_TOKEN_ID"):
            submit(plan, plan["sha256"])

    def test_mutable_plan_cannot_change_module_resources_or_dispatch(self):
        plan = self.plan(billing=True)
        expected_command = list(plan["command"])
        app, function = MagicMock(), Mock()
        app.function.return_value = lambda worker: function
        sdk = MagicMock()

        def new_app(name):
            plan["resources"]["gpu"] = "B200"
            plan["command"].append("unreviewed-argument")
            return app

        sdk.App.side_effect = new_app
        with (
            patch.dict("sys.modules", {"modal": sdk}),
            patch.dict(os.environ, {"MODAL_TOKEN_ID": "offline", "MODAL_TOKEN_SECRET": "offline"}),
        ):
            submit(plan, plan["sha256"])
        self.assertEqual("H200", app.function.call_args.kwargs["gpu"])
        self.assertEqual(expected_command, function.remote.call_args.args[0]["command"])
        self.assertEqual("H200", dict(RESOURCE_PARAMETERS)["gpu"])
        self.assertEqual("H200", self.plan()["resources"]["gpu"])

    def test_secret_files_and_resource_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            modal_plan(self.bundle, "offline-modal", "../public")
        (self.bundle / ".env").write_text("offline fixture")
        with self.assertRaises(ValueError):
            self.plan()

    def _worker_run(self, failure=False, extra=False, oversized=False, unknown_expiry=False):
        plan = self.plan(billing=True)
        if unknown_expiry:
            plan["billing_evidence"]["applicable_compute_credit_expires_at_utc"] = None
            plan["credit_expiry_status"] = "unknown"
        if oversized:
            plan["max_durable_artifact_bytes"] = 1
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
            if failure or extra or oversized:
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

    def test_worker_accepts_explicitly_unknown_credit_expiry(self):
        self._worker_run(unknown_expiry=True)

    def test_failed_training_never_commits_artifacts(self):
        self._worker_run(failure=True)

    def test_unexpected_completed_inventory_never_commits_artifacts(self):
        self._worker_run(extra=True)

    def test_oversized_artifacts_are_not_copied_or_committed(self):
        self._worker_run(oversized=True)

    def test_worker_rechecks_billing_freshness_before_training(self):
        plan = self.plan(billing=True)
        plan["billing_evidence"]["verified_at_utc"] = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
        volume = Mock()
        with (
            patch("competition.ledgerpay.modal_smoke.subprocess.run") as child,
            self.assertRaisesRegex(ValueError, "stale"),
        ):
            _make_worker(volume)(plan)
        child.assert_not_called()
        volume.commit.assert_not_called()

    def test_resources_have_no_endpoint_or_schedule(self):
        resources = dict(RESOURCE_PARAMETERS)
        self.assertEqual((8.0, 8.0), resources["cpu"])
        self.assertNotIn("schedule", resources)
        self.assertNotIn("region", resources)


if __name__ == "__main__":
    unittest.main()
