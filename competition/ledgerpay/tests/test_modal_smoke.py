"""Offline checks for the Modal submission boundary and durable artifact inventory."""

import builtins
import importlib.util
import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from competition.ledgerpay.modal_smoke import (
    RESOURCE_PARAMETERS,
    _make_worker,
    billing_evidence,
    build_failure_writer,
    main,
    modal_plan,
    submit,
)
from competition.ledgerpay.tests import test_run_smoke
from competition.ledgerpay.tests.test_training_preflight import _aligned_bundle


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

    def plan(self, billing=False, steps=2, method="sft"):
        return modal_plan(
            self.bundle,
            "offline-modal",
            "ledgerpay-private",
            None,
            self.billing_file() if billing else None,
            "offline-workspace",
            steps=steps,
            method=method,
        )

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_aligned_100_budget_and_binary_inputs_are_explicitly_reviewed(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        plan = modal_plan(bundle, "aligned-100", "ledgerpay-private", steps=100, method="sft-aligned")
        self.assertEqual(["--steps", "100", "--method", "sft-aligned"], plan["command"][-4:])
        self.assertIn("aligned-dataset/test/data-00000-of-00001.arrow", plan["bundle_inventory"]["files"])
        self.assertEqual(1200, plan["training_timeout_seconds"])
        self.assertEqual(1800, plan["resources"]["timeout"])
        self.assertEqual(0, plan["resources"]["retries"])
        self.assertEqual(1, plan["resources"]["max_containers"])
        changed = {**plan, "steps": 20}
        with self.assertRaises(ValueError):
            submit(changed, plan["sha256"])
        with self.assertRaises(ValueError):
            modal_plan(bundle, "bad-default", "ledgerpay-private", steps=100)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_aligned500_plan_binds_extended_nested_budgets_and_credit_window(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        plan = modal_plan(bundle, "aligned-500", "ledgerpay-private", steps=500, method="sft-aligned")
        self.assertEqual(["--steps", "500", "--method", "sft-aligned"], plan["command"][-4:])
        self.assertEqual(4800, plan["training_timeout_seconds"])
        self.assertEqual(5100, plan["subprocess_timeout_seconds"])
        self.assertEqual(5400, plan["resources"]["timeout"])
        self.assertEqual(600, plan["resources"]["startup_timeout"])
        self.assertEqual(20, plan["smoke_credit_reserve_usd"])
        self.assertTrue(plan["resume_failure_recovery"])
        with self.assertRaises(ValueError):
            submit({**plan, "resources": {**plan["resources"], "timeout": 1800}}, plan["sha256"])
        for changes in (
            {"applicable_compute_credit_remaining_usd": 19, "usage_limit_usd": 19},
            {"applicable_compute_credit_expires_at_utc": (datetime.now(UTC) + timedelta(seconds=3000)).isoformat()},
        ):
            billing = self.billing_file(**changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                modal_plan(
                    bundle,
                    "credit-check",
                    "ledgerpay-private",
                    billing_file=billing,
                    workspace="offline-workspace",
                    steps=500,
                    method="sft-aligned",
                )

    @unittest.skipUnless(importlib.util.find_spec("modal"), "Requires optional actual Modal SDK")
    def test_actual_sdk_worker_stays_under60kib_and_unpickles_without_source_package(self):
        import modal  # noqa: PLC0415 -- optional actual deployment SDK.
        from modal._serialization import serialize  # noqa: PLC0415 -- optional actual deployment SDK.
        from modal_proto import api_pb2  # noqa: PLC0415 -- optional actual deployment SDK.

        self.assertEqual("1.7.0", modal.__version__)
        volume = modal.Volume.from_name("offline-training-payload", create_if_missing=False, version=2)
        volume._hydrate("vo-offlinetrainingpayload", None, api_pb2.VolumeMetadata(name="offline-training-payload"))
        payload = serialize(_make_worker(volume))
        self.assertLessEqual(len(payload), 60 * 1024)
        path = self.root / "worker.pickle"
        path.write_bytes(payload)
        script = """
import sys
from datetime import UTC,datetime,timedelta
from pathlib import Path
from modal._serialization import deserialize
assert not any(name.startswith('competition') for name in sys.modules)
worker=deserialize(Path(sys.argv[1]).read_bytes(),None)
try:
    worker({'billing_evidence':{'verified_at_utc':(datetime.now(UTC)-timedelta(hours=2)).isoformat(),
           'applicable_compute_credit_expires_at_utc':None},'credits_only_ready':True,'resources':{'timeout':5400}})
except ValueError as error:
    assert 'stale' in str(error)
else:
    raise AssertionError('Actual restored worker failed its no-side-effect stale-billing rejection')
assert not any(name.startswith('competition') for name in sys.modules)
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(path)],
            cwd=self.root,
            env={
                "PATH": os.environ.get("PATH", ""),
                "PYTHONPATH": str(Path(modal.__file__).resolve().parent.parent),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stderr)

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

    def test_step_budget_changes_hash_command_and_requires_fresh_review(self):
        short, longer = self.plan(), self.plan(steps=20)
        self.assertEqual(2, short["steps"])
        self.assertNotIn("--steps", short["command"])
        self.assertEqual(20, longer["steps"])
        self.assertEqual(["--steps", "20"], longer["command"][-2:])
        self.assertNotEqual(short["sha256"], longer["sha256"])
        reviewed = self.plan(billing=True, steps=20)
        reviewed["steps"] = 2
        with self.assertRaisesRegex(ValueError, "reviewed"):
            submit(reviewed, reviewed["sha256"])

    def test_offline_method_is_hashed_forwarded_and_cannot_be_changed_after_review(self):
        sft = self.plan()
        test_run_smoke.SmokeRunnerTests.offline_bundle(self)
        offline = self.plan(method="offline-grpo")
        self.assertEqual("offline-grpo", offline["method"])
        self.assertEqual(["--method", "offline-grpo"], offline["command"][-2:])
        self.assertNotEqual(sft["sha256"], offline["sha256"])
        reviewed = self.plan(billing=True, method="offline-grpo")
        reviewed["method"] = "sft"
        with self.assertRaises(ValueError):
            submit(reviewed, reviewed["sha256"])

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

    def _worker_run(self, failure=False, extra=False, oversized=False, unknown_expiry=False, steps=2, method="sft"):
        plan = self.plan(billing=True, steps=steps, method=method)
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
            (release / f"checkpoint-{steps}").mkdir(parents=True)
            (release / f"checkpoint-{steps}/adapter_model.safetensors").write_bytes(b"offline fixture")
            for name in ("smoke.yaml", "train.log", "resume.log"):
                (release / name).write_text("offline fixture")
            if method == "sft-aligned":
                for name in ("alignment-proof.json", "alignment-manifest.json"):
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
                with self.assertRaises(RuntimeError):
                    _make_worker(volume)(plan)
                volume.commit.assert_called_once_with()
                self.assertFalse(destination.exists())
                diagnostics = destination.with_name(destination.name + "-failure-artifacts")
                self.assertEqual({"metadata.json"}, {path.name for path in diagnostics.iterdir()})
                self.assertEqual("failed", json.loads((diagnostics / "metadata.json").read_text())["status"])
                return
            result = _make_worker(volume)(plan)
        volume.commit.assert_called_once_with()
        self.assertTrue(result["training_verified"])
        self.assertTrue((destination / f"checkpoint-{steps}/adapter_model.safetensors").is_file())
        self.assertFalse((destination / "cache").exists())
        self.assertEqual(plan["subprocess_timeout_seconds"], child.call_args.kwargs["timeout"])
        self.assertEqual(plan["command"], child.call_args.args[0])
        self.assertEqual("/inputs:/workspace", child.call_args.kwargs["env"]["PYTHONPATH"])

    def test_worker_persists_only_completed_artifacts_then_commits(self):
        self._worker_run()

    def test_twenty_step_worker_persists_checkpoint_twenty(self):
        self._worker_run(steps=20)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_aligned500_worker_uses5100_child_budget_and_persists_only_final500(self):
        self.bundle = _aligned_bundle(self.root / "aligned-inputs")
        self._worker_run(steps=500, method="sft-aligned")

    def test_offline_worker_persists_only_the_selected_final_checkpoint(self):
        test_run_smoke.SmokeRunnerTests.offline_bundle(self)
        self._worker_run(steps=20, method="offline-grpo")

    def test_worker_accepts_explicitly_unknown_credit_expiry(self):
        self._worker_run(unknown_expiry=True)

    def test_failed_training_commits_only_failure_diagnostics(self):
        self._worker_run(failure=True)

    def test_unexpected_completed_inventory_commits_only_failure_diagnostics(self):
        self._worker_run(extra=True)

    def test_oversized_artifacts_are_not_copied_but_diagnostics_commit(self):
        self._worker_run(oversized=True)

    def test_failure_diagnostics_redact_secrets_and_discard_unapproved_metadata(self):
        run = self.root / "failed"
        run.mkdir()
        destination = self.root / "durable/run"
        secrets = {
            name: f"private-{name.lower()}-sentinel"
            for name in (
                "HF_TOKEN",
                "MODAL_TOKEN_ID",
                "MODAL_TOKEN_SECRET",
                "OPENROUTER_API_KEY",
                "WHITECIRCLE_API_KEY",
            )
        }
        raw = {
            "status": "failed",
            "error_type": "CalledProcessError",
            "started_at": "2026-12-06T00:00:00+00:00",
            "environment": secrets,
            "dataset": "forbidden-dataset-body",
            "command": [secrets["HF_TOKEN"]],
            "preflight": {"cuda": {"passed": False, "observed": secrets}},
        }
        (run / "metadata.json").write_text(json.dumps(raw))
        text = "Traceback\nValueError: Unknown CLI override max_steps_bad\n" + "\n".join(secrets.values())
        text += "\nAuthorization: Bearer unknown-header-value\nhttps://example.com/config?token=unknown-query-value\n"
        text += "https://user:unknown-password@example.com/path\n"
        colored = secrets["HF_TOKEN"][:8] + "\x1b[31m" + secrets["HF_TOKEN"][8:] + "\x1b[0m\n"
        (run / "train.log").write_text(text + colored)
        (run / "cache").mkdir()
        (run / "cache/weights").write_text("forbidden-cache-body")
        (run / "checkpoint-1").mkdir()
        err = io.StringIO()
        volume = Mock()
        with patch.dict(os.environ, secrets), redirect_stderr(err):
            build_failure_writer()(run, destination, volume, subprocess.CalledProcessError(1, ["python"]))
        failure = destination.with_name("run-failure-artifacts")
        self.assertEqual({"metadata.json", "train.log"}, {path.name for path in failure.iterdir()})
        persisted = "".join(path.read_text() for path in failure.iterdir())
        for value in [
            *secrets.values(),
            "unknown-header-value",
            "unknown-query-value",
            "unknown-password",
            "forbidden-dataset-body",
            "forbidden-cache-body",
        ]:
            with self.subTest(value=value):
                self.assertNotIn(value, persisted + err.getvalue())
        self.assertIn("Unknown CLI override max_steps_bad", persisted)
        self.assertNotIn("environment", persisted)
        self.assertNotIn("command", persisted)
        volume.commit.assert_called_once_with()

    def test_failure_tails_are_bounded_skip_symlinks_and_handle_bad_metadata(self):
        run = self.root / "failed"
        run.mkdir()
        (run / "metadata.json").write_text("not JSON")
        (run / "train.log").write_text("earlier line\n" * 100000 + "RuntimeError: CUDA out of memory\n")
        (run / "resume.log").write_bytes(b"line\n" * 100000)
        destination = self.root / "durable/run"
        with redirect_stderr(io.StringIO()):
            build_failure_writer()(run, destination, Mock(), TimeoutError())
        failure = destination.with_name("run-failure-artifacts")
        self.assertLessEqual(sum(path.stat().st_size for path in failure.iterdir()), 1024**2)
        for name in ("train.log", "resume.log"):
            self.assertLessEqual((failure / name).stat().st_size, 384 * 1024)
        self.assertIn("CUDA out of memory", (failure / "train.log").read_text())
        self.assertTrue(json.loads((failure / "metadata.json").read_text())["runner_metadata_unreadable"])
        (run / "resume.log").unlink()
        (run / "resume.log").symlink_to(run / "train.log")
        with redirect_stderr(io.StringIO()):
            build_failure_writer()(run, self.root / "durable/other", Mock(), ValueError())
        self.assertFalse((self.root / "durable/other-failure-artifacts/resume.log").exists())

    def test_selected_nested_diagnostics_share_a_bounded_redacted_tail_pool(self):
        run = self.root / "failed"
        run.mkdir()
        selected = (
            "train.log",
            "reports/server-base.log",
            "reports/server-trained.log",
            "reports/summary.json",
            "reports/serving-identity-base.json",
            "reports/serving-identity-trained.json",
        )
        secret = "private-diagnostic-credential-sentinel"
        for relative in selected:
            path = run / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text(
                "padding line with Unicode \u20ac\n" * 30000
                + f"\nDiagnostic failure in {path.name}: {secret}\n"
                + "Authorization: Bearer unlisted-token\nhttps://example.com/trace?key=unlisted-query\n"
            )
        (run / "reports/unchecked.log").write_text("must-not-be-copied")
        (run / "metadata.json").write_text(json.dumps({"status": "failed", "environment": secret}))
        destination = self.root / "durable/run"
        volume, stderr = Mock(), io.StringIO()
        with patch.dict(os.environ, {"HF_TOKEN": secret}), redirect_stderr(stderr):
            build_failure_writer(selected)(run, destination, volume, RuntimeError())
        failure = destination.with_name("run-failure-artifacts")
        self.assertEqual(
            {"metadata.json", *(Path(name).name for name in selected)}, {p.name for p in failure.iterdir()}
        )
        tails = [failure / Path(name).name for name in selected]
        self.assertLessEqual(sum(path.stat().st_size for path in tails), 768 * 1024)
        self.assertLess(sum(path.stat().st_size for path in failure.iterdir()), 1024**2)
        for path in tails:
            self.assertGreater(path.stat().st_size, 120 * 1024)
            self.assertLessEqual(path.stat().st_size, 128 * 1024)
            self.assertIn(f"Diagnostic failure in {path.name}", path.read_text())
        persisted = "".join(path.read_text() for path in failure.iterdir()) + stderr.getvalue()
        for value in (secret, "unlisted-token", "unlisted-query", "must-not-be-copied", "environment"):
            self.assertNotIn(value, persisted)
        volume.commit.assert_called_once_with()

    def test_diagnostic_selection_rejects_unsafe_paths_and_colliding_flat_names(self):
        for selected in (
            (),
            ("/tmp/secret",),
            ("../secret",),
            ("reports/../secret",),
            ("reports//server.log",),
            ("reports/.secret",),
            ("train.log", "reports/train.log"),
            ("reports/metadata.json",),
            tuple(f"log-{index}.log" for index in range(9)),
        ):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                build_failure_writer(selected)

    def test_selected_diagnostics_skip_file_and_parent_symlinks(self):
        run, outside = self.root / "failed", self.root / "outside"
        run.mkdir()
        outside.mkdir()
        (outside / "server.log").write_text("outside-secret")
        (run / "reports").symlink_to(outside, target_is_directory=True)
        (run / "alias.log").symlink_to(outside / "server.log")
        (run / "train.log").write_text("retained local failure\n")
        destination = self.root / "durable/run"
        with redirect_stderr(io.StringIO()):
            build_failure_writer(("train.log", "reports/server.log", "alias.log"))(
                run, destination, Mock(), RuntimeError()
            )
        failure = destination.with_name("run-failure-artifacts")
        self.assertEqual({"metadata.json", "train.log"}, {path.name for path in failure.iterdir()})
        self.assertIn("retained local failure", (failure / "train.log").read_text())
        with self.assertRaisesRegex(ValueError, "symlinked run"):
            build_failure_writer()(run / "reports", self.root / "durable/alias", Mock(), RuntimeError())

    def test_partial_success_copy_is_removed_before_committing_failure_diagnostics(self):
        def partial_copy(source, destination, **kwargs):
            (destination / "checkpoint-2").mkdir()
            (destination / "checkpoint-2/partial").write_text("must not persist")
            raise OSError("copy failed with private-provider-payload")

        with (
            patch("competition.ledgerpay.modal_smoke.shutil.copytree", side_effect=partial_copy),
            self.assertRaises(RuntimeError) as error,
        ):
            self._worker_run()
        self.assertFalse((self.root / "durable/offline-modal").exists())
        self.assertTrue((self.root / "durable/offline-modal-failure-artifacts/metadata.json").is_file())
        self.assertNotIn("private-provider-payload", str(error.exception))
        self.assertTrue(error.exception.__suppress_context__)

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
