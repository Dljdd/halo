"""Offline review, credits, bundle privacy and bounded evaluation persistence."""

import builtins
import hashlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpay.modal_evaluate import (
    IMAGE,
    PACKAGE_FILES,
    RESOURCE_PARAMETERS,
    build_input_reader,
    build_provenance_verifier,
    evaluation_plan,
    main,
    make_evaluation_worker,
    submit,
)
from competition.ledgerpay.tests import test_modal_smoke
from competition.ledgerpay.training_preflight import MODEL, REVISION


class ModalEvaluationTests(unittest.TestCase):
    billing_file = test_modal_smoke.ModalSmokeTests.billing_file

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle = self.root / "bundle"
        source = Path(__file__).resolve().parents[1]
        for relative in PACKAGE_FILES:
            target = self.bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            original = source / target.name
            target.write_bytes(original.read_bytes() if original.exists() else b'"""Offline runtime fixture."""\n')
        files = {}
        for name in ("frozen_eval_cases.jsonl", "frozen_eval_fixtures.jsonl"):
            (self.bundle / name).write_text("{}\n")
            files[name] = hashlib.sha256((self.bundle / name).read_bytes()).hexdigest()
        (self.bundle / "frozen_eval_manifest.json").write_text(json.dumps({"files": files}))
        merged = {
            "structural_verified": True,
            "serving_verified": False,
            "files": {
                name: {"bytes": 2, "sha256": "a" * 64}
                for name in ("config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors")
            },
        }
        exported = {
            "model": MODEL,
            "revision": REVISION,
            "output_volume": "private-merged",
            "run_name": "export-20",
            "export_ready": True,
        }
        exported["sha256"] = hashlib.sha256(
            json.dumps(exported, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.review = self.root / "export-review.json"
        self.review.write_text(
            json.dumps(
                {
                    "status": "complete",
                    "plan": exported,
                    "source_checkpoint": {"global_step": 20, "passed": True},
                    "merged": merged,
                }
            )
        )

    def plan(self, billing=True):
        return evaluation_plan(
            self.bundle,
            "offline-evaluation",
            "private-merged",
            "export-20",
            "private-reports",
            self.billing_file(free_volume_storage_headroom_gib=100) if billing else None,
            "offline-workspace",
            self.review,
        )

    def test_dry_run_has_no_sdk_account_or_gpu_side_effects(self):
        stdout = io.StringIO()
        with (
            redirect_stdout(stdout),
            patch("builtins.__import__", wraps=builtins.__import__) as imports,
            patch("competition.ledgerpay.modal_evaluate.subprocess.run") as child,
        ):
            self.assertEqual(
                0,
                main(
                    [
                        "--bundle",
                        str(self.bundle),
                        "--run-name",
                        "offline-evaluation",
                        "--model-volume",
                        "private-merged",
                        "--model-run",
                        "export-20",
                        "--output-volume",
                        "private-reports",
                        "--dry-run",
                    ]
                ),
            )
        self.assertFalse(any(call.args[0] == "modal" for call in imports.call_args_list))
        child.assert_not_called()
        plan = json.loads(stdout.getvalue())["plan"]
        self.assertFalse(plan["evaluation_ready"])
        self.assertEqual(IMAGE, plan["image"])
        self.assertEqual("H200", plan["resources"]["gpu"])
        self.assertEqual(3600, plan["resources"]["timeout"])
        self.assertEqual(600, plan["resources"]["startup_timeout"])
        self.assertEqual(0, plan["resources"]["retries"])
        self.assertEqual("/opt/vllm_patches:/opt/nccl_compat:/inputs", plan["environment"]["PYTHONPATH"])
        self.assertNotIn("secrets", plan)

    def test_input_allowlist_rejects_secrets_core_overrides_and_third_party_imports(self):
        for relative in (".env", "model.safetensors", "competition/ledgerpay/secret.json", "halo/__init__.py"):
            with self.subTest(relative=relative):
                target = self.bundle / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("offline fixture")
                with self.assertRaises(ValueError):
                    build_input_reader()(self.bundle)
                target.unlink()
                if relative.startswith("halo/"):
                    target.parent.rmdir()
        runtime = self.bundle / "competition/ledgerpay/serve_evaluate.py"
        runtime.write_text("import torch\n")
        with self.assertRaisesRegex(ValueError, "stdlib"):
            build_input_reader()(self.bundle)
        runtime.unlink()
        runtime.symlink_to(self.review)
        with self.assertRaises(ValueError):
            build_input_reader()(self.bundle)

    def test_frozen_file_and_optional_canary_hashes_are_checked(self):
        (self.bundle / "frozen_eval_cases.jsonl").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen"):
            self.plan()
        self.setUp()
        regression = self.bundle / "regression"
        regression.mkdir()
        (regression / "questions.jsonl").write_text("{}\n")
        (regression / "manifest.json").write_text('{"questions_sha256":"wrong"}')
        with self.assertRaisesRegex(ValueError, "Regression"):
            self.plan()

    def test_missing_proofs_changed_plan_and_insufficient_reserve_block_submission(self):
        plan = self.plan(False)
        with self.assertRaisesRegex(ValueError, "reviewed"):
            submit(plan, plan["sha256"])
        for changes in ({"free_volume_storage_headroom_gib": 63}, {"usage_limit_usd": 15}, {"cycle_usage_usd": 185}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluation_plan(
                    self.bundle,
                    "offline-evaluation",
                    "private-merged",
                    "export-20",
                    "private-reports",
                    self.billing_file(**changes),
                    "offline-workspace",
                    self.review,
                )
        plan = self.plan()
        plan["resources"]["gpu"] = "B200"
        with self.assertRaisesRegex(ValueError, "reviewed"):
            submit(plan, plan["sha256"])

    def test_export_provenance_must_match_pinned_model_step_volume_and_hash(self):
        original = json.loads(self.review.read_text())
        for field, value in (("status", "failed"), ("source_checkpoint", {"global_step": 19, "passed": True})):
            with self.subTest(field=field):
                self.review.write_text(json.dumps({**original, field: value}))
                with self.assertRaises(ValueError):
                    self.plan()
        original["merged"]["files"]["../secret"] = {"bytes": 1, "sha256": "a" * 64}
        self.review.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            self.plan()

    def _worker(self, fail=False, oversized=False, filesystem=None):
        plan = self.plan()
        run = self.root / "scratch/offline-evaluation"
        destination = self.root / "durable/offline-evaluation"
        plan["artifact_path"] = str(destination)
        if oversized:
            plan["max_durable_artifact_bytes"] = 1
        volume = Mock()
        mountinfo = self.root / "mountinfo"
        if filesystem:
            mountinfo.write_text(f"1 0 0:1 / / rw - {filesystem} fixture rw\n")

        def path(value):
            if value == "/tmp/ledgerpay-evaluation":
                return self.root / "scratch"
            if value == "/inputs":
                return self.bundle
            if value == "/merged":
                return self.root / "merged"
            if value == "/proc/self/mountinfo" and filesystem:
                return mountinfo
            return Path(value)

        provenance = self.root / "merged/export-20/provenance.json"
        provenance.parent.mkdir(parents=True)
        shutil.copyfile(self.review, provenance)

        def command(*args, **kwargs):
            reports = run / "reports"
            reports.mkdir()
            (reports / "summary.json").write_text(json.dumps({"status": "complete", "comparison_complete": True}))
            (reports / "comparison.json").write_text("{}")
            if fail:
                (reports / "summary.json").write_text('{"status":"failed","comparison_complete":false}')
                for name in (
                    "server-base.log",
                    "server-trained.log",
                    "serving-identity-base.json",
                    "serving-identity-trained.json",
                ):
                    (reports / name).write_text(f"Failure diagnostic in {name}\n")
                raise subprocess.CalledProcessError(1, args[0])

        with (
            patch("competition.ledgerpay.modal_evaluate.Path", side_effect=path),
            patch("competition.ledgerpay.modal_evaluate.shutil.disk_usage", return_value=Mock(free=256 * 1024**3)),
            patch("competition.ledgerpay.modal_evaluate.subprocess.run", side_effect=command) as child,
            redirect_stderr(io.StringIO()),
        ):
            if fail or oversized or filesystem:
                with self.assertRaises(RuntimeError):
                    make_evaluation_worker(volume)(plan)
                self.assertFalse(destination.exists())
                self.assertTrue(Path(str(destination) + "-failure-artifacts/metadata.json").is_file())
                if fail:
                    failure = destination.with_name(destination.name + "-failure-artifacts")
                    self.assertEqual(
                        {
                            "metadata.json",
                            "train.log",
                            "server-base.log",
                            "server-trained.log",
                            "summary.json",
                            "serving-identity-base.json",
                            "serving-identity-trained.json",
                        },
                        {path.name for path in failure.iterdir()},
                    )
                    self.assertEqual("failed", json.loads((failure / "summary.json").read_text())["status"])
                    self.assertIn("Failure diagnostic in server-base.log", (failure / "server-base.log").read_text())
            else:
                result = make_evaluation_worker(volume)(plan)
                self.assertTrue(result["comparison_complete"])
                self.assertTrue((destination / "summary.json").is_file())
                self.assertEqual(3400, child.call_args.kwargs["timeout"])
                self.assertFalse((destination / "scratch").exists())
        volume.commit.assert_called_once_with()

    def test_worker_persists_only_complete_bounded_reports(self):
        self._worker()

    def test_failed_or_oversized_runs_persist_only_sanitized_failure_artifacts(self):
        self._worker(fail=True)
        self.setUp()
        self._worker(oversized=True)

    def test_worker_refuses_existing_destination(self):
        plan = self.plan()
        destination = self.root / "existing"
        destination.mkdir()
        plan["artifact_path"] = str(destination)
        with self.assertRaisesRegex(ValueError, "already exists"):
            make_evaluation_worker(Mock())(plan)

    def test_worker_rejects_network_and_memory_scratch_before_starting_runtime(self):
        for filesystem in ("fuse.modal", "nfs4", "tmpfs"):
            with self.subTest(filesystem=filesystem):
                self.setUp()
                self._worker(filesystem=filesystem)

    def test_only_explicit_sdk_mount_alias_is_accepted_for_provenance(self):
        target = self.root / "sdk-volume/export-20"
        target.mkdir(parents=True)
        shutil.copyfile(self.review, target / "provenance.json")
        mount = self.root / "merged"
        mount.symlink_to(target.parent, target_is_directory=True)
        digest = hashlib.sha256(self.review.read_bytes()).hexdigest()
        verify = build_provenance_verifier()
        self.assertEqual(
            (target / "provenance.json").resolve(), verify(mount / "export-20/provenance.json", mount, digest)
        )
        child_alias = mount / "child-alias"
        child_alias.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "below the trusted mount"):
            verify(child_alias / "provenance.json", mount, digest)
        file_alias = target / "alias.json"
        file_alias.symlink_to(target / "provenance.json")
        with self.assertRaisesRegex(ValueError, "below the trusted mount"):
            verify(mount / "export-20/alias.json", mount, digest)
        with self.assertRaises(ValueError):
            verify(mount / "../sdk-volume/export-20/provenance.json", mount, digest)
        with self.assertRaises(ValueError):
            verify(self.review, mount, digest)
        with self.assertRaisesRegex(ValueError, "differs"):
            verify(mount / "export-20/provenance.json", mount, "0" * 64)


@unittest.skipUnless(importlib.util.find_spec("modal"), "Modal SDK is tested with the isolated /sdk mount")
class ModalSdkContractTests(unittest.TestCase):
    def test_actual_sdk_resources_readonly_mount_and_isolated_worker_serialization(self):
        import modal  # noqa: PLC0415 — optional SDK dependency for this contract test.
        from modal._resources import convert_fn_config_to_resources_config  # noqa: PLC0415
        from modal._serialization import serialize  # noqa: PLC0415
        from modal_proto import api_pb2  # noqa: PLC0415

        self.assertEqual("1.7.0", modal.__version__)
        parameters = dict(RESOURCE_PARAMETERS)
        self.assertTrue(set(parameters) <= inspect.signature(modal.App.function).parameters.keys())
        resources = convert_fn_config_to_resources_config(
            **{name: parameters[name] for name in ("cpu", "memory", "gpu", "ephemeral_disk")}
        )
        self.assertEqual(8000, resources.milli_cpu)
        self.assertEqual(131072, resources.memory_mb)
        self.assertEqual(524288, resources.ephemeral_disk_mb)
        source = modal.Volume.from_name("offline-merged", create_if_missing=False, version=2).with_mount_options(
            read_only=True
        )
        output = modal.Volume.from_name("offline-reports", create_if_missing=True, version=2)
        app = modal.App("offline-evaluation")
        image = modal.Image.from_registry(IMAGE, platform="linux/amd64").entrypoint([])
        self.assertIsNotNone(
            app.function(image=image, volumes={"/merged": source, "/reports": output}, **parameters)(
                make_evaluation_worker(output)
            )
        )
        output._hydrate("vo-offlineeval", None, api_pb2.VolumeMetadata(name="offline-reports"))
        with tempfile.TemporaryDirectory() as directory:
            payload = Path(directory) / "worker.pickle"
            payload.write_bytes(serialize(make_evaluation_worker(output)))
            probe = "import sys; from pathlib import Path; from modal._serialization import deserialize; worker=deserialize(Path(sys.argv[1]).read_bytes(),None); assert worker.__name__=='worker'; assert not any(name.startswith('competition') for name in sys.modules)"
            subprocess.run(
                [sys.executable, "-c", probe, str(payload)],
                cwd=directory,
                env={**os.environ, "PYTHONPATH": "/sdk"},
                check=True,
            )


if __name__ == "__main__":
    unittest.main()
