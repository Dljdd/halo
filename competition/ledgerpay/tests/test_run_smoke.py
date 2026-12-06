"""Offline smoke planning, local-storage guards and subprocess lifecycle checks."""

import importlib.util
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

from competition.ledgerpay.run_smoke import (
    CONFIG_KEYS,
    OFFLINE_CONFIG_KEYS,
    _run_phase,
    build_plan,
    bundle_inventory,
    main,
    run_smoke,
    sync_completed,
    verify_local_scratch,
)
from competition.ledgerpay.tests.test_training_preflight import _aligned_bundle, _checkpoint
from competition.ledgerpay.training_preflight import MODEL, REVISION, check_dataset


class SmokeRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "inputs"
        self.bundle.mkdir()
        config = {key: None for key in CONFIG_KEYS}
        config.update(
            model_name_or_path=MODEL,
            model_revision=REVISION,
            expert_parallel_size=1,
            use_peft=True,
            bf16=True,
            lora_r=16,
            attn_implementation="sdpa",
            packing=False,
            max_length=4096,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            assistant_message_template="<|turn>model\n",
            train_on_completions_only=True,
        )
        (self.bundle / "gemma-smoke.yaml").write_text(json.dumps(config))
        row = {"prompt": [{"role": "user", "content": "case"}, {"role": "assistant", "content": "action"}]}
        (self.bundle / "train.jsonl").write_text((json.dumps(row) + "\n") * 10)
        package = self.bundle / "competition/ledgerpay"
        package.mkdir(parents=True)
        for name in ("run_smoke.py", "training_preflight.py", "model_reference.py"):
            (package / name).write_text("# Offline bundle fixture")
        self.halo = self.root / "stock"
        (self.halo / "scripts/training").mkdir(parents=True)
        (self.halo / "scripts/training/sft.py").write_text("# Offline fixture, no trainer")

    def offline_bundle(self):
        path = self.bundle / "gemma-smoke.yaml"
        config = {key: value for key, value in json.loads(path.read_text()).items() if key in OFFLINE_CONFIG_KEYS}
        config.update(
            loss_type="dapo",
            advantage_method="quantile_norm",
            drop_degenerate_groups=True,
            initial_min_log_prob=-0.5,
            max_prompt_length=4096,
            max_completion_length=4096,
            use_chunked_grpo_logprobs=True,
            kl_beta=0.0,
            learning_rate=5e-6,
        )
        path.write_text(json.dumps(config))
        (self.bundle / "train.jsonl").unlink()
        row = {
            "prompt": [{"role": "user", "content": "visible history"}],
            "completions": [[{"role": "assistant", "content": "one"}], [{"role": "assistant", "content": "two"}]],
            "rewards": [1.0, 0.0],
        }
        (self.bundle / "offline-grpo.jsonl").write_text((json.dumps(row) + "\n") * 10)
        (self.halo / "scripts/training/grpo").mkdir()
        (self.halo / "scripts/training/grpo/offline.py").write_text("# Offline fixture, no trainer")

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_only_explicit_aligned_mode_allows_100_steps_and_null_split(self):
        with self.assertRaises(ValueError):
            build_plan(self.bundle, self.root, "ordinary-100", self.halo, steps=100)
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        plan = build_plan(bundle, self.root, "aligned-100", self.halo, steps=100, method="sft-aligned")
        self.assertEqual(100, plan["config"]["max_steps"])
        self.assertEqual(10, plan["config"]["eval_steps"])
        self.assertIsNone(plan["config"]["test_size"])
        self.assertTrue(plan["config"]["force_chat_template"])
        self.assertTrue(plan["config"]["train_on_last_assistant_only"])
        self.assertEqual(str(bundle / "gemma-aligned.jinja"), plan["config"]["chat_template"])
        self.assertTrue(plan["commands"][1][-1].endswith("checkpoint-99"))
        self.assertIn("aligned-dataset/train/data-00000-of-00001.arrow", plan["inventory"]["files"])
        with self.assertRaises(ValueError):
            bundle_inventory(bundle)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_aligned_config_and_input_receipts_cannot_weaken_the_loss_contract(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        path = bundle / "gemma-smoke.yaml"
        original = json.loads(path.read_text())
        for key, value in (
            ("test_size", 0.1),
            ("force_chat_template", False),
            ("train_on_last_assistant_only", False),
            ("assistant_message_template", "<|turn>model\n"),
        ):
            changed = {**original, key: value}
            path.write_text(json.dumps(changed))
            with self.subTest(key=key), self.assertRaises(ValueError):
                build_plan(bundle, self.root, "bad-aligned", self.halo, method="sft-aligned")
        path.write_text(json.dumps(original))
        (bundle / "alignment-proof.json").write_text('{"passed":true}')
        with self.assertRaises(ValueError):
            build_plan(bundle, self.root, "receipt", self.halo, method="sft-aligned")

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_aligned_100_step_resume_requires_fresh_checkpoint_100_and_actual_proof(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        plan = build_plan(bundle, self.root, "aligned-100", self.halo, steps=100, method="sft-aligned")
        output = Path(plan["output"])
        dataset = check_dataset(bundle / "aligned-dataset", "sft-aligned")
        proof = {
            "passed": True,
            "decision_rows": 8,
            "split_row_counts": {"train": 6, "test": 2},
            "supervision_contract": "native_final_assistant_marker_json_terminator",
        }
        calls = []

        def phase(command, root, environment, log, remaining):
            calls.append(command)
            log.write_text("Offline control-flow fixture; no Halo training or proof executed")
            (output / "checkpoints").mkdir(exist_ok=True)
            if len(calls) == 2:
                self.assertFalse((output / "checkpoints/checkpoint-100").exists())
                self.assertTrue((output / "initial-checkpoint-100").is_dir())
            for step in (99, 100):
                checkpoint = output / f"checkpoints/checkpoint-{step}"
                if not checkpoint.exists():
                    _checkpoint(checkpoint)
                    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                        (checkpoint / name).write_bytes(b"offline fixture")

        with (
            patch("competition.ledgerpay.run_smoke.machine_report", return_value={"dataset": dataset}),
            patch("competition.ledgerpay.run_smoke.verify_aligned_runtime", return_value=proof) as verifier,
            patch("competition.ledgerpay.run_smoke._run_phase", side_effect=phase),
        ):
            result = run_smoke(plan)
        self.assertTrue(result["training_verified"])
        self.assertEqual(2, len(calls))
        verifier.assert_called_once()
        release = output / "complete-artifacts"
        self.assertTrue((release / "checkpoint-100/trainer_state.json").is_file())
        self.assertTrue((release / "alignment-proof.json").is_file())
        self.assertTrue((release / "alignment-manifest.json").is_file())

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_aligned500_trains_then_replays499_within_one4800_second_budget(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        plan = build_plan(bundle, self.root, "aligned-500", self.halo, steps=500, method="sft-aligned")
        self.assertEqual(100, plan["config"]["eval_steps"])
        output = Path(plan["output"])
        dataset = check_dataset(bundle / "aligned-dataset", "sft-aligned")
        proof = {
            "passed": True,
            "decision_rows": dataset["row_count"],
            "split_row_counts": dataset["split_row_counts"],
            "supervision_contract": "native_final_assistant_marker_json_terminator",
        }
        calls = []

        def phase(command, root, environment, log, remaining):
            calls.append(command)
            self.assertGreater(remaining, 4700)
            self.assertLessEqual(remaining, 4800)
            log.write_text("Synthetic control-flow fixture; no model training")
            (output / "checkpoints").mkdir(exist_ok=True)
            if len(calls) == 2:
                self.assertTrue(command[-1].endswith("checkpoint-499"))
                self.assertFalse((output / "checkpoints/checkpoint-500").exists())
                self.assertTrue((output / "initial-checkpoint-500").is_dir())
            for step in (499, 500):
                checkpoint = output / f"checkpoints/checkpoint-{step}"
                if not checkpoint.exists():
                    _checkpoint(checkpoint)
                    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                        (checkpoint / name).write_bytes(b"offline fixture")

        with (
            patch("competition.ledgerpay.run_smoke.machine_report", return_value={"dataset": dataset}),
            patch("competition.ledgerpay.run_smoke.verify_aligned_runtime", return_value=proof) as verifier,
            patch("competition.ledgerpay.run_smoke._run_phase", side_effect=phase),
        ):
            result = run_smoke(plan)
        self.assertTrue(result["training_verified"])
        self.assertEqual(2, len(calls))
        verifier.assert_called_once()
        release = output / "complete-artifacts"
        self.assertEqual(500, json.loads((release / "checkpoint-500/trainer_state.json").read_text())["global_step"])
        for name in ("alignment-proof.json", "alignment-manifest.json"):
            self.assertTrue((release / name).is_file())
        with self.assertRaises(ValueError):
            run_smoke(plan, timeout_seconds=4801)
        with self.assertRaises(ValueError):
            run_smoke({**plan, "method": "sft"})

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_failed_or_incomplete_runtime_mask_proof_prevents_any_training(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        dataset = check_dataset(bundle / "aligned-dataset", "sft-aligned")
        for index, proof in enumerate(({"passed": False}, {"passed": True, "decision_rows": 1})):
            plan = build_plan(bundle, self.root, f"failed-proof-{index}", self.halo, method="sft-aligned")
            with (
                patch("competition.ledgerpay.run_smoke.machine_report", return_value={"dataset": dataset}),
                patch("competition.ledgerpay.run_smoke.verify_aligned_runtime", return_value=proof),
                patch("competition.ledgerpay.run_smoke._run_phase") as trainer,
                self.assertRaises(ValueError),
            ):
                run_smoke(plan)
            trainer.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned datasets SDK")
    def test_bounded_runtime_failure_frames_are_saved_without_exception_payload(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        dataset = check_dataset(bundle / "aligned-dataset", "sft-aligned")
        diagnostics = {
            "schema": 1,
            "passed": False,
            "error_type": "ValueError",
            "failure_frames": [{"filename": "training_alignment.py", "function": "verify", "line": 10}],
            "reason": "mask_mismatch",
        }
        for index, record in enumerate((diagnostics, {**diagnostics, "message": "unsafe backend text"})):
            error = ValueError("unsafe backend text")
            error.diagnostics = record
            plan = build_plan(bundle, self.root, f"failure-frames-{index}", self.halo, method="sft-aligned")
            with (
                patch("competition.ledgerpay.run_smoke.machine_report", return_value={"dataset": dataset}),
                patch("competition.ledgerpay.run_smoke.verify_aligned_runtime", side_effect=error),
                patch("competition.ledgerpay.run_smoke._run_phase") as trainer,
                self.assertRaises(ValueError),
            ):
                run_smoke(plan)
            trainer.assert_not_called()
            output = Path(plan["output"])
            metadata_text = (output / "metadata.json").read_text()
            self.assertNotIn("unsafe backend text", metadata_text)
            self.assertEqual(index == 0, (output / "alignment-proof.json").exists())
            if index == 0:
                self.assertEqual(diagnostics, json.loads((output / "alignment-proof.json").read_text()))
                self.assertEqual(diagnostics, json.loads(metadata_text)["alignment_runtime_proof"])

    def test_dry_run_is_read_only_and_starts_no_child_or_api(self):
        out = io.StringIO()
        with (
            redirect_stdout(out),
            patch("competition.ledgerpay.run_smoke.subprocess.Popen") as child,
            patch("competition.ledgerpay.run_smoke.HfApi") as api,
        ):
            result = main(["--bundle", str(self.bundle), "--scratch", str(self.root), "--dry-run"])
        self.assertEqual(0, result)
        child.assert_not_called()
        api.assert_not_called()
        plan = json.loads(out.getvalue())["plan"]
        self.assertFalse(Path(plan["output"]).exists())
        self.assertEqual(2, plan["config"]["max_steps"])
        self.assertFalse(plan["config"]["push_to_hub"])
        self.assertTrue(plan["commands"][1][-1].endswith("checkpoint-1"))
        self.assertNotIn("HF_TOKEN", plan["environment"])

    def test_documented_module_entrypoint_works_outside_the_bundle_directory(self):
        package = self.bundle / "competition/ledgerpay"
        source = Path(__file__).resolve().parents[1]
        for name in ("run_smoke.py", "training_preflight.py", "model_reference.py", "__init__.py"):
            shutil.copy2(source / name, package / name)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "competition.ledgerpay.run_smoke",
                "--bundle",
                str(self.bundle),
                "--scratch",
                str(self.root),
                "--dry-run",
            ],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(self.bundle)},
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        self.assertTrue(json.loads(result.stdout)["dry_run"])
        self.assertFalse((self.root / "ledgerpay-gemma-smoke").exists())

    def test_twenty_steps_preserve_geometry_and_require_step_nineteen_resume(self):
        short = build_plan(self.bundle, self.root, "short", self.halo)
        longer = build_plan(self.bundle, self.root, "longer", self.halo, steps=20)
        self.assertEqual(20, longer["config"]["max_steps"])
        self.assertEqual(10, longer["config"]["eval_steps"])
        self.assertEqual(1, longer["config"]["save_steps"])
        self.assertEqual(2, longer["config"]["save_total_limit"])
        self.assertTrue(longer["commands"][1][-1].endswith("checkpoint-19"))
        for key in CONFIG_KEYS - {"max_steps", "eval_steps", "output_dir"}:
            self.assertEqual(short["config"][key], longer["config"][key], key)
        for steps in (1, 3, 21, True, 2.0):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "2 or 20"):
                build_plan(self.bundle, self.root, "invalid", self.halo, steps=steps)

    def test_manifest_changes_and_unexpected_paths_fail(self):
        digest = bundle_inventory(self.bundle)["sha256"]
        (self.bundle / "train.jsonl").write_text((self.bundle / "train.jsonl").read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            build_plan(self.bundle, self.root, "run", self.halo, digest)
        (self.bundle / ".env").write_text("not a real credential")
        with self.assertRaisesRegex(ValueError, "hidden path"):
            bundle_inventory(self.bundle)

    def test_core_overrides_symlinks_and_missing_configs_fail(self):
        target = self.bundle / "halo"
        target.mkdir()
        with self.assertRaisesRegex(ValueError, "Halo override"):
            bundle_inventory(self.bundle)
        target.rmdir()
        target.symlink_to(self.halo, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            bundle_inventory(self.bundle)
        target.unlink()
        (self.bundle / "gemma-smoke.yaml").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            build_plan(self.bundle, self.root, "run", self.halo)

    def test_network_filesystem_is_rejected_before_gpu_preflight(self):
        mountinfo = self.root / "mountinfo"
        mountinfo.write_text(f"1 0 0:1 / / rw - overlay overlay rw\n2 1 0:2 / {self.root} rw - fuse.hf_bucket hf rw\n")
        with self.assertRaisesRegex(ValueError, "local disk"):
            verify_local_scratch(self.root, mountinfo)
        mountinfo.write_text("1 0 0:1 / / rw - ext4 /dev/sda rw\n")
        self.assertEqual("ext4", verify_local_scratch(self.root, mountinfo))

    def test_real_run_requires_reviewed_hash_and_existing_fresh_directory(self):
        with redirect_stderr(io.StringIO()), patch("competition.ledgerpay.run_smoke.run_smoke") as run:
            self.assertEqual(1, main(["--bundle", str(self.bundle)]))
        run.assert_not_called()
        (self.root / "run").mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            build_plan(self.bundle, self.root, "run", self.halo)

    def test_invalid_token_is_rejected_before_child_logs_can_expose_it(self):
        plan = build_plan(self.bundle, self.root, "run", self.halo)
        with (
            patch.dict("os.environ", {"HF_TOKEN": "private-sentinel\n"}),
            patch("competition.ledgerpay.run_smoke._run_phase") as phase,
            self.assertRaisesRegex(ValueError, "invalid header") as error,
        ):
            run_smoke(plan)
        phase.assert_not_called()
        self.assertNotIn("private-sentinel", str(error.exception))
        self.assertFalse(Path(plan["output"]).exists())

    def test_preflight_failure_writes_metadata_and_never_trains_or_uploads(self):
        plan = build_plan(self.bundle, self.root, "run", self.halo)
        with (
            patch("competition.ledgerpay.run_smoke.machine_report", return_value={"cuda": {"passed": False}}),
            patch("competition.ledgerpay.run_smoke._run_phase") as phase,
            patch("competition.ledgerpay.run_smoke.sync_completed") as sync,
            self.assertRaisesRegex(ValueError, "Runtime preflight"),
        ):
            run_smoke(plan, bucket="owner/bucket")
        phase.assert_not_called()
        sync.assert_not_called()
        metadata = json.loads((Path(plan["output"]) / "metadata.json").read_text())
        self.assertEqual("failed", metadata["status"])
        self.assertFalse(metadata["training_verified"])

    def test_timeout_terminates_entire_process_group_even_if_parent_exits(self):
        process = Mock(pid=123, returncode=0)
        process.wait.side_effect = [subprocess.TimeoutExpired(["halo"], 1), 0, 0]
        with (
            patch("competition.ledgerpay.run_smoke.subprocess.Popen", return_value=process),
            patch("competition.ledgerpay.run_smoke.os.killpg") as kill,
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            _run_phase(["halo"], self.halo, {}, self.root / "log", 1)
        self.assertEqual(2, kill.call_count)

    def test_success_needs_a_fresh_resumed_checkpoint_and_syncs_only_curated_artifacts(self):
        plan = build_plan(self.bundle, self.root, "run", self.halo)
        output = Path(plan["output"])

        def phase(command, root, environment, log, remaining):
            log.write_text("Offline subprocess fixture, not a training log")
            (output / "checkpoints").mkdir(exist_ok=True)
            for step in (1, 2):
                path = output / f"checkpoints/checkpoint-{step}"
                if not path.exists():
                    _checkpoint(path)
                    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                        (path / name).write_bytes(b"offline fixture")

        with (
            patch("competition.ledgerpay.run_smoke.machine_report", return_value={"cuda": {"passed": True}}),
            patch("competition.ledgerpay.run_smoke._run_phase", side_effect=phase),
            patch("competition.ledgerpay.run_smoke.sync_completed") as sync,
            patch("competition.ledgerpay.run_smoke._private_bucket_api"),
        ):
            result = run_smoke(plan, bucket="owner/bucket")
        self.assertEqual("complete", result["status"])
        release = sync.call_args.args[0]
        self.assertTrue((release / "checkpoint-2/trainer_state.json").is_file())
        self.assertFalse((release / "cache").exists())
        self.assertFalse((release / "checkpoint-1").exists())
        self.assertTrue((output / "initial-checkpoint-2").is_dir())

    def test_zero_exit_without_new_resumed_checkpoint_is_failure(self):
        plan = build_plan(self.bundle, self.root, "run", self.halo)
        output = Path(plan["output"])

        def phase(command, root, environment, log, remaining):
            log.write_text("Offline subprocess fixture")
            if "--resume_from_checkpoint=" in " ".join(command):
                return
            (output / "checkpoints").mkdir()
            for step in (1, 2):
                path = output / f"checkpoints/checkpoint-{step}"
                _checkpoint(path)
                (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                    (path / name).write_bytes(b"offline fixture")

        with (
            patch("competition.ledgerpay.run_smoke.machine_report", return_value={"cuda": {"passed": True}}),
            patch("competition.ledgerpay.run_smoke._run_phase", side_effect=phase),
            patch("competition.ledgerpay.run_smoke.sync_completed") as sync,
            patch("competition.ledgerpay.run_smoke._private_bucket_api"),
            self.assertRaises(FileNotFoundError),
        ):
            run_smoke(plan, bucket="owner/bucket")
        sync.assert_not_called()

    def test_twenty_step_lifecycle_curates_only_fresh_checkpoint_twenty(self):
        plan = build_plan(self.bundle, self.root, "twenty", self.halo, steps=20)
        output = Path(plan["output"])
        commands = []

        def phase(command, root, environment, log, remaining):
            commands.append(command)
            self.assertLessEqual(remaining, 1200)
            log.write_text("Offline fixture; no GPU training")
            (output / "checkpoints").mkdir(exist_ok=True)
            if len(commands) == 2:
                self.assertTrue((output / "initial-checkpoint-20").exists())
                self.assertFalse((output / "checkpoints/checkpoint-20").exists())
            for step in (19, 20):
                path = output / f"checkpoints/checkpoint-{step}"
                if not path.exists():
                    _checkpoint(path)
                    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                        (path / name).write_bytes(b"offline fixture")

        with (
            patch("competition.ledgerpay.run_smoke.machine_report", return_value={"cuda": {"passed": True}}),
            patch("competition.ledgerpay.run_smoke._run_phase", side_effect=phase),
        ):
            result = run_smoke(plan)
        self.assertEqual(20, result["steps"])
        self.assertEqual(2, len(commands))
        self.assertTrue(commands[1][-1].endswith("checkpoint-19"))
        release = output / "complete-artifacts"
        self.assertEqual(
            {"checkpoint-20", "smoke.yaml", "train.log", "resume.log", "metadata.json"},
            {path.name for path in release.iterdir()},
        )

    def test_offline_plan_uses_exact_recipe_and_stock_entrypoint(self):
        self.offline_bundle()
        plan = build_plan(self.bundle, self.root, "rl", self.halo, method="offline-grpo")
        self.assertEqual("offline-grpo", plan["method"])
        self.assertEqual([str(self.bundle / "offline-grpo.jsonl")], plan["config"]["dataset"])
        self.assertEqual([sys.executable, "scripts/training/grpo/offline.py"], plan["commands"][0][:2])
        self.assertEqual(
            OFFLINE_CONFIG_KEYS | {"push_to_hub", "trust_remote_code", "generate_eval_examples"}, set(plan["config"])
        )
        self.assertFalse(plan["config"]["generate_eval_examples"])
        self.assertTrue(plan["config"]["drop_degenerate_groups"])
        self.assertNotIn("rewards", plan["config"])
        path = self.bundle / "gemma-smoke.yaml"
        config = json.loads(path.read_text())
        config["drop_degenerate_groups"] = False
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "candidate"):
            build_plan(self.bundle, self.root, "bad-rl", self.halo, method="offline-grpo")
        config["drop_degenerate_groups"] = True
        config["packing"] = False
        path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "complete candidate"):
            build_plan(self.bundle, self.root, "mixed-recipe", self.halo, method="offline-grpo")

    def test_method_specific_data_is_required_and_ambiguous_bundles_fail(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            build_plan(self.bundle, self.root, "missing-rl", self.halo, method="offline-grpo")
        self.offline_bundle()
        (self.bundle / "train.jsonl").write_text("must not be selected")
        with self.assertRaisesRegex(ValueError, "only the selected"):
            build_plan(self.bundle, self.root, "ambiguous", self.halo, method="offline-grpo")
        with self.assertRaisesRegex(ValueError, "sft or offline-grpo"):
            build_plan(self.bundle, self.root, "online", self.halo, method="online-grpo")

    def test_offline_grpo_cli_dry_run_never_calls_a_provider(self):
        self.offline_bundle()
        out = io.StringIO()
        with (
            redirect_stdout(out),
            patch("competition.ledgerpay.run_smoke.subprocess.Popen") as child,
            patch("competition.ledgerpay.run_smoke.HfApi") as api,
        ):
            result = main(
                ["--bundle", str(self.bundle), "--scratch", str(self.root), "--method", "offline-grpo", "--dry-run"]
            )
        self.assertEqual(0, result)
        self.assertEqual("offline-grpo", json.loads(out.getvalue())["plan"]["method"])
        child.assert_not_called()
        api.assert_not_called()

    def test_offline_grpo_reuses_resume_and_artifact_guards_for_both_budgets(self):
        self.offline_bundle()
        data = self.bundle / "offline-grpo.jsonl"
        original_data = data.read_bytes()
        for steps in (2, 20):
            plan = build_plan(self.bundle, self.root, f"rl-{steps}", self.halo, steps=steps, method="offline-grpo")
            output = Path(plan["output"])
            commands = []

            def phase(command, root, environment, log, remaining, *, commands=commands, output=output, steps=steps):
                commands.append(command)
                self.assertEqual("scripts/training/grpo/offline.py", command[1])
                log.write_text("Offline fixture; no Halo execution")
                (output / "checkpoints").mkdir(exist_ok=True)
                if len(commands) == 2:
                    self.assertFalse((output / f"checkpoints/checkpoint-{steps}").exists())
                for step in (steps - 1, steps):
                    path = output / f"checkpoints/checkpoint-{step}"
                    if not path.exists():
                        _checkpoint(path)
                        (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
                        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
                            (path / name).write_bytes(b"offline fixture")

            with (
                self.subTest(steps=steps),
                patch(
                    "competition.ledgerpay.run_smoke.machine_report", return_value={"dataset": {"passed": True}}
                ) as preflight,
                patch("competition.ledgerpay.run_smoke._run_phase", side_effect=phase),
            ):
                result = run_smoke(plan)
            preflight.assert_called_once_with(data, self.root, "offline-grpo", True)
            self.assertEqual("offline-grpo", result["method"])
            self.assertTrue(commands[1][-1].endswith(f"checkpoint-{steps - 1}"))
            self.assertTrue((output / f"initial-checkpoint-{steps}").is_dir())
            self.assertTrue((output / f"complete-artifacts/checkpoint-{steps}/trainer_state.json").is_file())
            self.assertFalse((output / f"complete-artifacts/checkpoint-{steps - 1}").exists())
        self.assertEqual(original_data, data.read_bytes())

    def test_public_bucket_never_receives_an_upload(self):
        api = Mock()
        api.bucket_info.return_value.private = False
        with (
            patch("competition.ledgerpay.run_smoke.HfApi", return_value=api),
            self.assertRaisesRegex(ValueError, "must be private"),
        ):
            sync_completed(self.root, "owner/bucket", "run")
        api.sync_bucket.assert_not_called()

    def test_private_bucket_sync_is_prefix_scoped_and_never_deletes(self):
        api = Mock()
        api.bucket_info.return_value.private = True
        with patch("competition.ledgerpay.run_smoke.HfApi", return_value=api):
            sync_completed(self.root, "owner/bucket", "run")
        api.bucket_info.assert_called_once_with(bucket_id="owner/bucket")
        api.sync_bucket.assert_called_once_with(
            source=str(self.root), dest="hf://buckets/owner/bucket/run", delete=False
        )


if __name__ == "__main__":
    unittest.main()
