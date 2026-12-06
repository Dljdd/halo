"""Offline checks for frozen contracts, model identity, bounded cleanup and failed denominators."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from competition.ledgerpay.datasets import benchmark_scenarios
from competition.ledgerpay.policy import PolicyFailure
from competition.ledgerpay.serve_evaluate import (
    MODEL,
    REVISION,
    SEEDS,
    TRAINED_ALIAS,
    RuntimeDeadline,
    bounded_runtime,
    copy_verified_model,
    evaluate_regression,
    evaluation_contract,
    run,
    running_server,
    server_command,
    server_environment,
    stop_process_group,
    verify_frozen_evaluation,
    verify_regression,
    verify_server_identity,
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def frozen_fixture(root):
    files = {}
    for name in ("frozen_eval_cases.jsonl", "frozen_eval_fixtures.jsonl"):
        content = (name + "\n").encode()
        (root / name).write_bytes(content)
        files[name] = hashlib.sha256(content).hexdigest()
    manifest = {
        "seeds": list(SEEDS),
        "case_count": 72,
        "cases_per_seed": 24,
        "protocol_version": 2,
        "contracts": {str(seed): evaluation_contract(benchmark_scenarios("eval", seed, 24)) for seed in SEEDS},
        "files": files,
    }
    path = root / "frozen_eval_manifest.json"
    write(path, manifest)
    return path


def merged_fixture(root):
    source = root / "export/merged"
    source.mkdir(parents=True)
    for name, content in {
        "config.json": json.dumps({"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]}),
        "model.safetensors.index.json": json.dumps({"weight_map": {"weight": "model.safetensors"}}),
        "tokenizer.json": "{}",
        "model.safetensors": "fixture weights",
        "chat_template.jinja": "template",
    }.items():
        (source / name).write_text(content)
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in source.iterdir()
    }
    provenance = {
        "status": "complete",
        "plan": {
            "model": MODEL,
            "revision": REVISION,
            "checkpoint_inventory": {"files": {"adapter_model.safetensors": {"sha256": "reviewed"}}},
        },
        "source_checkpoint": {"passed": True, "global_step": 20},
        "merged": {"structural_verified": True, "files": files},
    }
    path = source.parent / "provenance.json"
    write(path, provenance)
    return source, path


def identity(alias=MODEL, root=MODEL):
    return (
        {"data": [{"id": alias, "root": root, "parent": None}]},
        {"version": "0.32.0"},
        {
            "vllm_env": {"VLLM_HALO_PATCHES": "0.32.0|image_identity"},
            "vllm_config": {
                "model_config": {
                    "model": root,
                    "revision": REVISION,
                    "tokenizer": MODEL,
                    "tokenizer_revision": REVISION,
                    "dtype": "torch.bfloat16",
                    "max_model_len": 8192,
                    "quantization": None,
                },
                "kernel_config": {"moe_backend": "triton"},
                "lora_config": None,
            },
        },
    )


class ServingRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_frozen_contract_rejects_changed_hidden_fixture_or_scorer(self):
        path = frozen_fixture(self.root)
        self.assertEqual(72, verify_frozen_evaluation(path)["case_count"])
        manifest = json.loads(path.read_text())
        manifest["contracts"]["202"]["evaluation_sha256"] = "0" * 64
        write(path, manifest)
        with self.assertRaisesRegex(ValueError, "scorer sources"):
            verify_frozen_evaluation(path)
        path = frozen_fixture(self.root)
        (self.root / "frozen_eval_fixtures.jsonl").write_text("altered hidden evidence")
        with self.assertRaisesRegex(ValueError, "file hash"):
            verify_frozen_evaluation(path)

    def test_frozen_contract_rejects_replaced_future_or_monetary_scenarios(self):
        path = frozen_fixture(self.root)
        with (
            patch(
                "competition.ledgerpay.serve_evaluate.benchmark_scenarios",
                return_value=benchmark_scenarios("eval", 999, 24),
            ),
            self.assertRaisesRegex(ValueError, "Generated fixtures"),
        ):
            verify_frozen_evaluation(path)

    def test_verified_copy_keeps_source_unchanged_and_rejects_hash_mismatch(self):
        source, provenance = merged_fixture(self.root)
        original = {p.name: p.read_bytes() for p in source.iterdir()}
        copied = self.root / "scratch/merged"
        result = copy_verified_model(source, provenance, copied)
        self.assertEqual(original, {p.name: p.read_bytes() for p in source.iterdir()})
        self.assertEqual(original, {p.name: p.read_bytes() for p in copied.iterdir()})
        self.assertEqual(sum(len(v) for v in original.values()), result["copied_bytes"])
        (source / "model.safetensors").write_text("changed weights")
        with self.assertRaisesRegex(ValueError, "size|weights"):
            copy_verified_model(source, provenance, self.root / "scratch/second")

    def test_unreviewed_revision_raw_adapter_and_symlink_are_rejected(self):
        source, path = merged_fixture(self.root)
        original = json.loads(path.read_text())
        changed = deepcopy(original)
        changed["plan"]["revision"] = "0" * 40
        write(path, changed)
        with self.assertRaisesRegex(ValueError, "stock-merged"):
            copy_verified_model(source, path, self.root / "copy")
        write(path, original)
        (source / "adapter_config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "file tree"):
            copy_verified_model(source, path, self.root / "copy")
        (source / "adapter_config.json").unlink()
        (source / "link").symlink_to(source / "config.json")
        with self.assertRaisesRegex(ValueError, "symlink"):
            copy_verified_model(source, path, self.root / "copy")

    def test_only_explicit_trusted_volume_root_alias_is_accepted(self):
        source, provenance = merged_fixture(self.root)
        mount = self.root / "sdk-mount"
        mount.symlink_to(source.parent, target_is_directory=True)
        lexical_source, lexical_provenance = mount / source.name, mount / provenance.name
        with self.assertRaisesRegex(ValueError, "regular local file"):
            copy_verified_model(lexical_source, lexical_provenance, self.root / "untrusted-copy")
        result = copy_verified_model(
            lexical_source, lexical_provenance, self.root / "trusted-copy", trusted_mount=mount
        )
        self.assertEqual(str(source), result["source_model"])
        self.assertEqual(str(provenance), result["source_provenance"])
        self.assertEqual(str(mount), result["trusted_mount"])
        self.assertTrue((self.root / "trusted-copy/model.safetensors").is_file())

    def test_stock_original_adapter_config_sidecar_is_preserved_but_root_adapter_is_rejected(self):
        source, provenance = merged_fixture(self.root)
        sidecar = source / "original_adapter_config/adapter_config.json"
        write(sidecar, {"base_model_name_or_path": MODEL, "revision": REVISION, "peft_type": "LORA"})
        record = {"bytes": sidecar.stat().st_size, "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()}
        metadata = json.loads(provenance.read_text())
        metadata["merged"]["files"]["original_adapter_config/adapter_config.json"] = record
        metadata["plan"]["checkpoint_inventory"]["files"]["adapter_config.json"] = record
        write(provenance, metadata)
        copy_verified_model(source, provenance, self.root / "copy")
        self.assertEqual(
            sidecar.read_bytes(), (self.root / "copy/original_adapter_config/adapter_config.json").read_bytes()
        )
        metadata["plan"]["checkpoint_inventory"]["files"]["adapter_config.json"] = {**record, "sha256": "0" * 64}
        write(provenance, metadata)
        with self.assertRaisesRegex(ValueError, "reviewed checkpoint"):
            copy_verified_model(source, provenance, self.root / "different-copy")
        metadata["plan"]["checkpoint_inventory"]["files"]["adapter_config.json"] = record
        (source / "adapter_config.json").write_bytes(sidecar.read_bytes())
        metadata["merged"]["files"]["adapter_config.json"] = record
        write(provenance, metadata)
        with self.assertRaisesRegex(ValueError, "stock-merged"):
            copy_verified_model(source, provenance, self.root / "root-adapter-copy")

    def test_trusted_root_still_rejects_nested_aliases_provenance_links_and_escapes(self):
        source, provenance = merged_fixture(self.root)
        mount = self.root / "sdk-mount"
        mount.symlink_to(source.parent, target_is_directory=True)
        (source.parent / "nested").symlink_to(source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink below"):
            copy_verified_model(mount / "nested", mount / provenance.name, self.root / "copy", trusted_mount=mount)
        (source.parent / "provenance-link.json").symlink_to(provenance)
        with self.assertRaisesRegex(ValueError, "symlink below"):
            copy_verified_model(
                mount / source.name, mount / "provenance-link.json", self.root / "copy", trusted_mount=mount
            )
        with self.assertRaisesRegex(ValueError, "lexical descendants"):
            copy_verified_model(source, mount / provenance.name, self.root / "copy", trusted_mount=mount)
        with self.assertRaisesRegex(ValueError, "lexical descendants"):
            copy_verified_model(
                mount / ".." / "export" / source.name, mount / provenance.name, self.root / "copy", trusted_mount=mount
            )
        (source.parent / "nested").unlink()
        (source.parent / "provenance-link.json").unlink()
        (source / "linked-weight").symlink_to(source / "model.safetensors")
        with self.assertRaisesRegex(ValueError, "symlink"):
            copy_verified_model(mount / source.name, mount / provenance.name, self.root / "copy", trusted_mount=mount)

    def test_server_identity_rejects_wrong_root_revision_dtype_lora_and_build(self):
        models, version, info = identity()
        verify_server_identity(models, version, info, MODEL, MODEL)
        variants = []
        for key, value in (
            ("model", "/foreign"),
            ("revision", "wrong"),
            ("dtype", "float16"),
            ("tokenizer", "/changed-template"),
            ("tokenizer_revision", "wrong"),
        ):
            changed = deepcopy(info)
            changed["vllm_config"]["model_config"][key] = value
            variants.append((models, version, changed))
        changed = deepcopy(info)
        changed["vllm_config"]["lora_config"] = {"max_lora_rank": 16}
        variants.extend(
            [
                (models, version, changed),
                (models, {"version": "0.31.0"}, info),
                ({"data": [{"id": TRAINED_ALIAS, "root": MODEL}]}, version, info),
            ]
        )
        for candidate in variants:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                verify_server_identity(*candidate, MODEL, MODEL)

    def test_identical_bounded_commands_and_no_credentials_in_server_environment(self):
        base = server_command(MODEL, MODEL)
        trained = server_command("/tmp/merged", TRAINED_ALIAS)
        self.assertEqual(REVISION, base[base.index("--revision") + 1])
        self.assertNotIn("--enable-lora", trained)
        for command in (base, trained):
            self.assertEqual("127.0.0.1", command[command.index("--host") + 1])
            self.assertIn("--no-enable-log-requests", command)
            self.assertNotIn("--disable-log-requests", command)
        for flag in (
            "--tokenizer",
            "--tokenizer-revision",
            "--dtype",
            "--max-model-len",
            "--max-num-seqs",
            "--max-num-batched-tokens",
            "--moe-backend",
            "--default-chat-template-kwargs",
        ):
            self.assertEqual(base[base.index(flag) + 1], trained[trained.index(flag) + 1])
        with patch.dict(
            os.environ,
            {
                "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat:/inputs",
                "VLLM_SERVER_DEV_MODE": "1",
                "OPENAI_API_KEY": "test-credential",
                "MODAL_TOKEN_SECRET": "private",
            },
        ):
            environment = server_environment(self.root)
        self.assertNotIn("OPENAI_API_KEY", environment)
        self.assertNotIn("MODAL_TOKEN_SECRET", environment)
        self.assertEqual("/opt/vllm_patches:/opt/nccl_compat:/inputs", environment["PYTHONPATH"])
        with (
            patch.dict(os.environ, {"PYTHONPATH": "/inputs", "VLLM_SERVER_DEV_MODE": "1"}),
            self.assertRaisesRegex(ValueError, "PYTHONPATH"),
        ):
            server_environment(self.root)

    def test_private_identity_route_must_be_enabled(self):
        with (
            patch.dict(os.environ, {"VLLM_SERVER_DEV_MODE": "0"}, clear=True),
            self.assertRaisesRegex(ValueError, "server-info route"),
        ):
            server_environment(self.root)

    def test_cleanup_kills_stubborn_worker_after_leader_exits(self):
        pidfile = self.root / "child.pid"
        child = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"
        leader = (
            "import subprocess,sys,time; from pathlib import Path; "
            "p=subprocess.Popen([sys.executable,'-c',sys.argv[2]]); "
            "Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)"
        )
        process = subprocess.Popen([sys.executable, "-c", leader, str(pidfile), child], start_new_session=True)
        try:
            deadline = time.monotonic() + 5
            while not pidfile.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(pidfile.exists())
            child_pid = int(pidfile.read_text())
            time.sleep(0.1)
            os.kill(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
            stop_process_group(process, grace_seconds=0.1)
            state = Path(f"/proc/{child_pid}/stat")
            deadline = time.monotonic() + 3
            while state.exists() and state.read_text().split()[2] != "Z" and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(not state.exists() or state.read_text().split()[2] == "Z")
        finally:
            stop_process_group(process, grace_seconds=0.1)

    def test_identity_failure_still_stops_owned_process_and_saves_metadata(self):
        process = Mock(pid=7654321, returncode=0)
        process.poll.return_value = None
        models, version, info = identity(TRAINED_ALIAS)
        with (
            patch("competition.ledgerpay.serve_evaluate._port_open", return_value=False),
            patch("competition.ledgerpay.serve_evaluate.importlib.metadata.version", return_value="0.32.0"),
            patch("competition.ledgerpay.serve_evaluate.subprocess.Popen", return_value=process),
            patch("competition.ledgerpay.serve_evaluate._get", side_effect=[models, version, info]),
            patch("competition.ledgerpay.serve_evaluate.stop_process_group") as stop,
            self.assertRaisesRegex(ValueError, "alias"),
            running_server(MODEL, MODEL, self.root, {}, "pinned"),
        ):
            self.fail("Unverified server entered evaluation")
        stop.assert_called_once_with(process)
        saved = json.loads((self.root / "serving-identity-base.json").read_text())
        self.assertFalse(saved["ready"])
        self.assertTrue(saved["stopped"])

    def test_cleanup_still_kills_group_when_global_deadline_interrupts_grace(self):
        process = subprocess.Popen(
            [sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"],
            start_new_session=True,
        )
        try:
            time.sleep(0.1)
            original_sleep = time.sleep
            interrupted = False

            def interrupt_once(seconds):
                nonlocal interrupted
                if not interrupted:
                    interrupted = True
                    raise RuntimeDeadline("deadline")
                original_sleep(seconds)

            with (
                patch("competition.ledgerpay.serve_evaluate.time.sleep", side_effect=interrupt_once),
                self.assertRaises(RuntimeDeadline),
            ):
                stop_process_group(process, grace_seconds=1)
            self.assertEqual(-signal.SIGKILL, process.returncode)
        finally:
            stop_process_group(process, grace_seconds=0.1)

    def test_global_deadline_interrupts_blocking_work(self):
        with self.assertRaises(RuntimeDeadline), bounded_runtime(1):
            time.sleep(5)
        self.assertEqual((0.0, 0.0), signal.getitimer(signal.ITIMER_REAL))

    def test_regression_exact_letters_and_transport_failures_stay_in_denominator(self):
        rows = [
            {"id": str(i), "question": "Question", "choices": ["one", "two", "three", "four"], "answer": 0}
            for i in range(24)
        ]
        path = self.root / "questions.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        write(self.root / "manifest.json", {"questions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.assertEqual(rows, verify_regression(path)[0])
        responses = [" A ", "A. ", PolicyFailure("transport_error")] + ["B"] * 21
        with patch("competition.ledgerpay.serve_evaluate.ChatPolicy.complete", side_effect=responses):
            report = evaluate_regression(rows, MODEL, 101)
        self.assertEqual(24, report["case_count"])
        self.assertEqual(1, report["correct_count"])
        self.assertEqual(2, report["failure_count"])
        self.assertEqual("A. ", report["cases"][1]["response"])
        self.assertEqual(0, report["cases"][0]["expected_answer_index"])
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "frozen manifest"):
            verify_regression(path)

    def test_failed_second_phase_preserves_completed_reports_and_never_compares(self):
        manifest = frozen_fixture(self.root)
        source, provenance = merged_fixture(self.root)
        args = SimpleNamespace(
            output=self.root / "reports",
            scratch_root=self.root / "scratch",
            frozen_eval_manifest=manifest,
            merged_model=source,
            merge_provenance=provenance,
            image_id="image@sha256:" + "a" * 64,
            global_deadline_seconds=30,
            regression_jsonl=None,
        )
        phases = []

        @contextmanager
        def server(model, alias, *unused):
            if alias == TRAINED_ALIAS:
                self.assertEqual(["base-stopped"], phases)
                raise RuntimeError("trained readiness failure")
            try:
                yield {}
            finally:
                phases.append("base-stopped")

        with (
            patch("competition.ledgerpay.serve_evaluate.MERGED_MOUNT", source.parent),
            patch("competition.ledgerpay.serve_evaluate.running_server", side_effect=server),
            patch("competition.ledgerpay.serve_evaluate.server_environment", return_value={}),
            patch("competition.ledgerpay.serve_evaluate.base_inventory", return_value={}),
            patch(
                "competition.ledgerpay.serve_evaluate.ChatPolicy.complete",
                side_effect=PolicyFailure("transport_error"),
            ),
            patch("competition.ledgerpay.serve_evaluate.check_comparison") as comparison,
            self.assertRaisesRegex(RuntimeError, "readiness failure"),
        ):
            run(args)
        comparison.assert_not_called()
        summary = json.loads((args.output / "summary.json").read_text())
        self.assertEqual("failed", summary["status"])
        self.assertFalse(summary["comparison_complete"])
        self.assertEqual(3, len(summary["reports"]))
        for name in summary["reports"]:
            report = json.loads((args.output / name).read_text())
            self.assertEqual(24, report["aggregate"]["failure_count"])
            self.assertEqual(24, report["case_count"])
            self.assertEqual(0, report["aggregate"]["task_success_rate"])

    def test_complete_run_checks_all_six_reports_with_failure_inclusive_denominators(self):
        manifest = frozen_fixture(self.root)
        source, provenance = merged_fixture(self.root)
        args = SimpleNamespace(
            output=self.root / "reports",
            scratch_root=self.root / "scratch",
            frozen_eval_manifest=manifest,
            merged_model=source,
            merge_provenance=provenance,
            image_id="image@sha256:" + "b" * 64,
            global_deadline_seconds=30,
            regression_jsonl=None,
        )
        lifecycle = []

        @contextmanager
        def server(model, alias, *unused):
            if alias == TRAINED_ALIAS:
                self.assertEqual(["start-base", "stop-base"], lifecycle)
            phase = "trained" if alias == TRAINED_ALIAS else "base"
            lifecycle.append("start-" + phase)
            try:
                yield {}
            finally:
                lifecycle.append("stop-" + phase)

        with (
            patch("competition.ledgerpay.serve_evaluate.MERGED_MOUNT", source.parent),
            patch("competition.ledgerpay.serve_evaluate.running_server", side_effect=server),
            patch("competition.ledgerpay.serve_evaluate.server_environment", return_value={}),
            patch("competition.ledgerpay.serve_evaluate.base_inventory", return_value={}),
            patch(
                "competition.ledgerpay.serve_evaluate.ChatPolicy.complete",
                side_effect=PolicyFailure("transport_error"),
            ),
        ):
            summary = run(args)
        self.assertEqual("complete", summary["status"])
        self.assertTrue(summary["comparison_complete"])
        self.assertEqual(6, len(summary["reports"]))
        self.assertEqual(list(SEEDS), summary["comparison"]["seeds"])
        self.assertFalse(summary["comparison"]["provenance_verified"])
        self.assertEqual(["start-base", "stop-base", "start-trained", "stop-trained"], lifecycle)
        self.assertEqual(
            144, sum(json.loads((args.output / name).read_text())["case_count"] for name in summary["reports"])
        )


if __name__ == "__main__":
    unittest.main()
