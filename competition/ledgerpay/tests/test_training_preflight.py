"""Offline rejection checks for missing hardware, incomplete saves and unmatched evaluations."""

import hashlib
import importlib.util
import io
import json
import shutil
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpay.training_preflight import (
    GIB,
    MODEL,
    REVISION,
    _available_ram,
    check_checkpoint,
    check_comparison,
    check_dataset,
    check_publication_references,
    machine_report,
    main,
    model_access,
    training_timeouts,
)


class TrainingBudgetTests(unittest.TestCase):
    def test_legacy_and_aligned500_deadlines_are_nested_and_bounded(self):
        for method, steps in (("sft", 2), ("sft", 20), ("offline-grpo", 20), ("sft-aligned", 100)):
            with self.subTest(method=method, steps=steps):
                self.assertEqual(
                    {
                        "training_timeout_seconds": 1200,
                        "subprocess_timeout_seconds": 1500,
                        "worker_timeout_seconds": 1800,
                        "startup_timeout_seconds": 600,
                    },
                    training_timeouts(steps, method=method),
                )
        self.assertEqual(
            {
                "training_timeout_seconds": 4800,
                "subprocess_timeout_seconds": 5100,
                "worker_timeout_seconds": 5400,
                "startup_timeout_seconds": 600,
            },
            training_timeouts(500, method="sft-aligned"),
        )

    def test_extended_steps_require_exact_integer_and_aligned_method(self):
        for method, steps in (
            ("sft", 500),
            ("offline-grpo", 500),
            ("sft", 100),
            ("sft-aligned", True),
            ("sft-aligned", 500.0),
            ("sft-aligned", "500"),
            ("sft-aligned", 501),
            ("other", 2),
        ):
            with self.subTest(method=method, steps=steps), self.assertRaises(ValueError):
                training_timeouts(steps, method=method)


def _aligned_bundle(path: Path) -> Path:
    """Create genuine small Arrow splits for controller checks, without tokenizer or Halo execution."""
    from datasets import Dataset, DatasetDict  # noqa: PLC0415 — optional pinned binary-fixture SDK.

    from competition.ledgerpay.tests.test_training_alignment import trajectory  # noqa: PLC0415 — aligned fixture only.
    from competition.ledgerpay.training_alignment import (  # noqa: PLC0415 — aligned fixture only.
        PRISTINE_TEMPLATE_SHA256,
        case_splits,
        decision_rows,
        trajectory_case_id,
    )

    path.mkdir()
    source = Path(__file__).resolve().parents[1]
    package = path / "competition/ledgerpay"
    package.mkdir(parents=True)
    for name in (
        "__init__.py",
        "run_smoke.py",
        "training_preflight.py",
        "model_reference.py",
        "training_alignment.py",
        "domain.py",
        "protocol.py",
    ):
        shutil.copyfile(source / name, package / name)
    shutil.copyfile(source / "gemma-sft-aligned.yaml", path / "gemma-smoke.yaml")
    (path / "gemma-aligned.jinja").write_text("Offline fixture; actual runtime proof must verify the real template")
    rows = [trajectory(f"aligned-case-{index}") for index in range(4)]
    source_path = path / "source-trajectories.jsonl"
    source_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    splits = case_splits(rows, 1, 42)
    decisions = {
        name: [decision for row in cases for decision in decision_rows(row)] for name, cases in splits.items()
    }
    DatasetDict({name: Dataset.from_list(values) for name, values in decisions.items()}).save_to_disk(
        str(path / "aligned-dataset"), max_shard_size="1MB"
    )
    manifest = {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "datasets_version": "5.0.1",
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "split_seed": 42,
        "validation_cases": 1,
        "template_sha256": hashlib.sha256((path / "gemma-aligned.jinja").read_bytes()).hexdigest(),
        "pristine_template_sha256": PRISTINE_TEMPLATE_SHA256,
        "tokenizer_files": {
            "tokenizer.json": "0" * 64,
            "tokenizer_config.json": "1" * 64,
            "chat_template.jinja": PRISTINE_TEMPLATE_SHA256,
        },
        "splits": {
            name: {
                "case_ids": [trajectory_case_id(row) for row in cases],
                "case_count": len(cases),
                "row_count": len(decisions[name]),
                "source_row_sha256": {
                    trajectory_case_id(row): hashlib.sha256(
                        json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    for row in cases
                },
            }
            for name, cases in splits.items()
        },
    }
    (path / "alignment-manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    return path


def _checkpoint(path: Path) -> None:
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": MODEL, "revision": REVISION, "peft_type": "LORA", "r": 16})
    )
    (path / "trainer_state.json").write_text(json.dumps({"global_step": 10}))
    header = json.dumps(
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "BF16",
                "shape": [16, 1],
                "data_offsets": [0, 32],
            },
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": {
                "dtype": "BF16",
                "shape": [1, 16],
                "data_offsets": [32, 64],
            },
        }
    ).encode()
    (path / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(64))


def _report(path: Path, model: str, seed: int, failed: bool = False) -> None:
    path.write_text(
        json.dumps(
            {
                "policy": "model",
                "model": model,
                "split": "eval",
                "seed": seed,
                "case_count": 2,
                "request_parameters": {"model": model, "seed": seed, "temperature": 0, "max_tokens": 768},
                "evaluation_contract": {
                    "protocol_version": 2,
                    **{
                        key: "a" * 64
                        for key in (
                            "scenarios_sha256",
                            "evaluation_sha256",
                            "protocol_sha256",
                            "domain_sha256",
                            "investigation_sha256",
                        )
                    },
                },
                "aggregate": {
                    "case_count": 2,
                    "completed_case_count": 1 if failed else 2,
                    "failure_count": 1 if failed else 0,
                    "task_success_rate": 0.5 if failed else 1.0,
                },
                "cases": [
                    {"case_id": f"{seed}-a", "completed": True, "task_success": True},
                    {"case_id": f"{seed}-b", "completed": not failed, "task_success": not failed},
                ],
            }
        )
    )


class TrainingPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_aligned_validation_fails_closed_without_optional_binary_sdk(self):
        with patch.dict("sys.modules", {"datasets": None}), self.assertRaisesRegex(ValueError, "datasets==5.0.1"):
            check_dataset(self.root / "aligned-dataset", "sft-aligned")

    def test_missing_release_artifacts_fail_without_claiming_submission_ready(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["release", "--checkpoint", str(self.root / "missing")])
        result = json.loads(out.getvalue())
        self.assertEqual(1, code)
        self.assertFalse(result["checks_passed"])
        self.assertFalse(result["submission_ready"])
        self.assertTrue(all(not check["passed"] for check in result["checks"].values()))

    def test_adapter_structure_is_checked_but_never_claims_weights_loaded(self):
        path = self.root / "checkpoint-10"
        _checkpoint(path)
        self.assertFalse(check_checkpoint(path)["weights_loaded"])
        weights = path / "adapter_model.safetensors"
        weights.write_bytes(weights.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            check_checkpoint(path)

    def test_placeholder_weights_and_wrong_base_revision_are_rejected(self):
        path = self.root / "checkpoint-10"
        _checkpoint(path)
        (path / "adapter_model.safetensors").write_text("TODO")
        with self.assertRaisesRegex(ValueError, "header"):
            check_checkpoint(path)
        config = path / "adapter_config.json"
        config.write_text(json.dumps({"base_model_name_or_path": MODEL, "revision": "main"}))
        with self.assertRaisesRegex(ValueError, "pinned"):
            check_checkpoint(path)

    def test_exact_resume_requires_optimizer_scheduler_and_rng_files(self):
        path = self.root / "checkpoint-10"
        _checkpoint(path)
        with self.assertRaisesRegex(ValueError, "exact resume"):
            check_checkpoint(path, resume=True)
        for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
            (path / name).write_bytes(b"test fixture, not serialized state")
        self.assertTrue(check_checkpoint(path, resume=True)["passed"])
        (path / "trainer_state.json").unlink()
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(1, main(["resume", "--checkpoint", str(path)]))

    def test_comparisons_keep_failed_cases_and_require_three_matching_seeds(self):
        base, trained = [], []
        for seed in range(3):
            base.append(self.root / f"base-{seed}.json")
            trained.append(self.root / f"trained-{seed}.json")
            _report(base[-1], MODEL, seed, failed=True)
            _report(trained[-1], "ledgerpay-trained", seed)
        self.assertEqual([0, 1, 2], check_comparison(base, trained, MODEL, "ledgerpay-trained")["seeds"])
        with self.assertRaisesRegex(ValueError, "at least three"):
            check_comparison(base[:2], trained[:2], MODEL, "ledgerpay-trained")
        report = json.loads(base[0].read_text())
        report["aggregate"]["task_success_rate"] = 1.0
        base[0].write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "denominator"):
            check_comparison(base, trained, MODEL, "ledgerpay-trained")

    def test_mismatched_cases_generation_parameters_and_duplicate_seeds_fail(self):
        base, trained = [], []
        for seed in range(3):
            base.append(self.root / f"base-{seed}.json")
            trained.append(self.root / f"trained-{seed}.json")
            _report(base[-1], MODEL, seed)
            _report(trained[-1], "trained", seed)
        for field in ("cases", "request_parameters", "seed"):
            original = json.loads(trained[1].read_text())
            changed = json.loads(trained[1].read_text())
            if field == "cases":
                changed["cases"][0]["case_id"] = "other"
            elif field == "request_parameters":
                changed[field]["max_tokens"] = 1024
            else:
                changed["seed"] = changed["request_parameters"]["seed"] = 0
            trained[1].write_text(json.dumps(changed))
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_comparison(base, trained, MODEL, "trained")
            trained[1].write_text(json.dumps(original))

    def test_changed_or_missing_scorer_contract_rejects_the_comparison(self):
        base, trained = [], []
        for seed in range(3):
            base.append(self.root / f"base-{seed}.json")
            trained.append(self.root / f"trained-{seed}.json")
            _report(base[-1], MODEL, seed)
            _report(trained[-1], "trained", seed)
        report = json.loads(trained[0].read_text())
        report["evaluation_contract"]["scenarios_sha256"] = "b" * 64
        trained[0].write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "contracts differ"):
            check_comparison(base, trained, MODEL, "trained")
        report.pop("evaluation_contract")
        trained[0].write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "complete data/scorer"):
            check_comparison(base, trained, MODEL, "trained")

    def test_tied_nonfinite_and_singleton_offline_groups_fail(self):
        path = self.root / "data.jsonl"
        row = {
            "prompt": [{"role": "user", "content": "case"}],
            "completions": [[{"role": "assistant", "content": "one"}], [{"role": "assistant", "content": "two"}]],
            "rewards": [1.0, 0.0],
        }
        path.write_text((json.dumps(row) + "\n") * 10)
        self.assertEqual(10, check_dataset(path, "offline-grpo")["row_count"])
        for rewards in ([1.0, 1.0], [1.0, float("nan")], [1.0], [True, 0.0]):
            row["rewards"] = rewards
            path.write_text((json.dumps(row) + "\n") * 10)
            with self.subTest(rewards=rewards), self.assertRaises(ValueError):
                check_dataset(path, "offline-grpo")

    def test_offline_completions_cannot_include_environment_observations(self):
        path = self.root / "data.jsonl"
        row = {
            "prompt": [{"role": "user", "content": "case"}],
            "completions": [
                [{"role": "assistant", "content": "lookup"}, {"role": "user", "content": "environment observation"}],
                [{"role": "assistant", "content": "finish"}],
            ],
            "rewards": [0.0, 1.0],
        }
        path.write_text((json.dumps(row) + "\n") * 10)
        with self.assertRaisesRegex(ValueError, "single-assistant"):
            check_dataset(path, "offline-grpo")

    def test_mixed_flat_and_informative_groups_follow_recipe_drop_policy(self):
        path = self.root / "mixed.jsonl"
        row = {
            "prompt": [{"role": "user", "content": "case"}],
            "completions": [[{"role": "assistant", "content": "one"}], [{"role": "assistant", "content": "two"}]],
            "rewards": [1.0, 0.0],
        }
        informative = json.dumps(row) + "\n"
        row["rewards"] = [1.0, 1.0]
        flat = json.dumps(row) + "\n"
        path.write_text(informative * 10 + flat * 3)
        result = check_dataset(path, "offline-grpo")
        self.assertEqual(13, result["row_count"])
        self.assertEqual(10, result["informative_group_count"])
        self.assertEqual(3, result["degenerate_group_count"])
        path.write_text(informative * 9 + flat * 20)
        with self.assertRaisesRegex(ValueError, "at least ten"):
            check_dataset(path, "offline-grpo")

    def test_machine_probe_missing_cuda_fails_even_with_other_capacity(self):
        data = self.root / "train.jsonl"
        data.write_text((json.dumps({"prompt": [{"role": "assistant", "content": "demo"}]}) + "\n") * 10)
        process = Mock(stdout=json.dumps({"cuda": False, "error_type": "ModuleNotFoundError"}))
        with (
            patch("competition.ledgerpay.training_preflight.subprocess.run", return_value=process),
            patch("competition.ledgerpay.training_preflight.shutil.disk_usage", return_value=Mock(free=200 * GIB)),
        ):
            result = machine_report(data, self.root, "sft", False)
        self.assertFalse(result["cuda"]["passed"])
        self.assertFalse(result["model_access"]["passed"])
        self.assertTrue(result["dataset"]["passed"])

    def test_ram_budget_honors_container_limit_and_current_usage(self):
        meminfo = self.root / "meminfo"
        meminfo.write_text(f"MemAvailable: {256 * GIB // 1024} kB\n")
        (self.root / "memory.max").write_text(str(16 * GIB))
        (self.root / "memory.current").write_text(str(3 * GIB))
        self.assertEqual(13 * GIB, _available_ram(meminfo, self.root))
        (self.root / "memory.max").write_text("max")
        self.assertEqual(256 * GIB, _available_ram(meminfo, self.root))

    def test_public_model_probe_sends_no_credential_and_rejects_external_redirects(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"model_type":"gemma4"}'
        response.status = 200
        opener = Mock()
        opener.open.return_value = response
        with patch("competition.ledgerpay.training_preflight.build_opener", return_value=opener) as builder:
            self.assertTrue(model_access()["passed"])
        self.assertEqual({}, opener.open.call_args.args[0].headers)
        with self.assertRaises(ValueError):
            builder.call_args.args[0].redirect_request(Mock(), None, 307, "", {}, "https://other.example/config")

    def test_publication_placeholders_and_wrong_writeup_hosts_fail(self):
        for url in (
            "",
            "TODO",
            "https://example.com/writeup",
            "https://huggingface.co/user/model",
            "https://[invalid",
        ):
            with self.subTest(url=url):
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(1, main(["release", "--checkpoint", str(self.root), "--writeup-url", url]))
        result = check_publication_references("https://huggingface.co/spaces/user/report", "user/model", "user/data")
        self.assertTrue(result["passed"])
        self.assertFalse(result["public_access_checked"])


@unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires the optional pinned datasets SDK")
class AlignedDatasetTests(unittest.TestCase):
    setUp = TrainingPreflightTests.setUp

    def test_actual_arrow_rows_and_whole_case_split_are_verified(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        result = check_dataset(bundle / "aligned-dataset", "sft-aligned")
        self.assertTrue(result["semantic_arrow_rows_checked"])
        self.assertEqual({"train": 6, "test": 2}, result["split_row_counts"])
        self.assertEqual({"train": 3, "test": 1}, result["split_case_counts"])
        self.assertFalse(result["runtime_mask_proof_executed"])

    def test_real_binary_rows_cannot_be_reordered(self):
        from datasets import DatasetDict, load_from_disk  # noqa: PLC0415

        bundle = _aligned_bundle(self.root / "aligned-inputs")
        data = bundle / "aligned-dataset"
        loaded = load_from_disk(str(data))
        DatasetDict({"train": loaded["train"].select(list(reversed(range(6)))), "test": loaded["test"]}).save_to_disk(
            str(bundle / "replacement")
        )
        del loaded
        shutil.rmtree(data)
        (bundle / "replacement").rename(data)
        with self.assertRaisesRegex(ValueError, "Actual Arrow rows or order"):
            check_dataset(data, "sft-aligned")

    def test_actual_binary_train_rows_cannot_replace_validation_rows(self):
        from datasets import DatasetDict, load_from_disk  # noqa: PLC0415

        bundle = _aligned_bundle(self.root / "aligned-inputs")
        data = bundle / "aligned-dataset"
        loaded = load_from_disk(str(data))
        DatasetDict({"train": loaded["train"], "test": loaded["train"].select([0, 1])}).save_to_disk(
            str(bundle / "replacement")
        )
        del loaded
        shutil.rmtree(data)
        (bundle / "replacement").rename(data)
        with self.assertRaisesRegex(ValueError, "Actual Arrow rows or order"):
            check_dataset(data, "sft-aligned")

    def test_arrow_state_traversal_and_symlink_metadata_fail_before_loading(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        data = bundle / "aligned-dataset"
        state = data / "train/state.json"
        original = state.read_text()
        value = json.loads(original)
        value["_data_files"] = [{"filename": "../../private.arrow"}]
        state.write_text(json.dumps(value))
        with patch("datasets.load_from_disk") as loader, self.assertRaises(ValueError):
            check_dataset(data, "sft-aligned")
        loader.assert_not_called()
        state.unlink()
        outside = self.root / "outside-state.json"
        outside.write_text(original)
        state.symlink_to(outside)
        with patch("datasets.load_from_disk") as loader, self.assertRaisesRegex(ValueError, "symlink"):
            check_dataset(data, "sft-aligned")
        loader.assert_not_called()

    def test_source_and_group_declarations_cannot_be_changed_independently(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        path = bundle / "alignment-manifest.json"
        manifest = json.loads(path.read_text())
        manifest["splits"]["test"]["case_ids"] = manifest["splits"]["train"]["case_ids"][:1]
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "whole-case split"):
            check_dataset(bundle / "aligned-dataset", "sft-aligned")

    def test_source_trace_bytes_are_bound_to_the_manifest(self):
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        source = bundle / "source-trajectories.jsonl"
        source.write_text(source.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "differs from its reviewed manifest"):
            check_dataset(bundle / "aligned-dataset", "sft-aligned")


if __name__ == "__main__":
    unittest.main()
