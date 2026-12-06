"""Offline rejection checks for missing hardware, incomplete saves and unmatched evaluations."""

import io
import json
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
)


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


if __name__ == "__main__":
    unittest.main()
