import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition.ledgerpay import training_alignment as alignment
from competition.ledgerpay.domain import (
    Case,
    Diagnosis,
    Disposition,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Observation,
    Source,
)
from competition.ledgerpay.protocol import build_conversation, serialize_action


def trajectory(case_id):
    record = Lookup(Source.PROVIDER, "provider-record")
    case = Case(case_id, Flow.OFFRAMP, 100, "order", (Leg("leg", "payout", 100, "A", "N"),), (), (record,))
    finish = Diagnosis(Disposition.UNRESOLVED, (), NextAction.ESCALATE, "The record is unavailable.")
    return {
        "prompt": build_conversation(case, [serialize_action(record), serialize_action(finish)], [Observation(record)])
    }


class TrainingAlignmentTests(unittest.TestCase):
    def runtime_inputs(self, folder):
        config = json.loads(Path(alignment.__file__).with_name("gemma-sft-aligned.yaml").read_text())
        config["dataset"] = [str(folder / "dataset")]
        splits = {
            "train": alignment.decision_rows(trajectory("train")),
            "test": alignment.decision_rows(trajectory("validation")),
        }
        hashes = {name: "0" * 64 for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
        hashes["chat_template.jinja"] = alignment.PRISTINE_TEMPLATE_SHA256
        return config, splits, hashes

    def child_result(self, command, **kwargs):
        request = json.loads(Path(command[command.index("--proof-input") + 1]).read_text())
        result = {
            "passed": True,
            "supervision_contract": alignment.SUPERVISION_CONTRACT,
            "decision_rows": sum(len(rows) for rows in request["expected_splits"].values()),
            "split_row_counts": {name: len(rows) for name, rows in request["expected_splits"].items()},
            "gpu_config_sha256": alignment._digest(request["config"]),
            "verifier_sha256": hashlib.sha256(Path(alignment.__file__).read_bytes()).hexdigest(),
            "gpu_used": False,
            "weights_loaded": False,
        }
        Path(command[command.index("--proof-output") + 1]).write_text(json.dumps(result))
        self.assertEqual(kwargs["timeout"], 180)
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(kwargs["env"]["HF_HUB_OFFLINE"], "1")
        self.assertNotIn("HF_TOKEN", kwargs["env"])
        self.assertNotIn("OPENROUTER_API_KEY", kwargs["env"])
        return SimpleNamespace(returncode=0)

    def test_runtime_wrapper_isolates_cpu_and_preserves_original_gpu_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config, splits, hashes = self.runtime_inputs(folder)
            original = deepcopy(config)
            with (
                patch.object(alignment, "_tokenizer_assets", return_value={}),
                patch.object(alignment.subprocess, "run", side_effect=self.child_result),
                patch.dict(os.environ, {"HF_TOKEN": "synthetic-secret", "OPENROUTER_API_KEY": "synthetic-secret"}),
            ):
                report = alignment.verify_runtime_alignment(
                    folder / "dataset", splits, config, folder / "cache", hashes
                )
            self.assertTrue(report["passed"])
            self.assertEqual(config, original)
            self.assertTrue(config["bf16"])
            self.assertNotIn("use_cpu", config)

    def test_runtime_wrapper_fails_closed_on_timeout_or_wrong_row_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config, splits, hashes = self.runtime_inputs(folder)
            with (
                patch.object(alignment, "_tokenizer_assets", return_value={}),
                patch.object(alignment.subprocess, "run", side_effect=subprocess.TimeoutExpired("cpu-proof", 180)),
                self.assertRaises(ValueError) as failure,
            ):
                alignment.verify_runtime_alignment(folder / "dataset", splits, config, folder / "cache", hashes)
            self.assertEqual(failure.exception.diagnostics["reason"], "alignment_cpu_proof_did_not_complete")

            def wrong_result(command, **kwargs):
                result = self.child_result(command, **kwargs)
                output = Path(command[command.index("--proof-output") + 1])
                report = json.loads(output.read_text())
                report["decision_rows"] -= 1
                output.write_text(json.dumps(report))
                return result

            with (
                patch.object(alignment, "_tokenizer_assets", return_value={}),
                patch.object(alignment.subprocess, "run", side_effect=wrong_result),
                self.assertRaisesRegex(ValueError, "contract_mismatch"),
            ):
                alignment.verify_runtime_alignment(folder / "dataset", splits, config, folder / "cache", hashes)

    def test_runtime_wrapper_rejects_gpu_recipe_changes_before_any_asset_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config, splits, hashes = self.runtime_inputs(folder)
            config["test_size"] = 0.1
            with patch.object(alignment, "_tokenizer_assets") as download:
                with self.assertRaisesRegex(ValueError, "aligned_gpu_recipe_required"):
                    alignment.verify_runtime_alignment(folder / "dataset", splits, config, folder / "cache", hashes)
                download.assert_not_called()

    def test_failed_child_retains_only_bounded_parsed_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config, splits, hashes = self.runtime_inputs(folder)

            def failed_child(command, **_kwargs):
                output = Path(command[command.index("--proof-output") + 1])
                output.write_text(
                    json.dumps(
                        {
                            "passed": False,
                            "error_type": "ValueError",
                            "reason": "assistant_ownership_mismatch",
                            "message": "synthetic-sensitive-payload",
                            "locals": {"secret": "synthetic-sensitive-payload"},
                            "failure_frames": [
                                {
                                    "filename": "/workspace/proof.py",
                                    "function": "check",
                                    "line": 12,
                                    "source": "synthetic-sensitive-payload",
                                }
                            ]
                            * 12,
                        }
                    )
                )
                return SimpleNamespace(returncode=1)

            with (
                patch.object(alignment, "_tokenizer_assets", return_value={}),
                patch.object(alignment.subprocess, "run", side_effect=failed_child),
                self.assertRaises(ValueError) as failure,
            ):
                alignment.verify_runtime_alignment(folder / "dataset", splits, config, folder / "cache", hashes)
            diagnostics = failure.exception.diagnostics
            self.assertEqual(len(diagnostics["failure_frames"]), 8)
            self.assertNotIn("synthetic-sensitive-payload", json.dumps(diagnostics))
            self.assertEqual(json.loads((folder / "cache/alignment-proof-failure.json").read_text()), diagnostics)

    def test_split_groups_whole_cases_before_expansion(self):
        rows = [trajectory(str(index)) for index in range(12)]
        original = deepcopy(rows)
        splits = alignment.case_splits(rows, 3)
        repeated = alignment.case_splits(list(reversed(rows)), 3)
        self.assertEqual(splits, repeated)
        self.assertEqual(rows, original)
        ids = {split: {alignment.trajectory_case_id(row) for row in values} for split, values in splits.items()}
        self.assertEqual((len(ids["train"]), len(ids["test"])), (9, 3))
        self.assertFalse(ids["train"] & ids["test"])
        for split, values in splits.items():
            expanded = [decision for row in values for decision in alignment.decision_rows(row)]
            self.assertEqual(len(expanded), len(values) * 2)
            self.assertEqual(
                {json.loads(row["prompt"][1]["content"])["case"]["case_id"] for row in expanded}, ids[split]
            )

    def test_decision_rows_expose_only_current_history_and_one_target(self):
        row = trajectory("case")
        first, final = alignment.decision_rows(row)
        self.assertEqual(first["prompt"], row["prompt"][:3])
        self.assertNotIn("observation", first["prompt"][-2]["content"])
        self.assertEqual(final, row)
        first["prompt"][0]["content"] = "changed"
        self.assertNotEqual(first["prompt"][0], row["prompt"][0])

    def test_rejects_reference_fields_mismatched_observations_and_early_finish(self):
        for location in ("row", "case", "counter", "observation", "finish"):
            with self.subTest(location=location):
                row = trajectory("case")
                if location == "row":
                    row["expected"] = "hidden"
                elif location == "case":
                    payload = json.loads(row["prompt"][1]["content"])
                    payload["case"]["expected"] = "hidden"
                    row["prompt"][1]["content"] = json.dumps(payload)
                elif location == "counter":
                    payload = json.loads(row["prompt"][3]["content"])
                    payload["lookups_used"] = 0
                    row["prompt"][3]["content"] = json.dumps(payload)
                elif location == "observation":
                    payload = json.loads(row["prompt"][3]["content"])
                    payload["observation"]["lookup"]["record_id"] = "different"
                    row["prompt"][3]["content"] = json.dumps(payload)
                else:
                    row["prompt"][2] = deepcopy(row["prompt"][-1])
                with self.assertRaises(ValueError):
                    alignment.decision_rows(row)

    def test_rejects_duplicate_cases_and_invalid_split_sizes(self):
        for count in (0, 2, True):
            with self.assertRaises(ValueError):
                alignment.case_splits([trajectory("a"), trajectory("b")], count)
        with self.assertRaises(ValueError):
            alignment.case_splits([trajectory("a"), trajectory("a")], 1)

    def test_template_patch_refuses_unknown_assets_and_changes_only_the_owned_block(self):
        with self.assertRaises(ValueError):
            alignment.aligned_chat_template("unverified template")
        source = "prefix\n" + alignment._THINKING_BLOCK + "\nsuffix"
        with patch.object(alignment, "PRISTINE_TEMPLATE_SHA256", hashlib.sha256(source.encode()).hexdigest()):
            result = alignment.aligned_chat_template(source)
        self.assertEqual(result, "prefix\n" + alignment._ALIGNED_BLOCK + "\nsuffix")


if __name__ == "__main__":
    unittest.main()
