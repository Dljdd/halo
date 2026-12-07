import hashlib
import importlib.util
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


class TrainOnlyPartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = [trajectory(f"base-{index}") for index in range(1079)]
        cls.extra = [trajectory(f"extra-{index}") for index in range(240)]
        cls.base_bytes = b"".join((json.dumps(row) + "\n").encode() for row in cls.base)
        cls.source = cls.base_bytes + b"".join((json.dumps(row) + "\n").encode() for row in cls.extra)
        cls.base_sha256 = hashlib.sha256(cls.base_bytes).hexdigest()
        cls.contract = {
            "schema": 2,
            "split_seed": 42,
            "validation_cases": 216,
            "base_case_count": 1079,
            "base_source_sha256": cls.base_sha256,
            "split_contract": alignment.TRAIN_ONLY_SPLIT_CONTRACT,
            "train_only_groups": {
                f"pair-{index // 2}": [f"extra-{index}", f"extra-{index + 1}"] for index in range(0, 240, 2)
            },
        }

    def partition(self, source=None, manifest=None):
        with patch.object(alignment, "PARTITION_BASE_SHA256", self.base_sha256):
            return alignment.aligned_case_splits(
                self.source if source is None else source, self.contract if manifest is None else manifest
            )

    def test_original_schema1_and_validation_order_remain_unchanged(self):
        original = alignment.case_splits(self.base, 216, 42)
        self.assertEqual(
            alignment.aligned_case_splits(self.base_bytes, {"schema": 1, "split_seed": 42, "validation_cases": 216}),
            original,
        )
        splits = self.partition()
        self.assertEqual(splits["test"], original["test"])
        self.assertEqual(splits["train"], original["train"] + self.extra)
        self.assertEqual((len(splits["train"]), len(splits["test"])), (1103, 216))
        self.assertFalse(
            {alignment.trajectory_case_id(row) for row in splits["train"]}
            & {alignment.trajectory_case_id(row) for row in splits["test"]}
        )
        reordered_mapping = deepcopy(self.contract)
        reordered_mapping["train_only_groups"] = dict(reversed(list(self.contract["train_only_groups"].items())))
        self.assertEqual(self.partition(manifest=reordered_mapping), splits)
        self.assertTrue(all(set(row) == {"prompt"} for rows in splits.values() for row in rows))

    def test_rejects_changed_prefix_split_contract_and_incomplete_or_overlapping_groups(self):
        changes = (
            ("schema", True),
            ("base_case_count", True),
            ("base_case_count", 1078),
            ("base_source_sha256", "0" * 64),
            ("split_seed", True),
            ("split_seed", 43),
            ("validation_cases", 215),
            ("split_contract", "reshuffle_everything"),
        )
        for key, value in changes:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.partition(manifest={**self.contract, key: value})
        for change in ("missing", "singleton", "base", "duplicate", "reverse", "nonadjacent", "typed"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                manifest = deepcopy(self.contract)
                groups = manifest["train_only_groups"]
                if change == "missing":
                    del groups["pair-0"]
                elif change == "singleton":
                    groups["pair-0"].pop()
                elif change == "base":
                    groups["pair-0"][0] = "base-0"
                elif change == "duplicate":
                    groups["pair-0"][0] = "extra-2"
                elif change == "reverse":
                    groups["pair-0"].reverse()
                elif change == "nonadjacent":
                    groups["pair-0"][1], groups["pair-1"][0] = groups["pair-1"][0], groups["pair-0"][1]
                else:
                    groups["pair-0"] = [False, "extra-1"]
                self.partition(manifest=manifest)
        for source in (self.source.replace(b"base-0", b"base-X", 1), self.source.rsplit(b"\n", 2)[0] + b"\n"):
            with self.assertRaises(ValueError):
                self.partition(source=source)
        duplicate = self.base_bytes + b"".join(
            (json.dumps(row) + "\n").encode() for row in [self.base[0], *self.extra[1:]]
        )
        with self.assertRaises(ValueError):
            self.partition(source=duplicate)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned Arrow export SDK")
    def test_real_arrow_loader_reconstructs_all_rows_and_rejects_repartitioning_or_reordering(self):
        from datasets import Dataset, DatasetDict  # noqa: PLC0415 -- optional pinned Arrow fixture backend

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "source-trajectories.jsonl").write_bytes(self.source)
            (root / "gemma-aligned.jinja").write_text("fixture template")
            cases = self.partition()
            expected = {
                name: [decision for row in rows for decision in alignment.decision_rows(row)]
                for name, rows in cases.items()
            }
            manifest = {
                **self.contract,
                "model": alignment.MODEL,
                "revision": alignment.REVISION,
                "datasets_version": "5.0.1",
                "source_sha256": hashlib.sha256(self.source).hexdigest(),
                "template_sha256": hashlib.sha256(b"fixture template").hexdigest(),
                "pristine_template_sha256": alignment.PRISTINE_TEMPLATE_SHA256,
                "tokenizer_files": {
                    "tokenizer.json": "0" * 64,
                    "tokenizer_config.json": "1" * 64,
                    "chat_template.jinja": alignment.PRISTINE_TEMPLATE_SHA256,
                },
                "splits": {
                    name: {
                        "case_ids": [alignment.trajectory_case_id(row) for row in rows],
                        "case_count": len(rows),
                        "row_count": len(expected[name]),
                        "source_row_sha256": {
                            alignment.trajectory_case_id(row): alignment._digest(row) for row in rows
                        },
                    }
                    for name, rows in cases.items()
                },
            }
            manifest_path = root / "alignment-manifest.json"
            manifest_path.write_text(json.dumps(manifest, sort_keys=True))
            dataset_path = root / "aligned-dataset"
            DatasetDict({name: Dataset.from_list(rows) for name, rows in expected.items()}).save_to_disk(dataset_path)
            with patch.object(alignment, "PARTITION_BASE_SHA256", self.base_sha256):
                loaded_manifest, loaded_rows = alignment.aligned_dataset_inputs(dataset_path)
                self.assertEqual((loaded_manifest, loaded_rows), (manifest, expected))
                for mutation in ("order", "partition", "extra_key", "missing_schema", "row_hash"):
                    with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                        changed = deepcopy(manifest)
                        if mutation == "order":
                            changed["splits"]["train"]["case_ids"].reverse()
                        elif mutation == "partition":
                            changed["splits"]["test"]["case_ids"][0] = "extra-0"
                        elif mutation == "extra_key":
                            changed["unreviewed"] = True
                        elif mutation == "missing_schema":
                            del changed["schema"]
                        else:
                            changed["splits"]["train"]["source_row_sha256"]["extra-0"] = "0" * 64
                        manifest_path.write_text(json.dumps(changed))
                        alignment.aligned_dataset_inputs(dataset_path)
                manifest_path.write_text(json.dumps(manifest))
                expected["train"].reverse()
                DatasetDict({name: Dataset.from_list(rows) for name, rows in expected.items()}).save_to_disk(
                    dataset_path
                )
                with self.assertRaisesRegex(ValueError, "Arrow rows or order"):
                    alignment.aligned_dataset_inputs(dataset_path)


if __name__ == "__main__":
    unittest.main()
