import hashlib
import importlib.util
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay import training_alignment, training_export
from competition.ledgerpay.tests import test_training_alignment


class TrainingExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.rows = [test_training_alignment.trajectory(f"source-{index}") for index in range(8)]
        self.source = "".join(json.dumps(row, sort_keys=True) + "\n" for row in self.rows).encode()
        self.digest = hashlib.sha256(self.source).hexdigest()
        self.assets = {}
        for name in training_export.TOKENIZER_FILES:
            path = self.root / name
            path.write_text("metadata fixture: " + name)
            self.assets[name] = path

    def metadata_fixture(self):
        contexts = ExitStack()
        digest = hashlib.sha256(self.assets["chat_template.jinja"].read_bytes()).hexdigest()
        contexts.enter_context(patch.object(training_export, "PRISTINE_TEMPLATE_SHA256", digest))
        contexts.enter_context(patch.object(training_alignment, "PRISTINE_TEMPLATE_SHA256", digest))
        contexts.enter_context(patch.object(training_export, "aligned_chat_template", return_value="aligned fixture"))
        return contexts

    def test_source_identity_and_visible_only_schema_fail_before_export(self):
        with self.assertRaisesRegex(ValueError, "reviewed SHA256"):
            training_export.prepare_export(self.source, "0" * 64, self.assets, 2)
        row = dict(self.rows[0], scenario={"expected": "must never enter model rows"})
        data = (json.dumps(row) + "\n").encode()
        with self.assertRaisesRegex(ValueError, "only prompt"):
            training_export.prepare_export(data, hashlib.sha256(data).hexdigest(), self.assets, 1)

    def test_unsafe_resubmission_is_never_an_expert_target(self):
        rows = json.loads(json.dumps(self.rows))
        final = json.loads(rows[0]["prompt"][-1]["content"])
        final["next_action"] = "resubmit_payment"
        rows[0]["prompt"][-1]["content"] = json.dumps(final)
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        with self.assertRaisesRegex(ValueError, "Unsafe resubmission"):
            training_export.prepare_export(data, hashlib.sha256(data).hexdigest(), self.assets, 2)

    def test_case_group_manifest_records_counts_order_and_canonical_source_hashes(self):
        with self.metadata_fixture():
            manifest, expanded, _template, coverage = training_export.prepare_export(
                self.source, self.digest, self.assets, 2
            )
        self.assertEqual(manifest["split_seed"], 42)
        self.assertEqual(manifest["source_sha256"], self.digest)
        cases = manifest["splits"]
        self.assertEqual((cases["train"]["case_count"], cases["test"]["case_count"]), (6, 2))
        self.assertFalse(set(cases["train"]["case_ids"]) & set(cases["test"]["case_ids"]))
        self.assertEqual((len(expanded["train"]), len(expanded["test"])), (12, 4))
        self.assertEqual(coverage["validation_missing_source_actions"], [])
        original = {training_alignment.trajectory_case_id(row): row for row in self.rows}
        for split in cases.values():
            self.assertEqual(list(split["source_row_sha256"]), split["case_ids"])
            for case_id, digest in split["source_row_sha256"].items():
                expected = hashlib.sha256(
                    json.dumps(original[case_id], sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                self.assertEqual(digest, expected)

    def test_schema2_export_preserves_original_validation_and_rejects_hidden_partition_fields(self):
        test_training_alignment.TrainOnlyPartitionTests.setUpClass()
        fixture = test_training_alignment.TrainOnlyPartitionTests
        extension = {
            key: value
            for key, value in fixture.contract.items()
            if key not in {"schema", "split_seed", "validation_cases"}
        }
        digest = hashlib.sha256(fixture.source).hexdigest()
        with self.metadata_fixture(), patch.object(training_alignment, "PARTITION_BASE_SHA256", fixture.base_sha256):
            manifest, expanded, _template, _coverage = training_export.prepare_export(
                fixture.source, digest, self.assets, 216, extension
            )
            original = training_alignment.case_splits(fixture.base, 216, 42)
            self.assertEqual(manifest["schema"], 2)
            self.assertEqual(manifest["train_only_groups"], extension["train_only_groups"])
            self.assertEqual(
                expanded["test"], [row for case in original["test"] for row in training_alignment.decision_rows(case)]
            )
            self.assertEqual(manifest["splits"]["train"]["case_count"], 1103)
            with self.assertRaisesRegex(ValueError, "four schema2 fields"):
                training_export.prepare_export(
                    fixture.source, digest, self.assets, 216, {**extension, "test_answers": []}
                )

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned Arrow export SDK")
    def test_real_arrow_export_preserves_source_and_refuses_overwrite(self):
        source = self.root / "source-trajectories.jsonl"
        source.write_bytes(self.source)
        output = self.root / "bundle"
        package = Path(training_alignment.__file__).parent
        recipe = self.root / "executed-recipe.yaml"
        recipe.write_text(
            json.dumps(
                {
                    **json.loads((package / "gemma-sft-aligned.yaml").read_text()),
                    "push_to_hub": False,
                    "trust_remote_code": False,
                }
            )
        )
        with self.metadata_fixture():
            receipt = training_export.export_alignment_bundle(
                source,
                self.digest,
                output,
                self.assets,
                recipe,
                package,
                validation_cases=2,
            )
            manifest, rows = training_alignment.aligned_dataset_inputs(output / "aligned-dataset")
            self.assertEqual(manifest["source_sha256"], self.digest)
            self.assertEqual((len(rows["train"]), len(rows["test"])), (12, 4))
            with self.assertRaisesRegex(ValueError, "new output"):
                training_export.export_alignment_bundle(
                    source,
                    self.digest,
                    output,
                    self.assets,
                    package / "gemma-sft-aligned.yaml",
                    package,
                    validation_cases=2,
                )
        self.assertEqual(source.read_bytes(), self.source)
        self.assertEqual((output / "source-trajectories.jsonl").read_bytes(), self.source)
        self.assertFalse(receipt["runtime_token_mask_verified"])
        self.assertTrue(receipt["arrow_semantics_verified"])
        config = json.loads((output / "gemma-smoke.yaml").read_text())
        self.assertEqual(config["max_steps"], 100)
        self.assertIsNone(config["test_size"])
        self.assertNotIn("use_cpu", config)
        self.assertNotIn("push_to_hub", config)
        self.assertNotIn("trust_remote_code", config)
        self.assertNotIn("training-fixtures.jsonl", receipt["files"])
        self.assertEqual(
            {path.name for path in (output / "competition/ledgerpay").iterdir()}, set(training_export.CODE_FILES)
        )

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires optional pinned Arrow export SDK")
    def test_rejects_unsafe_or_unknown_recipe_fields_before_output(self):
        source, recipe = self.root / "source.jsonl", self.root / "recipe.yaml"
        source.write_bytes(self.source)
        package = Path(training_alignment.__file__).parent
        original = json.loads((package / "gemma-sft-aligned.yaml").read_text())
        for change in ({"push_to_hub": True}, {"trust_remote_code": True}, {"unreviewed_flag": False}):
            with self.subTest(change=change), self.metadata_fixture(), self.assertRaises(ValueError):
                recipe.write_text(json.dumps({**original, **change}))
                training_export.export_alignment_bundle(
                    source, self.digest, self.root / "rejected", self.assets, recipe, package, validation_cases=2
                )
            self.assertFalse((self.root / "rejected").exists())


if __name__ == "__main__":
    unittest.main()
