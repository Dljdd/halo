"""Schema2 training evidence and complete arithmetic-copy boundaries without model execution."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay import modal_export, serve_evaluate
from competition.ledgerpay import training_review_v2 as review
from competition.ledgerpay.tests import test_arithmetic_serving, test_export_arithmetic, test_modal_export
from competition.ledgerpay.tests.test_arithmetic_serving import sha
from competition.ledgerpay.tests.test_compositional_serving import aligned_training_review, rehash, write


def schema2_review():
    reviewed = aligned_training_review()
    manifest = json.loads(
        (Path(__file__).parents[2] / "artifacts/ledgerpay-mixed-500/alignment-manifest.json").read_text()
    )
    extras = [f"supplemental-{index}" for index in range(240)]
    manifest.update(
        schema=2,
        source_sha256="1" * 64,
        base_case_count=1079,
        base_source_sha256="7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f",
        split_contract="base_seed42_validation_unchanged_supplemental_train_only",
        train_only_groups={f"pair-{i}": extras[i : i + 2] for i in range(0, 240, 2)},
    )
    train = manifest["splits"]["train"]
    train["case_ids"].extend(extras)
    train["source_row_sha256"].update({case_id: "3" * 64 for case_id in extras})
    train.update(case_count=1103, row_count=2731)
    reviewed["alignment_manifest"] = manifest
    proof = reviewed["alignment_proof"]
    proof.update(
        decision_rows=3238,
        split_row_counts={"train": 2731, "test": 507},
        split_case_counts={"train": 1103, "test": 216},
        tokenizer_files=deepcopy(manifest["tokenizer_files"]),
    )
    for key in ("production_batch", "padding_batch"):
        proof[key]["decision_rows"] = 3238
    metadata = reviewed["metadata"]
    metadata["alignment_runtime_proof"] = deepcopy(proof)
    metadata["preflight"]["dataset"].update(row_count=3238, split_row_counts=proof["split_row_counts"])
    source = metadata["source"]["files"]
    source["source-trajectories.jsonl"]["sha256"] = manifest["source_sha256"]
    source["gemma-aligned.jinja"]["sha256"] = manifest["template_sha256"]
    raw = json.dumps(manifest, sort_keys=True).encode()
    source["alignment-manifest.json"] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    metadata["source"]["sha256"] = hashlib.sha256(
        json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    for name, key in (
        ("metadata.json", "metadata"),
        ("smoke.yaml", "recipe"),
        ("alignment-proof.json", "alignment_proof"),
        ("alignment-manifest.json", "alignment_manifest"),
    ):
        raw = json.dumps(reviewed[key], sort_keys=True).encode()
        reviewed["files"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    return reviewed


class TrainingReviewV2Tests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def required_export(self):
        legacy = test_arithmetic_serving.ArithmeticServingTests()
        legacy.root = self.root
        source, path = legacy.required_export()
        provenance = json.loads(path.read_text())
        provenance["plan"].update(
            training_provenance=schema2_review(),
            training_review_contract=review.CONTRACT,
            training_review_source_sha256=sha(Path(review.__file__)),
        )
        rehash(provenance)
        audit = provenance["arithmetic_audit"]
        snapshot = {
            "status": "structural_snapshot",
            "purpose": "pre_arithmetic_structural_snapshot",
            "arithmetic_verified": False,
            **{key: deepcopy(provenance[key]) for key in ("plan", "source_checkpoint", "merged")},
        }
        snapshot_path = path.with_name(audit["structural_snapshot_file"])
        write(snapshot_path, snapshot)
        audit["structural_snapshot_sha256"] = sha(snapshot_path)
        audit["report"]["merge_provenance_sha256"] = sha(snapshot_path)
        report_path = path.with_name(audit["report_file"])
        write(report_path, audit["report"])
        audit["report_sha256"] = sha(report_path)
        write(path, provenance)
        return source, path

    def test_schema2_validator_preserves_legacy_completion_and_every_row_mask_requirements(self):
        validated = schema2_review()
        self.assertIs(review.build_training_validator()(validated, "aligned-run"), validated)
        for key in ("base_source_sha256", "split_contract", "base_case_count"):
            changed = deepcopy(validated)
            changed["alignment_manifest"][key] = "invalid"
            with self.subTest(key=key), self.assertRaises(ValueError):
                review.build_training_validator()(changed, "aligned-run")
        for mutation in (
            "base_order",
            "base_hash",
            "test_order",
            "cross_partition",
            "reverse_pair",
            "missing_pair",
            "mask",
            "verifier",
            "resume",
            "schema1",
        ):
            changed = deepcopy(validated)
            manifest = changed["alignment_manifest"]
            if mutation == "base_order":
                manifest["splits"]["train"]["case_ids"][:2] = reversed(manifest["splits"]["train"]["case_ids"][:2])
            elif mutation == "base_hash":
                manifest["splits"]["train"]["source_row_sha256"][manifest["splits"]["train"]["case_ids"][0]] = "0" * 64
            elif mutation == "test_order":
                manifest["splits"]["test"]["case_ids"].reverse()
            elif mutation == "cross_partition":
                manifest["train_only_groups"]["pair-0"][0] = manifest["splits"]["test"]["case_ids"][0]
            elif mutation == "reverse_pair":
                manifest["train_only_groups"]["pair-0"].reverse()
            elif mutation == "missing_pair":
                manifest["train_only_groups"].pop("pair-0")
            elif mutation == "mask":
                changed["alignment_proof"]["padding_batch"]["ownership_mismatches"] = 1
            elif mutation == "verifier":
                changed["alignment_proof"]["verifier_sha256"] = "0" * 64
            elif mutation == "resume":
                changed["metadata"]["commands"][-1][-1] = "--resume_from_checkpoint=checkpoint-98"
            else:
                manifest["schema"] = 1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                review.build_training_validator()(changed, "aligned-run")
        with self.assertRaises(ValueError):
            serve_evaluate.build_aligned_training_validator()(validated, "aligned-run")
        serve_evaluate.build_aligned_training_validator()(aligned_training_review(), "aligned-run")

    def test_complete_schema2_arithmetic_copy_and_modal_mount_alias(self):
        source, path = self.required_export()
        self.assertEqual(100, review.verify_candidate(json.loads(path.read_text())))
        copied = review.copy_verified_candidate(source, path, self.root / "copy")
        self.assertEqual(1013, len(copied["export_provenance"]["arithmetic_audit"]["report"]["rows"]))
        mount = self.root / "modal-alias"
        mount.symlink_to(source.parent, target_is_directory=True)
        review.copy_verified_candidate(
            mount / "merged", mount / path.name, self.root / "alias-copy", trusted_mount=mount
        )

    def test_arithmetic_and_source_pins_fail_before_any_weight_copy(self):
        source, path = self.required_export()
        original = json.loads(path.read_text())
        for mutation in (
            "missing_arithmetic",
            "unrequired",
            "wrong_source",
            "wrong_contract",
            "geometry",
            "row_missing",
            "preaudit",
            "wrong_step",
        ):
            provenance = deepcopy(original)
            if mutation == "missing_arithmetic":
                del provenance["plan"]["arithmetic_audit"]
            elif mutation == "unrequired":
                provenance["plan"]["arithmetic_audit"]["required"] = False
            elif mutation == "wrong_source":
                provenance["plan"]["training_review_source_sha256"] = "0" * 64
            elif mutation == "wrong_contract":
                provenance["plan"]["training_review_contract"] = "schema1"
            elif mutation == "geometry":
                provenance["arithmetic_audit"]["report"]["alias_scope"]["full_attention_k_used_as_v_layers"] = []
            elif mutation == "row_missing":
                provenance["arithmetic_audit"]["report"]["rows"].pop()
            elif mutation == "preaudit":
                provenance["status"] = "structural_snapshot"
            else:
                provenance["source_checkpoint"]["global_step"] = 500
            rehash(provenance)
            write(path, provenance)
            with (
                self.subTest(mutation=mutation),
                patch.object(review.shutil, "copyfile") as copy,
                self.assertRaises(ValueError),
            ):
                review.copy_verified_candidate(source, path, self.root / mutation)
            copy.assert_not_called()
        write(path, original)
        path.with_name(original["arithmetic_audit"]["report_file"]).write_text("{}")
        with patch.object(review.shutil, "copyfile") as copy, self.assertRaises(ValueError):
            review.copy_verified_candidate(source, path, self.root / "tampered")
        copy.assert_not_called()

    def test_export_reader_injects_schema2_validator_without_changing_default(self):
        reviewed = schema2_review()
        mapping = {
            "metadata.json": "metadata",
            "smoke.yaml": "recipe",
            "alignment-proof.json": "alignment_proof",
            "alignment-manifest.json": "alignment_manifest",
        }
        for name, key in mapping.items():
            (self.root / name).write_text(json.dumps(reviewed[key], sort_keys=True))
        reader = modal_export.build_training_reader(review.build_training_validator())
        self.assertEqual(reader(self.root, "aligned-run"), reviewed)
        with self.assertRaises(ValueError):
            modal_export.build_training_reader()(self.root, "aligned-run")
        with self.assertRaises(ValueError):
            modal_export.make_export_worker(None, arithmetic=False, training_contract=review.CONTRACT)
        worker = modal_export.make_export_worker(None, arithmetic=True, training_contract=review.CONTRACT)
        with self.assertRaisesRegex(ValueError, "training review"):
            worker({"arithmetic_audit": {"required": True}, "training_review_contract": "schema1"})

    def test_explicit_export_contract_binds_versioned_source_and_keeps_schema1_default(self):
        legacy = test_modal_export.ModalExportTests()
        legacy.root = self.root
        old, _ = legacy.prepare()
        reviewed = schema2_review()
        folder = self.root / "review"
        folder.mkdir()
        for name, key in (
            ("metadata.json", "metadata"),
            ("smoke.yaml", "recipe"),
            ("alignment-proof.json", "alignment_proof"),
            ("alignment-manifest.json", "alignment_manifest"),
        ):
            (folder / name).write_text(json.dumps(reviewed[key], sort_keys=True))
        checker, receipt = test_export_arithmetic.ArithmeticExportTests.inputs(legacy)
        arguments = {
            "method": "sft-aligned",
            "source_run": "aligned-run",
            "training_review": folder,
            "arithmetic_audit_checker": checker,
            "base_integrity_review": receipt,
        }
        with self.assertRaises(ValueError):
            modal_export.export_plan(Path(old["bundle"]), "schema2-export", "source", "output", **arguments)
        plan = modal_export.export_plan(
            Path(old["bundle"]), "schema2-export", "source", "output", training_contract=review.CONTRACT, **arguments
        )
        self.assertEqual(plan["training_review_contract"], review.CONTRACT)
        self.assertEqual(plan["training_review_source_sha256"], sha(Path(review.__file__)))
        self.assertEqual(plan["training_provenance"], reviewed)
        self.assertEqual(plan["resources"], old["resources"])
        self.assertEqual(plan["arithmetic_audit"]["shared_merge_audit_seconds"], 1500)
        self.assertEqual(plan["source_checkpoint"], "/source/aligned-run/checkpoint-100")

    @unittest.skipUnless(importlib.util.find_spec("modal"), "Optional Modal SDK is not installed")
    def test_actual_sdk_schema2_worker_is_bounded_and_review_deserializes_by_value(self):
        import modal  # noqa: PLC0415 -- optional deployment SDK, no account calls
        from modal._serialization import serialize  # noqa: PLC0415 -- optional deployment SDK
        from modal_proto import api_pb2  # noqa: PLC0415 -- optional deployment SDK

        self.assertEqual(modal.__version__, "1.7.0")
        volume = modal.Volume.from_name("offline-schema2-export", create_if_missing=False, version=2)
        volume._hydrate("vo-offlineschema2export", None, api_pb2.VolumeMetadata(name="offline-schema2-export"))
        payload = serialize(
            modal_export.make_export_worker(volume, arithmetic=True, training_contract=review.CONTRACT)
        )
        self.assertLessEqual(len(payload), 60 * 1024)
        (self.root / "worker.pickle").write_bytes(payload)
        (self.root / "review.json").write_text(json.dumps(schema2_review()))
        staged = self.root / "staged/competition/ledgerpay"
        staged.mkdir(parents=True)
        for name in ("__init__.py", "merge_report.py"):
            shutil.copyfile(Path(review.__file__).with_name(name), staged / name)
        script = """
import json,sys
from pathlib import Path
from modal._serialization import deserialize
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'staged'))
worker=deserialize((root/'worker.pickle').read_bytes(),None)
parts=dict(zip(worker.__code__.co_freevars,(cell.cell_contents for cell in worker.__closure__),strict=True))
reader=parts['inspect_training']
validate=dict(zip(reader.__code__.co_freevars,(cell.cell_contents for cell in reader.__closure__),strict=True))['validate']
reviewed=json.loads((root/'review.json').read_text())
validate(reviewed,'aligned-run')
reviewed['alignment_manifest']['train_only_groups']['pair-0'].reverse()
try:validate(reviewed,'aligned-run')
except ValueError:pass
else:raise AssertionError('Pair order must remain checked after serialization')
assert not any(name in sys.modules for name in ('competition.ledgerpay.training_review_v2','competition.ledgerpay.serve_evaluate','competition.ledgerpay.modal_export'))
"""
        subprocess.run(
            [sys.executable, "-c", script, str(self.root)],
            cwd=self.root,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(path for path in sys.path if path and "repo" not in path),
            },
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
