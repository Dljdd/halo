"""Required arithmetic proof coverage and trusted raw sidecar checks, without tensor loading."""

import hashlib
import inspect
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay import serve_evaluate as serving
from competition.ledgerpay.tests.test_compositional_serving import aligned_export, rehash, write

SOURCE_FILES = {
    "halo/checkpoint/tools/adapter_stream_merge.py": {
        "bytes": 34145,
        "sha256": "7aa610f17152d637cad846344ccb0d627eeb935cf7d136e40fa2ff49c9f3b6a7",
    },
    "halo/models/peft_adapters.py": {
        "bytes": 12005,
        "sha256": "d4e043ace77cbcec0d166365ae2bfb9a1a7525d6afbdba3d32379085ee13b3d8",
    },
    "peft/tuners/lora/layer.py": {
        "bytes": 136909,
        "sha256": "330c4c3ca13f25421097fb8f1d2f5cb73c1c92ca497a52c9399461f162e8ed1a",
    },
    "peft/utils/other.py": {
        "bytes": 91381,
        "sha256": "ef3a46f386961443cad22ebf9bf767e5574ff710bcdf0c8408a3141f13528762",
    },
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arithmetic_report(snapshot_sha="2" * 64):
    rows = []
    for layer in range(30):
        for projection in ("q", "k", "o", "v"):
            if projection == "v" and layer in (5, 11, 17, 23, 29):
                continue
            key = f"model.language_model.layers.{layer}.self_attn.{projection}_proj.weight"
            rows.append(
                {
                    "key": key,
                    "shape": [2, 2],
                    "dtype": "BF16",
                    "kind": "adapted",
                    "bitwise_equal": True,
                    "base_sha256": "3" * 64,
                    "merged_sha256": "4" * 64,
                    "expected_sha256": "4" * 64,
                    "analytic_bitwise_equal": True,
                    "finite": True,
                    "adapter_keys": {
                        half: "base_model.model." + key.removesuffix(".weight") + f".lora_{half}.weight"
                        for half in ("A", "B")
                    },
                    "scaling": 2.0,
                    "stock_peft_bitwise_equal": False,
                    "max_abs_stored_dtype_error": 0.0,
                    "stored_update_nonzero_elements": 1,
                    "float32_delta_nonzero_elements": 1,
                    "float32_delta_absmax": 0.5,
                }
            )
    rows += [
        {
            "key": f"model.unadapted_tensor_{index}",
            "shape": [1],
            "dtype": "BF16",
            "kind": "unadapted",
            "elements": 1,
            "base_sha256": "5" * 64,
            "merged_sha256": "5" * 64,
            "bitwise_equal": True,
        }
        for index in range(898)
    ]
    return {
        "schema": 1,
        "purpose": "merge_tensor_arithmetic_audit",
        "complete": True,
        "status": "tensor_arithmetic_verified",
        "arithmetic_verified": True,
        "adapter_tensors_consumed": 230,
        "adapted_projection_count": 115,
        "unadapted_tensor_count": 898,
        "tensor_count": 1013,
        "model": serving.MODEL,
        "revision": serving.REVISION,
        "checkpoint_step": 100,
        "base_integrity_receipt_sha256": "1" * 64,
        "merge_provenance_sha256": snapshot_sha,
        "stock_peft_reference_requested": True,
        "numerical_forward_equivalence_established": False,
        "alias_scope": {
            "num_kv_shared_layers": 0,
            "attention_k_eq_v": True,
            "full_attention_k_used_as_v_layers": [5, 11, 17, 23, 29],
            "inference_alias_execution_verified": False,
        },
        "source_identity": {
            "verified": True,
            "versions": {"halo": "1.3.0", "peft": "0.22.0"},
            "files": deepcopy(SOURCE_FILES),
        },
        "rows": rows,
    }


class ArithmeticServingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.validate = serving.validate_arithmetic_report

    def check(self, report):
        return self.validate(
            report,
            model=serving.MODEL,
            revision=serving.REVISION,
            checkpoint_step=100,
            base_receipt_sha256="1" * 64,
            structural_snapshot_sha256="2" * 64,
        )

    def test_complete_exact_stock_arithmetic_can_differ_from_peft_safe_merge_observation(self):
        report = arithmetic_report()
        self.assertIs(report, self.check(report))
        self.assertFalse(report["rows"][0]["stock_peft_bitwise_equal"])
        self.assertEqual("competition.ledgerpay.merge_report", self.validate.__module__)
        self.assertFalse(inspect.getclosurevars(self.validate).nonlocals)

    def test_mutants_cannot_replace_full_coverage_source_or_exact_fold(self):
        changes = (
            ("complete", False),
            ("status", "tensor_mismatch"),
            ("arithmetic_verified", False),
            ("adapter_tensors_consumed", 228),
            ("adapted_projection_count", 114),
            ("unadapted_tensor_count", 897),
            ("tensor_count", 1012),
            ("checkpoint_step", 20),
            ("base_integrity_receipt_sha256", "0" * 64),
            ("merge_provenance_sha256", "0" * 64),
            ("numerical_forward_equivalence_established", True),
        )
        for key, value in changes:
            report = arithmetic_report()
            report[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(report)
        for name in (
            "missing_row",
            "duplicate_row",
            "analytic",
            "bitwise",
            "hash",
            "unadapted_hash",
            "adapter_mapping",
            "geometry",
            "source_version",
            "source_hash",
            "dtype",
            "alias_forward",
        ):
            report = arithmetic_report()
            if name == "missing_row":
                report["rows"].pop()
            elif name == "duplicate_row":
                report["rows"][-1] = deepcopy(report["rows"][-2])
            elif name in {"analytic", "bitwise", "hash", "adapter_mapping"}:
                row = report["rows"][0]
                if name == "analytic":
                    row["analytic_bitwise_equal"] = False
                if name == "bitwise":
                    row["bitwise_equal"] = False
                if name == "hash":
                    row["expected_sha256"] = "0" * 64
                if name == "adapter_mapping":
                    row["adapter_keys"]["A"] = row["adapter_keys"]["B"]
            elif name == "unadapted_hash":
                report["rows"][-1]["base_sha256"] = "0" * 64
            elif name == "geometry":
                report["alias_scope"]["full_attention_k_used_as_v_layers"] = [5, 11, 17, 23]
            elif name == "source_version":
                report["source_identity"]["versions"]["peft"] = "other"
            elif name == "dtype":
                report["rows"][0]["dtype"] = []
            elif name == "source_hash":
                report["source_identity"]["files"]["peft/utils/other.py"]["sha256"] = "0" * 64
            else:
                report["alias_scope"]["inference_alias_execution_verified"] = True
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.check(report)

    def required_export(self):
        source, path = aligned_export(self.root)
        provenance = json.loads(path.read_text())
        report = arithmetic_report()
        index_path = source / "model.safetensors.index.json"
        write(index_path, {"weight_map": {row["key"]: "model.safetensors" for row in report["rows"]}})
        provenance["merged"]["files"][index_path.name] = {
            "bytes": index_path.stat().st_size,
            "sha256": sha(index_path),
        }
        provenance["plan"]["arithmetic_audit"] = {
            "required": True,
            "inputs": {
                "checker": {"path": "/review/arithmetic.py", "bytes": 1, "sha256": "6" * 64},
                "base_integrity_review": {"path": "/review/base.json", "bytes": 1, "sha256": "1" * 64},
                "validator": {
                    "bytes": Path(serving.__file__).with_name("merge_report.py").stat().st_size,
                    "sha256": sha(Path(serving.__file__).with_name("merge_report.py")),
                },
            },
        }
        rehash(provenance)
        snapshot = {
            "status": "structural_snapshot",
            "purpose": "pre_arithmetic_structural_snapshot",
            "arithmetic_verified": False,
            **{key: deepcopy(provenance[key]) for key in ("plan", "source_checkpoint", "merged")},
        }
        snapshot_path = path.with_name("pre-arithmetic-provenance.json")
        write(snapshot_path, snapshot)
        report["merge_provenance_sha256"] = sha(snapshot_path)
        report_path = path.with_name("arithmetic-audit.json")
        write(report_path, report)
        preflight = {
            "schema": 1,
            "purpose": "merge_arithmetic_source_preflight",
            "status": "source_identity_verified",
            "arithmetic_verified": False,
            "numerical_forward_equivalence_established": False,
            "source_identity": deepcopy(report["source_identity"]),
        }
        preflight_path = path.with_name("arithmetic-source-preflight.json")
        write(preflight_path, preflight)
        provenance.update(
            arithmetic_verified=True,
            arithmetic_audit={
                "passed": True,
                "report_file": report_path.name,
                "report_sha256": sha(report_path),
                "structural_snapshot_file": snapshot_path.name,
                "structural_snapshot_sha256": sha(snapshot_path),
                "source_preflight_file": preflight_path.name,
                "source_preflight_sha256": sha(preflight_path),
                "report": report,
            },
        )
        write(path, provenance)
        return source, path

    def test_required_sidecars_validate_before_copy_and_accept_only_explicit_mount_alias(self):
        source, path = self.required_export()
        serving.verify_aligned_candidate(json.loads(path.read_text()))
        serving.copy_verified_model(source, path, self.root / "copy", checkpoint_mode="sft-aligned")
        mount = self.root / "sdk-root"
        mount.symlink_to(source.parent, target_is_directory=True)
        copied = serving.copy_verified_model(
            mount / "merged",
            mount / path.name,
            self.root / "copy-alias",
            trusted_mount=mount,
            checkpoint_mode="sft-aligned",
        )
        self.assertEqual(1013, len(copied["export_provenance"]["arithmetic_audit"]["report"]["rows"]))

    def test_validator_leaf_remains_bound_to_the_reviewed_export(self):
        _, path = self.required_export()
        original = json.loads(path.read_text())
        for mutation in ("digest", "missing"):
            provenance = deepcopy(original)
            inputs = provenance["plan"]["arithmetic_audit"]["inputs"]
            if mutation == "digest":
                inputs["validator"]["sha256"] = "0" * 64
            else:
                inputs.pop("validator")
            rehash(provenance)
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "validator source"):
                serving.verify_aligned_candidate(provenance)

    def test_preaudit_snapshot_and_missing_or_changed_sidecars_are_never_servable(self):
        source, path = self.required_export()
        snapshot_path = path.with_name("pre-arithmetic-provenance.json")
        with self.assertRaises(ValueError):
            serving.copy_verified_model(source, snapshot_path, self.root / "pre-copy", checkpoint_mode="sft-aligned")
        report_path = path.with_name("arithmetic-audit.json")
        report = report_path.read_bytes()
        report_path.write_bytes(report + b" ")
        with patch.object(serving.shutil, "copyfile") as copy, self.assertRaisesRegex(ValueError, "sidecar"):
            serving.copy_verified_model(source, path, self.root / "bad-copy", checkpoint_mode="sft-aligned")
        copy.assert_not_called()
        report_path.write_bytes(report)
        report_path.unlink()
        report_path.symlink_to(snapshot_path)
        with self.assertRaises(ValueError):
            serving.copy_verified_model(source, path, self.root / "link-copy", checkpoint_mode="sft-aligned")

    def test_rehashed_snapshot_cannot_describe_different_merged_inventory(self):
        source, path = self.required_export()
        provenance = json.loads(path.read_text())
        snapshot_path = path.with_name("pre-arithmetic-provenance.json")
        snapshot = json.loads(snapshot_path.read_text())
        snapshot["merged"]["files"]["model.safetensors"]["sha256"] = "0" * 64
        write(snapshot_path, snapshot)
        provenance["arithmetic_audit"]["structural_snapshot_sha256"] = sha(snapshot_path)
        provenance["arithmetic_audit"]["report"]["merge_provenance_sha256"] = sha(snapshot_path)
        report_path = path.with_name("arithmetic-audit.json")
        write(report_path, provenance["arithmetic_audit"]["report"])
        provenance["arithmetic_audit"]["report_sha256"] = sha(report_path)
        write(path, provenance)
        with self.assertRaisesRegex(ValueError, "snapshot"):
            serving.copy_verified_model(source, path, self.root / "wrong-copy", checkpoint_mode="sft-aligned")

    def test_aligned_without_required_arithmetic_keeps_existing_behavior(self):
        source, path = aligned_export(self.root)
        self.assertIsNone(serving.verify_required_arithmetic(json.loads(path.read_text())))
        serving.copy_verified_model(source, path, self.root / "old-copy", checkpoint_mode="sft-aligned")


if __name__ == "__main__":
    unittest.main()
