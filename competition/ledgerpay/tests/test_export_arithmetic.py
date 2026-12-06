"""Offline boundaries for explicitly required arithmetic verification in CPU export."""

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpay.modal_export import (
    arithmetic_inputs,
    build_bounded_command_runner,
    build_checkpoint_reader,
    export_plan,
    make_export_worker,
    submit,
)
from competition.ledgerpay.tests import test_arithmetic_serving, test_modal_export, test_training_preflight


class ArithmeticExportTests(unittest.TestCase):
    setUp = test_modal_export.ModalExportTests.setUp
    billing_file = test_modal_export.ModalExportTests.billing_file
    prepare = test_modal_export.ModalExportTests.prepare
    aligned_review = test_modal_export.ModalExportTests.aligned_review

    def inputs(self):
        checker = self.root / "checker.py"
        shutil.copyfile(Path(__file__).resolve().parents[1] / "merge_arithmetic.py", checker)
        receipt = self.root / "base-integrity.json"
        source = (
            Path(__file__).resolve().parents[2]
            / "artifacts/ledgerpay-evaluation20-r4/integrity/base-hf-integrity.json"
        )
        shutil.copyfile(source, receipt)
        return checker, receipt

    def plan(self, billing=False):
        legacy, _ = self.prepare(billing=billing)
        checker, receipt = self.inputs()
        return export_plan(
            Path(legacy["bundle"]),
            "audited-export",
            legacy["source_volume"],
            legacy["output_volume"],
            Path(legacy["billing_evidence_file"]) if billing else None,
            legacy["workspace"],
            Path(legacy["checkpoint_review_file"]),
            "sft-aligned",
            "aligned-run",
            self.aligned_review(),
            checker,
            receipt,
        )

    def worker(self, mode="passed", clock=(0, 100, 700)):
        """Exercise orchestration with tiny structural shards; no tensor arithmetic is simulated as evidence."""
        plan = self.plan(billing=True)
        checkpoint = self.root / "source/aligned-run/checkpoint-100"
        checkpoint.parent.mkdir(parents=True)
        test_training_preflight._checkpoint(checkpoint)
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 100}))
        plan["checkpoint_inventory"] = build_checkpoint_reader()(checkpoint)
        Path(plan["checkpoint_review_file"]).write_text(json.dumps(plan["checkpoint_inventory"]))
        plan["sha256"] = hashlib.sha256(
            json.dumps(
                {key: value for key, value in plan.items() if key != "sha256"}, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        for item in (self.root / "aligned-review").iterdir():
            shutil.copyfile(item, checkpoint.parent / item.name)
        inputs = self.root / "inputs"
        inputs.mkdir(exist_ok=True)
        for name, filename in (
            ("checker", "arithmetic-audit.py"),
            ("base_integrity_review", "base-integrity-review.json"),
        ):
            shutil.copyfile(plan["arithmetic_audit"]["inputs"][name]["path"], inputs / filename)
        run = self.root / "scratch/audited-export"
        destination = self.root / "durable/audited-export"
        if mode == "storage":
            plan["max_durable_artifact_bytes"] = 1
        calls, volume = [], Mock()

        def bounded(command, **kwargs):
            calls.append((command, kwargs))
            if "--source-preflight" in command:
                proof = {
                    "schema": 1,
                    "purpose": "merge_arithmetic_source_preflight",
                    "status": "source_identity_verified",
                    "arithmetic_verified": False,
                    "numerical_forward_equivalence_established": False,
                    "source_identity": test_arithmetic_serving.arithmetic_report()["source_identity"],
                }
                Path(command[command.index("--output") + 1]).write_text(json.dumps(proof))
                return
            if command[0] == "halo":
                merged = run / "merged"
                merged.mkdir()
                rows = test_arithmetic_serving.arithmetic_report()["rows"]
                header, offset = {}, 0
                for row in rows:
                    count = 1
                    for size in row["shape"]:
                        count *= size
                    header[row["key"]] = {
                        "dtype": row["dtype"],
                        "shape": row["shape"],
                        "data_offsets": [offset, offset + 2 * count],
                    }
                    offset += 2 * count
                encoded = json.dumps(header).encode()
                (merged / "model-00001-of-00001.safetensors").write_bytes(
                    struct.pack("<Q", len(encoded)) + encoded + bytes(offset)
                )
                (merged / "config.json").write_text(
                    json.dumps({"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]})
                )
                index = {
                    "metadata": {"total_size": offset},
                    "weight_map": {row["key"]: "model-00001-of-00001.safetensors" for row in rows},
                }
                (merged / "model.safetensors.index.json").write_text(json.dumps(index))
                base = run / "cache/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots" / plan["revision"]
                base.mkdir(parents=True, exist_ok=True)
                (base / "model.safetensors.index.json").write_text(json.dumps(index))
                return
            snapshot = Path(command[command.index("--merge-provenance") + 1])
            report = test_arithmetic_serving.arithmetic_report(hashlib.sha256(snapshot.read_bytes()).hexdigest())
            report["base_integrity_receipt_sha256"] = plan["arithmetic_audit"]["inputs"]["base_integrity_review"][
                "sha256"
            ]
            if mode in ("mismatch", "dishonest_zero"):
                report["rows"][0]["bitwise_equal"] = False
            if mode == "mismatch":
                report.update(status="tensor_mismatch", arithmetic_verified=False)
            output = Path(command[command.index("--output") + 1])
            output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
            if mode == "mismatch":
                raise subprocess.CalledProcessError(1, command)
            if mode == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])

        def mapped(value):
            value = str(value)
            for prefix, folder in (
                ("/tmp/ledgerpay-export", "scratch"),
                ("/source", "source"),
                ("/inputs", "inputs"),
                ("/artifacts", "durable"),
            ):
                if value == prefix or value.startswith(prefix + "/"):
                    return self.root / folder / value[len(prefix) :].lstrip("/")
            return Path(value)

        with (
            patch("competition.ledgerpay.modal_export.Path", side_effect=mapped),
            patch("competition.ledgerpay.modal_export.build_bounded_command_runner", return_value=bounded),
            patch(
                "competition.ledgerpay.modal_export.subprocess.run",
                return_value=subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps({"passed": True, "global_step": 100})
                ),
            ),
            patch("competition.ledgerpay.modal_export.time.monotonic", side_effect=clock),
        ):
            if mode == "passed":
                result = make_export_worker(volume)(plan)
                self.assertTrue(result["arithmetic_verified"])
            else:
                with self.assertRaises(RuntimeError):
                    make_export_worker(volume)(plan)
        return plan, run, destination, calls, volume

    def test_audit_is_explicit_aligned_only_and_pins_both_small_inputs(self):
        legacy, _ = self.prepare()
        checker, receipt = self.inputs()
        self.assertNotIn("arithmetic_audit", legacy)
        with self.assertRaisesRegex(ValueError, "both reviewed"):
            export_plan(Path(legacy["bundle"]), "run", "source", "output", arithmetic_audit_checker=checker)
        with self.assertRaisesRegex(ValueError, "aligned"):
            export_plan(
                Path(legacy["bundle"]),
                "run",
                "source",
                "output",
                arithmetic_audit_checker=checker,
                base_integrity_review=receipt,
            )
        plan = self.plan()
        audit = plan["arithmetic_audit"]
        self.assertTrue(audit["required"])
        self.assertEqual(
            (1500, 900, 120),
            (
                audit["shared_merge_audit_seconds"],
                audit["maximum_audit_seconds"],
                audit["source_preflight_maximum_seconds"],
            ),
        )
        for record in audit["inputs"].values():
            self.assertEqual(hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest(), record["sha256"])
        self.assertFalse(audit["numerical_forward_equivalence_established"])

    def test_changed_checker_blocks_submission_before_sdk_import(self):
        plan = self.plan(billing=True)
        Path(plan["arithmetic_audit"]["inputs"]["checker"]["path"]).write_text("raise RuntimeError('changed')\n")
        with self.assertRaisesRegex(ValueError, "reviewed arithmetic checker"):
            submit(plan, plan["sha256"])

    def test_source_receipt_and_input_link_or_size_mismatches_fail_closed(self):
        checker, receipt = self.inputs()
        report = json.loads(receipt.read_text())
        report["checks"]["config.json"]["sha256_matches"] = False
        receipt.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            arithmetic_inputs(checker, receipt)
        checker.unlink()
        checker.symlink_to(receipt)
        with self.assertRaisesRegex(ValueError, "regular"):
            arithmetic_inputs(checker, receipt)
        checker.unlink()
        checker.write_bytes(b"x" * 131073)
        with self.assertRaisesRegex(ValueError, "small"):
            arithmetic_inputs(checker, receipt)

    def test_subprocess_budget_refusal_starts_nothing(self):
        runner = build_bounded_command_runner()
        with patch("competition.ledgerpay.modal_export.subprocess.Popen") as start:
            for timeout in (0, -1, 1501, float("nan")):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    runner(["never"], environment={}, log=Mock(), timeout=timeout)
        start.assert_not_called()

    def test_required_audit_reuses_base_cache_and_shares_remaining_budget(self):
        plan, run, destination, calls, volume = self.worker()
        self.assertEqual(3, len(calls))
        self.assertIn("--source-preflight", calls[0][0])
        self.assertEqual("halo", calls[1][0][0])
        self.assertEqual((120, 1320, 800), tuple(call[1]["timeout"] for call in calls))
        command = calls[2][0]
        self.assertEqual("800", command[command.index("--deadline-seconds") + 1])
        self.assertEqual(
            str(run / "cache/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots" / plan["revision"]),
            command[command.index("--base-dir") + 1],
        )
        self.assertEqual("1", calls[0][1]["environment"]["HF_HUB_OFFLINE"])
        self.assertEqual("1", calls[2][1]["environment"]["HF_HUB_OFFLINE"])
        provenance = json.loads((destination / "provenance.json").read_text())
        snapshot = json.loads((destination / "pre-arithmetic-provenance.json").read_text())
        self.assertEqual("structural_snapshot", snapshot["status"])
        self.assertFalse(snapshot["arithmetic_verified"])
        self.assertNotIn("arithmetic_audit", snapshot)
        self.assertTrue(provenance["arithmetic_verified"])
        self.assertFalse(provenance["arithmetic_audit"]["report"]["numerical_forward_equivalence_established"])
        for name in ("report", "structural_snapshot", "source_preflight"):
            audit = provenance["arithmetic_audit"]
            self.assertEqual(
                hashlib.sha256((destination / audit[name + "_file"]).read_bytes()).hexdigest(), audit[name + "_sha256"]
            )
        volume.commit.assert_called_once()

    def test_mismatch_timeout_false_zero_exit_and_storage_failure_never_release_weights(self):
        original = self.root
        for mode in ("mismatch", "timeout", "dishonest_zero", "storage"):
            with self.subTest(mode=mode):
                self.root = original / mode
                _, run, destination, _, _ = self.worker(mode)
                self.assertFalse(destination.exists())
                failure = destination.with_name(destination.name + "-failure-artifacts")
                self.assertEqual(
                    (run / "arithmetic-audit.json").read_bytes(), (failure / "arithmetic-audit.json").read_bytes()
                )
                self.assertFalse(
                    json.loads((failure / "arithmetic-failure-inventory.json").read_text())["arithmetic_verified"]
                )

    def test_exhausted_common_budget_never_starts_the_arithmetic_subprocess(self):
        _, _, destination, calls, _ = self.worker("budget", clock=(0, 100, 1501))
        self.assertEqual(2, len(calls))
        self.assertFalse(destination.exists())

    def test_timeout_kills_the_whole_owned_process_group(self):
        pid_file = self.root / "child.pid"
        code = (
            "import subprocess,sys,time; from pathlib import Path; "
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
            "Path(sys.argv[1]).write_text(str(child.pid)); time.sleep(30)"
        )
        with (self.root / "process.log").open("wb") as log, self.assertRaises(subprocess.TimeoutExpired):
            build_bounded_command_runner()(
                [sys.executable, "-c", code, str(pid_file)],
                environment=dict(os.environ),
                log=log,
                timeout=0.5,
            )
        state = Path(f"/proc/{int(pid_file.read_text())}/stat")
        self.assertTrue(not state.exists() or state.read_text().split()[2] == "Z")


if __name__ == "__main__":
    unittest.main()
