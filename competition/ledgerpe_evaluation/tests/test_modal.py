import copy
import hashlib
import io
import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from competition.ledgerpe_evaluation.modal import admission, build_plan, build_report_writer, main, make_worker, submit
from competition.ledgerpe_evaluation.runtime import MANIFEST_SHA256, STUDY_SHA256
from competition.ledgerpe_evaluation.tests.test_runtime import selection_fixture


def billing_fixture():
    return {
        "schema": 2,
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "applicable_compute_credit_remaining_usd": 140,
        "usage_limit_usd": 200,
        "cycle_usage_usd": 25,
        "net_spend_limit_usd": 0,
        "free_volume_storage_headroom_gib": 700,
    }, {"pending_usage_reserve_usd": 60}


class ModalTests(unittest.TestCase):
    def test_admission_preserves_freshness_zero_cash_and_full_reserve(self):
        record, proof = billing_fixture()
        admission(record, proof)
        cases = [
            {"verified_at_utc": (datetime.now(UTC) - timedelta(minutes=16)).isoformat()},
            {"verified_at_utc": (datetime.now(UTC) + timedelta(seconds=5)).isoformat()},
            {"net_spend_limit_usd": 1},
            {"net_spend_limit_usd": None},
            {"cycle_usage_usd": 161},
            {"free_volume_storage_headroom_gib": 127},
            {"applicable_compute_credit_remaining_usd": 39},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ValueError):
                admission({**record, **change}, proof)
        with self.assertRaises(ValueError):
            admission(record, {"pending_usage_reserve_usd": 59})

    def test_missing_final_selection_cannot_open_any_confirmation_fixture(self):
        with (
            patch(
                "competition.ledgerpe_evaluation.modal.verify_split_bundle", side_effect=AssertionError("TEST opened")
            ) as loader,
            patch("competition.ledgerpe_evaluation.modal.read_record") as metadata,
        ):
            with self.assertRaisesRegex(ValueError, "selection seal"):
                build_plan(
                    Path("/bundle"),
                    "unit",
                    "test",
                    "models",
                    "reports",
                    Path("/current"),
                    Path("/candidate"),
                    Path("/base"),
                    Path("/protocol"),
                    Path("/billing"),
                    "unit",
                )
            loader.assert_not_called()
            metadata.assert_not_called()

    def test_forged_final_selection_is_rejected_before_confirmation_loader(self):
        for mode in ("model", "manifest", "empty", "money"):
            receipt, _ = selection_fixture()
            receipt["current_export_provenance_sha256"] = (
                "225f223116f35e66620451e1dbf28897d0b5b4af6b024890c537d25c0b8e5b17"
            )
            if mode == "model":
                receipt["candidate_export_provenance_sha256"] = "9" * 64
            elif mode == "manifest":
                receipt["dev_manifest_sha256"] = "9" * 64
            elif mode == "empty":
                receipt = {}
            else:
                for row in receipt["metrics"].values():
                    row.update(required_cases=0, correct_required_settlements=0)
            records = {
                "evaluation_manifest.json": {"study_protocol_sha256": STUDY_SHA256},
                "current": {"plan": {"run_name": "current", "output_volume": "models"}},
                "candidate": {"plan": {"run_name": "candidate", "output_volume": "models"}},
                "protocol": {"candidate_count": 1, "candidate_id": "ledgerpe-contrastive-500-v2"},
                "selection": receipt,
            }
            hashes = {
                "evaluation_manifest.json": MANIFEST_SHA256,
                "current": "225f223116f35e66620451e1dbf28897d0b5b4af6b024890c537d25c0b8e5b17",
                "candidate": "d" * 64,
                "protocol": STUDY_SHA256,
            }
            with (
                self.subTest(mode=mode),
                patch(
                    "competition.ledgerpe_evaluation.modal.verify_split_bundle",
                    side_effect=AssertionError("TEST opened"),
                ) as loader,
                patch(
                    "competition.ledgerpe_evaluation.modal.read_record",
                    side_effect=lambda path, records=records: records[path.name],
                ),
                patch(
                    "competition.ledgerpe_evaluation.modal.file_sha",
                    side_effect=lambda path, hashes=hashes: hashes[path.name],
                ),
                patch("competition.ledgerpe_evaluation.modal.verify_aligned_candidate", return_value=500) as current,
                patch("competition.ledgerpe_evaluation.modal.verify_candidate", return_value=500) as candidate,
            ):
                with self.assertRaises(ValueError):
                    build_plan(
                        Path("/bundle"),
                        "unit",
                        "test",
                        "models",
                        "reports",
                        Path("/current"),
                        Path("/candidate"),
                        Path("/base"),
                        Path("/protocol"),
                        Path("/billing"),
                        "unit",
                        Path("/selection"),
                    )
                loader.assert_not_called()
                current.assert_called_once()
                candidate.assert_called_once()

    def test_unreviewed_or_mutated_plan_rejected_before_provider_import(self):
        plan = {
            "bundle": "/bundle",
            "run_name": "unit",
            "split": "dev",
            "model_volume": "source",
            "output_volume": "reports",
            "models": {name: {"review_file": "/review"} for name in ("current", "candidate")},
            "base_review_file": "/base",
            "protocol_file": "/protocol",
            "billing_file": "/billing",
            "workspace": "unit",
            "selection_file": None,
            "sha256": "a" * 64,
        }
        actual = copy.deepcopy(plan)
        actual["run_name"] = "changed"
        with (
            patch("competition.ledgerpe_evaluation.modal.build_plan", return_value=actual),
            self.assertRaises(ValueError),
        ):
            submit(plan, "a" * 64)

    def test_raw_failed_reports_are_verified_and_committed_without_complete_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            reports = run / "reports/current"
            reports.mkdir(parents=True)
            raw = b'{"unmodified_raw_response":"invalid JSON"}\n'
            (reports / "seed83001.json").write_bytes(raw)
            volume = Mock()
            result = build_report_writer()(
                run, root / "durable", volume, {"max_artifact_bytes": 1024**2}, False, "overlay", {}
            )
            target = root / "durable-failed"
            self.assertEqual((target / "current/seed83001.json").read_bytes(), raw)
            provenance = json.loads((target / "modal-provenance.json").read_text())
            self.assertFalse(provenance["complete"])
            self.assertFalse(result["runtime_complete"])
            self.assertEqual(provenance["files"]["current/seed83001.json"]["sha256"], hashlib.sha256(raw).hexdigest())
            volume.commit.assert_called_once()

    def test_report_commit_error_preserves_the_complete_verified_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run/reports").mkdir(parents=True)
            (root / "run/reports/summary.json").write_text('{"status":"complete"}')
            volume = Mock()
            volume.commit.side_effect = RuntimeError("offline storage failure")
            with self.assertRaisesRegex(RuntimeError, "storage failure"):
                build_report_writer()(
                    root / "run", root / "durable", volume, {"max_artifact_bytes": 1024**2}, True, "overlay", {}
                )
            self.assertTrue((root / "durable/summary.json").is_file())
            self.assertTrue((root / "durable/modal-provenance.json").is_file())
            self.assertTrue((root / "run/reports/summary.json").is_file())

    def test_private_writer_rejects_symlinks_weights_and_total_cap(self):
        for mode in ("symlink", "weights", "cap"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "run/reports").mkdir(parents=True)
                (root / "run/reports/summary.json").write_text("{}")
                if mode == "symlink":
                    (root / "run/reports/link.json").symlink_to(root / "run/reports/summary.json")
                if mode == "weights":
                    (root / "run/reports/model.safetensors").write_bytes(b"not a report")
                volume = Mock()
                with self.assertRaises(ValueError):
                    build_report_writer()(
                        root / "run",
                        root / "durable",
                        volume,
                        {"max_artifact_bytes": 1 if mode == "cap" else 1024**2},
                        False,
                        "overlay",
                        {},
                    )
                self.assertFalse((root / "durable-failed").exists())
                volume.commit.assert_not_called()

    def test_worker_rejects_mutated_plan_before_resources_or_runtime(self):
        volume = Mock()
        with patch("competition.ledgerpe_evaluation.modal.subprocess.run") as process:
            with self.assertRaisesRegex(ValueError, "unchanged reviewed plan"):
                make_worker(volume)({"sha256": "a" * 64})
            process.assert_not_called()
            volume.commit.assert_not_called()

    def test_dry_run_never_submits_or_constructs_worker(self):
        args = [
            "module",
            "--bundle",
            "/bundle",
            "--current-review",
            "/current",
            "--candidate-review",
            "/candidate",
            "--base-review",
            "/base",
            "--protocol",
            "/protocol",
            "--billing-evidence",
            "/billing",
            "--run-name",
            "unit",
            "--model-volume",
            "source",
            "--output-volume",
            "reports",
            "--workspace",
            "unit",
            "--split",
            "dev",
            "--dry-run",
        ]
        with (
            patch("sys.argv", args),
            patch("competition.ledgerpe_evaluation.modal.build_plan", return_value={"sha256": "a" * 64}),
            patch("competition.ledgerpe_evaluation.modal.submit") as remote,
            patch("competition.ledgerpe_evaluation.modal.make_worker") as worker,
            patch("sys.stdout", new_callable=io.StringIO) as output,
        ):
            self.assertEqual(main(), 0)
            self.assertTrue(json.loads(output.getvalue())["dry_run"])
            remote.assert_not_called()
            worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
