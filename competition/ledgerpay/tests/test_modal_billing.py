"""Synthetic-only offline provenance checks; no real account or billing evidence is created."""

import builtins
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from competition.ledgerpay import modal_billing
from competition.ledgerpay.modal_billing import (
    FREE_ALLOWANCE_BYTES,
    GIB,
    METHOD,
    PRICING_QUOTE,
    PRICING_URL,
    PROVENANCE_KEYS,
    RESERVATIONS,
    SCOPE,
    collect_account_snapshot,
    storage_ledger,
    validate_mixed_evidence,
)
from competition.ledgerpay.modal_smoke import BILLING_KEYS, billing_evidence, modal_plan


class ModalBillingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="synthetic-billing-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
        self.workspace = "synthetic-unit-test-workspace"
        self.path = self.root / "synthetic-billing.json"
        self.collector = Path(modal_billing.__file__).read_bytes()
        self.pricing = ("SYNTHETIC UNIT TEST DOCUMENT ONLY.\n" + PRICING_QUOTE + "\n").encode()
        self.record = {
            "schema": 2,
            "verification_method": METHOD,
            "workspace": self.workspace,
            "verified_at_utc": self.now.isoformat(),
            "token_workspace_verified": True,
            "compute_credit_active": True,
            "compute_credit_applicable": True,
            "applicable_compute_credit_remaining_usd": 200,
            "applicable_compute_credit_expires_at_utc": None,
            "net_spend_limit_usd": 0,
            "net_spend_limit_explicitly_set": True,
            "usage_limit_usd": 200,
            "cycle_usage_usd": 6.7420156,
            "free_volume_storage_headroom_gib": 900,
            "storage_overage_usd": 0,
            "artifact_cleanup_planned_within_hours": 24,
            "provenance_file": "synthetic-receipt.json",
            "provenance_sha256": "0" * 64,
        }
        self.snapshot = {
            "schema": 1,
            "purpose": "read_only_account_readiness",
            "collector_sha256": hashlib.sha256(self.collector).hexdigest(),
            "workspace": self.workspace,
            "expected_workspace": self.workspace,
            "workspace_matches_expected": True,
            "checked_at_utc": self.now.isoformat(),
            "billing_summary": {
                "start": (self.now - timedelta(days=1)).isoformat(),
                "end": (self.now + timedelta(days=30)).isoformat(),
                "billed_cost": "0",
                "metered_cost": "6.7420156",
                "metered_cost_breakdown": {"Volumes": "0"},
            },
            "environment_count": 1,
            "volume_count": 5,
            "volumes": [
                {
                    "environment": "synthetic-env",
                    "name": f"synthetic-volume-{index}",
                    "id": f"vo-synthetic-{index}",
                    "entries": [
                        {"path": "/synthetic-data", "type": 1, "size": (index + 1) * GIB},
                        {"path": "/synthetic-directory", "type": 2, "size": 0},
                    ],
                }
                for index in range(5)
            ],
            "all_environments_listed": True,
            "all_volume_entries_listed": True,
            "jobs_started": False,
            "spend_limit_api_checked": False,
            "credit_expiry_checked": False,
        }
        self.ledger = storage_ledger(self.snapshot, dict(RESERVATIONS))
        self.receipt = {
            "schema": 1,
            "method": METHOD,
            "workspace": self.workspace,
            "observed_at_utc": self.now.isoformat(),
            "snapshot": {},
            "collector": {},
            "ledger": {},
            "pricing": {
                "url": PRICING_URL,
                "retrieved_at_utc": (self.now - timedelta(days=1)).isoformat(),
                "document": {},
            },
            "participant_confirmations": {
                name: {
                    "value_usd": value,
                    "reference": f"synthetic-unit-test-reference:{name}",
                    "confirmed_at_utc": None,
                }
                for name, value in (
                    ("explicit_net_spend_limit_usd", 0),
                    ("usage_limit_usd", 200),
                    ("initial_applicable_compute_credit_usd", 230),
                )
            },
            "pending_usage_reserve_usd": 10,
            "credit_accounting_period_start_utc": self.snapshot["billing_summary"]["start"],
            "billing_fields_sha256": "",
        }
        self.seal()

    def _write(self, name, raw):
        (self.root / name).write_bytes(raw)
        return {"file": name, "sha256": hashlib.sha256(raw).hexdigest()}

    def seal(self):
        self.receipt["snapshot"] = self._write(
            "synthetic-snapshot.json", json.dumps(self.snapshot, sort_keys=True).encode()
        )
        self.receipt["collector"] = self._write("synthetic-collector.py", self.collector)
        self.receipt["ledger"] = self._write("synthetic-ledger.json", json.dumps(self.ledger, sort_keys=True).encode())
        self.receipt["pricing"]["document"] = self._write("synthetic-pricing.txt", self.pricing)
        self.receipt["billing_fields_sha256"] = hashlib.sha256(
            json.dumps(
                {key: value for key, value in self.record.items() if key not in PROVENANCE_KEYS},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        self._write_receipt()

    def _write_receipt(self):
        reference = self._write("synthetic-receipt.json", json.dumps(self.receipt, sort_keys=True).encode())
        self.record["provenance_sha256"] = reference["sha256"]
        self.path.write_text(json.dumps(self.record))

    def test_mixed_record_uses_fresh_api_time_without_inventing_confirmation_times(self):
        self.assertEqual(BILLING_KEYS | PROVENANCE_KEYS, set(self.record))
        before = deepcopy(self.record)
        with patch("builtins.__import__", wraps=builtins.__import__) as imports:
            self.assertEqual(before, billing_evidence(self.path, self.workspace, self.now))
        self.assertFalse(any(call.args[0].split(".")[0] == "modal" for call in imports.call_args_list))
        self.assertIsNone(validate_mixed_evidence(self.record, self.path, self.workspace))
        self.assertEqual(5, len(self.ledger["volumes"]))
        self.assertEqual(15 * GIB, self.ledger["observed_bytes_upper_bound"])
        self.assertEqual(939 * GIB, self.ledger["conservative_headroom_bytes"])
        self.assertEqual(1024 * GIB, FREE_ALLOWANCE_BYTES)
        self.assertEqual(70 * GIB, sum(self.ledger["reservations"].values()))
        self.assertEqual(
            {"pending_training": 2 * GIB, "next_merge": 64 * GIB, "development": 2 * GIB, "final": 2 * GIB},
            self.ledger["reservations"],
        )
        self.assertTrue(
            all(item["confirmed_at_utc"] is None for item in self.receipt["participant_confirmations"].values())
        )
        self.assertIsNone(self.record["applicable_compute_credit_expires_at_utc"])
        self.assertFalse(self.snapshot["spend_limit_api_checked"])
        self.assertFalse(self.snapshot["credit_expiry_checked"])

    def test_original_manual_schema1_stays_supported_and_does_not_require_provenance(self):
        manual = {key: value for key, value in self.record.items() if key not in PROVENANCE_KEYS}
        manual.update(schema=1, verification_method="manual_modal_usage_and_billing")
        self.path.write_text(json.dumps(manual))
        self.assertEqual(manual, billing_evidence(self.path, self.workspace, self.now))
        for schema, method in ((1, METHOD), (2, "manual_modal_usage_and_billing"), (True, METHOD)):
            broken = {**self.record, "schema": schema, "verification_method": method}
            self.path.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                billing_evidence(self.path, self.workspace, self.now)

    def _declining_mixed_credit(self):
        self.record.update(applicable_compute_credit_remaining_usd=160, cycle_usage_usd=10)
        self.snapshot["billing_summary"]["metered_cost"] = "10"
        self.receipt["pending_usage_reserve_usd"] = 50
        self.seal()

    def test_whole_cycle_cap_uses_initial_grant_while_remaining_credit_deducts_usage_and_reserves(self):
        self._declining_mixed_credit()
        self.assertEqual(
            160, billing_evidence(self.path, self.workspace, self.now)["applicable_compute_credit_remaining_usd"]
        )
        self.assertEqual(200, self.record["usage_limit_usd"])
        # A manually confirmed remaining balance retains the original conservative cap comparison.
        manual = {key: value for key, value in self.record.items() if key not in PROVENANCE_KEYS}
        manual.update(schema=1, verification_method="manual_modal_usage_and_billing")
        self.path.write_text(json.dumps(manual))
        with self.assertRaises(ValueError):
            billing_evidence(self.path, self.workspace, self.now)
        manual["usage_limit_usd"] = 160
        self.path.write_text(json.dumps(manual))
        self.assertEqual(manual, billing_evidence(self.path, self.workspace, self.now))

    def test_mixed_cap_cannot_exceed_initial_grant_or_inflate_current_credit_lower_bound(self):
        for mutation in ("cap", "credit"):
            with self.subTest(mutation=mutation):
                self._declining_mixed_credit()
                if mutation == "cap":
                    self.record["usage_limit_usd"] = 231
                    self.receipt["participant_confirmations"]["usage_limit_usd"]["value_usd"] = 231
                else:
                    self.record["usage_limit_usd"] = 200
                    self.receipt["participant_confirmations"]["usage_limit_usd"]["value_usd"] = 200
                    self.record["applicable_compute_credit_remaining_usd"] = 171
                self.seal()
                with self.assertRaisesRegex(
                    ValueError, "initial credit grant" if mutation == "cap" else "Credit lower bound"
                ):
                    billing_evidence(self.path, self.workspace, self.now)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Requires genuine Arrow fixtures for the training plan")
    def test_planned500_reserve_fits_both_verified_remaining_balances(self):
        from competition.ledgerpay.tests.test_training_preflight import (
            _aligned_bundle,  # noqa: PLC0415 -- optional real Arrow fixture.
        )

        self._declining_mixed_credit()
        bundle = _aligned_bundle(self.root / "aligned-inputs")
        with patch("competition.ledgerpay.modal_smoke.datetime", wraps=datetime) as clock:
            clock.now.return_value = self.now
            plan = modal_plan(
                bundle,
                "synthetic500",
                "synthetic-volume",
                billing_file=self.path,
                workspace=self.workspace,
                steps=500,
                method="sft-aligned",
            )
            self.assertEqual(20, plan["smoke_credit_reserve_usd"])
            for credit, cycle in ((19, 10), (160, 185)):
                self.record.update(applicable_compute_credit_remaining_usd=credit, cycle_usage_usd=cycle)
                self.seal()
                # Both remain valid mixed evidence with the generic $10 minimum.
                self.assertEqual(self.record, billing_evidence(self.path, self.workspace, self.now))
                with self.subTest(credit=credit, cycle=cycle), self.assertRaisesRegex(ValueError, "training reserve"):
                    modal_plan(
                        bundle,
                        "synthetic500",
                        "synthetic-volume",
                        billing_file=self.path,
                        workspace=self.workspace,
                        steps=500,
                        method="sft-aligned",
                    )

    def test_hash_tampering_missing_files_and_unsafe_references_fail_closed(self):
        for index, mutation in enumerate(
            (
                "tamper",
                "missing",
                "missing_receipt",
                "symlink",
                "traversal",
                "absolute",
                "receipt_symlink",
                "common_fields",
            )
        ):
            with self.subTest(mutation=mutation):
                if index:
                    self.setUp()
                snapshot = self.root / "synthetic-snapshot.json"
                if mutation == "tamper":
                    snapshot.write_bytes(b"altered synthetic snapshot")
                elif mutation == "missing":
                    snapshot.unlink()
                elif mutation == "missing_receipt":
                    (self.root / "synthetic-receipt.json").unlink()
                elif mutation == "symlink":
                    snapshot.unlink()
                    snapshot.symlink_to(self.root / "synthetic-pricing.txt")
                elif mutation in ("traversal", "absolute"):
                    self.receipt["snapshot"]["file"] = (
                        "../synthetic-snapshot.json" if mutation == "traversal" else str(snapshot)
                    )
                    self._write_receipt()
                elif mutation == "receipt_symlink":
                    receipt = self.root / "synthetic-receipt.json"
                    receipt.unlink()
                    receipt.symlink_to(snapshot)
                else:
                    self.record["usage_limit_usd"] = 199
                    self.path.write_text(json.dumps(self.record))
                with self.assertRaises(ValueError):
                    billing_evidence(self.path, self.workspace, self.now)

    def test_shared_numeric_workspace_and_freshness_guards_are_not_relaxed(self):
        changes = (
            {"verified_at_utc": (self.now - timedelta(hours=2)).isoformat()},
            {"verified_at_utc": (self.now + timedelta(seconds=1)).isoformat()},
            {"verified_at_utc": self.now.replace(tzinfo=None).isoformat()},
            {"workspace": "different-synthetic-workspace"},
            {"net_spend_limit_usd": 1},
            {"net_spend_limit_explicitly_set": False},
            {"token_workspace_verified": False},
            {"compute_credit_active": False},
            {"compute_credit_applicable": False},
            {"usage_limit_usd": 201},
            {"applicable_compute_credit_remaining_usd": 9},
            {"cycle_usage_usd": 195},
            {"storage_overage_usd": 0.01},
            {"free_volume_storage_headroom_gib": 1},
            {"artifact_cleanup_planned_within_hours": 25},
            {"applicable_compute_credit_remaining_usd": float("nan")},
            {"usage_limit_usd": True},
            {"applicable_compute_credit_expires_at_utc": (self.now + timedelta(minutes=1)).isoformat()},
        )
        original = deepcopy(self.record)
        for change in changes:
            with self.subTest(change=change):
                self.record = {**original, **change}
                self.seal()
                with self.assertRaises(ValueError):
                    billing_evidence(self.path, self.workspace, self.now)

    def test_api_workspace_usage_billing_and_limit_claims_remain_separate(self):
        mutations = (
            "workspace",
            "expected_workspace",
            "workspace_matches_expected",
            "jobs_started",
            "spend_limit_api_checked",
            "credit_expiry_checked",
            "api_time",
            "billed",
            "volume_charge",
            "cycle_usage",
            "credit_lower_bound",
            "pending_reserve",
            "collector_hash",
            "collector_program",
            "summary_period",
            "accounting_period",
        )
        for index, mutation in enumerate(mutations):
            with self.subTest(mutation=mutation):
                if index:
                    self.setUp()
                if mutation in ("workspace", "expected_workspace"):
                    self.snapshot[mutation] = "other-synthetic-workspace"
                elif mutation == "workspace_matches_expected":
                    self.snapshot[mutation] = False
                elif mutation in ("jobs_started", "spend_limit_api_checked", "credit_expiry_checked"):
                    self.snapshot[mutation] = True
                elif mutation == "api_time":
                    self.snapshot["checked_at_utc"] = (self.now - timedelta(minutes=1)).isoformat()
                elif mutation == "billed":
                    self.snapshot["billing_summary"]["billed_cost"] = "0.01"
                elif mutation == "volume_charge":
                    self.snapshot["billing_summary"]["metered_cost_breakdown"]["Volumes"] = "0.01"
                elif mutation == "cycle_usage":
                    self.record["cycle_usage_usd"] = 6
                elif mutation == "credit_lower_bound":
                    self.record["applicable_compute_credit_remaining_usd"] = 214
                elif mutation == "pending_reserve":
                    self.receipt["pending_usage_reserve_usd"] = 9
                elif mutation == "collector_hash":
                    self.snapshot["collector_sha256"] = "f" * 64
                elif mutation == "collector_program":
                    self.collector += b"\n# Replaced collector program; all source receipts resealed.\n"
                    self.snapshot["collector_sha256"] = hashlib.sha256(self.collector).hexdigest()
                elif mutation == "accounting_period":
                    self.receipt["credit_accounting_period_start_utc"] = (self.now - timedelta(days=2)).isoformat()
                else:
                    self.snapshot["billing_summary"]["end"] = self.now.isoformat()
                self.seal()
                with self.assertRaises(ValueError):
                    billing_evidence(self.path, self.workspace, self.now)

    def test_participant_values_references_and_confirmation_dates_are_preserved(self):
        for index, mutation in enumerate(
            (
                "net_value",
                "usage_value",
                "grant",
                "reference",
                "future_date",
                "outside_period",
                "invalid_date",
                "missing_confirmation",
            )
        ):
            with self.subTest(mutation=mutation):
                if index:
                    self.setUp()
                confirmations = self.receipt["participant_confirmations"]
                if mutation == "net_value":
                    confirmations["explicit_net_spend_limit_usd"]["value_usd"] = 1
                elif mutation == "usage_value":
                    confirmations["usage_limit_usd"]["value_usd"] = 199
                elif mutation == "grant":
                    confirmations["initial_applicable_compute_credit_usd"]["value_usd"] = 210
                elif mutation == "reference":
                    confirmations["usage_limit_usd"]["reference"] = ""
                elif mutation == "future_date":
                    confirmations["usage_limit_usd"]["confirmed_at_utc"] = (
                        self.now + timedelta(seconds=1)
                    ).isoformat()
                elif mutation == "outside_period":
                    confirmations["initial_applicable_compute_credit_usd"]["confirmed_at_utc"] = (
                        self.now - timedelta(days=2)
                    ).isoformat()
                elif mutation == "invalid_date":
                    confirmations["usage_limit_usd"]["confirmed_at_utc"] = "not-a-date"
                else:
                    del confirmations["usage_limit_usd"]
                self.seal()
                with self.assertRaises(ValueError):
                    billing_evidence(self.path, self.workspace, self.now)
        self.setUp()
        old = (self.now - timedelta(days=3)).isoformat()
        self.receipt["participant_confirmations"]["usage_limit_usd"]["confirmed_at_utc"] = old
        self.seal()
        billing_evidence(self.path, self.workspace, self.now)
        self.assertEqual(old, self.receipt["participant_confirmations"]["usage_limit_usd"]["confirmed_at_utc"])

    def test_storage_accounts_for_all_volumes_and_cannot_reduce_reservations(self):
        for index, mutation in enumerate(
            (
                "environment_listing",
                "volume_listing",
                "missing_volume",
                "duplicate_volume",
                "unknown_type",
                "bad_size",
                "duplicate_path",
                "reservation",
                "over_allowance",
                "headroom",
                "ledger",
            )
        ):
            with self.subTest(mutation=mutation):
                if index:
                    self.setUp()
                if mutation == "environment_listing":
                    self.snapshot["all_environments_listed"] = False
                elif mutation == "volume_listing":
                    self.snapshot["all_volume_entries_listed"] = False
                elif mutation == "missing_volume":
                    self.snapshot["volumes"].pop()
                elif mutation == "duplicate_volume":
                    self.snapshot["volumes"][1] = deepcopy(self.snapshot["volumes"][0])
                elif mutation == "unknown_type":
                    self.snapshot["volumes"][0]["entries"][0]["type"] = 99
                elif mutation == "bad_size":
                    self.snapshot["volumes"][0]["entries"][0]["size"] = True
                elif mutation == "duplicate_path":
                    self.snapshot["volumes"][0]["entries"].append(deepcopy(self.snapshot["volumes"][0]["entries"][0]))
                elif mutation == "reservation":
                    self.ledger["reservations"]["next_merge"] -= 1
                elif mutation == "over_allowance":
                    self.snapshot["volumes"][0]["entries"][0]["size"] = FREE_ALLOWANCE_BYTES
                elif mutation == "headroom":
                    self.record["free_volume_storage_headroom_gib"] = 940
                else:
                    self.ledger["observed_bytes_upper_bound"] -= 1
                self.seal()
                with self.assertRaises(ValueError):
                    billing_evidence(self.path, self.workspace, self.now)
        for key in dict(RESERVATIONS):
            values = dict(RESERVATIONS)
            values[key] -= 1
            with self.assertRaises(ValueError):
                storage_ledger(self.snapshot, values)

    def test_pricing_document_and_observation_period_must_bind_the_declared_allowance(self):
        for index, mutation in enumerate(("quote", "url", "future_pricing", "pricing_hash")):
            with self.subTest(mutation=mutation):
                if index:
                    self.setUp()
                if mutation == "quote":
                    self.pricing = b"SYNTHETIC UNIT TEST DOCUMENT WITHOUT ALLOWANCE QUOTE"
                elif mutation == "url":
                    self.receipt["pricing"]["url"] = "https://synthetic.invalid/pricing"
                elif mutation == "future_pricing":
                    self.receipt["pricing"]["retrieved_at_utc"] = (self.now + timedelta(seconds=1)).isoformat()
                self.seal()
                if mutation == "pricing_hash":
                    (self.root / "synthetic-pricing.txt").write_bytes(b"changed quote")
                with self.assertRaises(ValueError):
                    billing_evidence(self.path, self.workspace, self.now)

    def test_legacy_export_plan_binds_mixed_validator_source_without_loading_final_benchmark(self):
        source = Path(sys.modules[validate_mixed_evidence.__module__].__file__).with_name("modal_export.py")
        spec = importlib.util.spec_from_file_location("synthetic_billing_export_plan", source)
        module = importlib.util.module_from_spec(spec)
        serving = ModuleType("competition.ledgerpay.serve_evaluate")
        serving.build_aligned_training_validator = Mock(
            side_effect=AssertionError("Legacy plan cannot use aligned or final data")
        )
        serving.build_arithmetic_report_validator = Mock(
            side_effect=AssertionError("Legacy plan cannot use aligned arithmetic auditing")
        )
        with patch.dict(sys.modules, {"competition.ledgerpay.serve_evaluate": serving}):
            spec.loader.exec_module(module)
        bundle = self.root / "synthetic-export-helpers"
        for relative in module.HELPERS:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source.parent / Path(relative).name, target)
        for schema in (1, 2):
            record = deepcopy(self.record)
            if schema == 1:
                record = {key: value for key, value in record.items() if key not in PROVENANCE_KEYS}
                record.update(schema=1, verification_method="manual_modal_usage_and_billing")
            with patch.object(module, "billing_evidence", return_value=record):
                plan = module.export_plan(
                    bundle,
                    f"synthetic-export-{schema}",
                    "synthetic-source-volume",
                    "synthetic-output-volume",
                    self.path,
                    self.workspace,
                )
            if schema == 2:
                self.assertEqual(SCOPE, plan["billing_verification_scope"])
                self.assertEqual(
                    hashlib.sha256(source.with_name("modal_billing.py").read_bytes()).hexdigest(),
                    plan["billing_provenance_source_sha256"],
                )
            else:
                self.assertEqual(
                    "manual evidence; provider billing not API-verified", plan["billing_verification_scope"]
                )
                self.assertNotIn("billing_provenance_source_sha256", plan)
            unhashed = {key: value for key, value in plan.items() if key != "sha256"}
            self.assertEqual(
                hashlib.sha256(json.dumps(unhashed, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                plan["sha256"],
            )
            self.assertFalse(plan["export_ready"])
        serving.build_aligned_training_validator.assert_not_called()
        serving.build_arithmetic_report_validator.assert_not_called()


@dataclass
class SyntheticBillingSummary:
    start: str
    end: str
    billed_cost: str = "0"
    metered_cost: str = "6.7420156"
    metered_cost_breakdown: dict = None


class ModalCollectorTests(unittest.TestCase):
    def sdk(self, count=5, entries=1):
        modal = ModuleType("modal")
        environments = ModuleType("modal.environments")
        workspace = Mock(name="synthetic-workspace-object")
        workspace.name = "synthetic-unit-test-workspace"
        workspace.billing.summary.return_value = SyntheticBillingSummary(
            "2026-12-01T00:00:00+00:00", "2027-01-01T00:00:00+00:00", metered_cost_breakdown={"Volumes": "0"}
        )
        modal.Workspace = SimpleNamespace(from_context=Mock(return_value=workspace))
        volumes = []
        for index in range(count):
            volume = Mock()
            volume.name = f"synthetic-volume-{index}"
            volume.object_id = f"vo-synthetic-{index}"
            volume.iterdir.return_value = [
                SimpleNamespace(path=f"/synthetic-{item}", type=1, size=100) for item in range(entries)
            ]
            volumes.append(volume)
        modal.Volume = SimpleNamespace(objects=SimpleNamespace(list=Mock(return_value=volumes)))
        modal.__version__ = "synthetic-unit-test-sdk"
        environments.Environment = SimpleNamespace(
            objects=SimpleNamespace(list=Mock(return_value=[SimpleNamespace(name="synthetic-env")]))
        )
        return modal, environments, workspace, volumes

    def test_explicit_collector_reads_only_mocked_metadata_and_keeps_limit_claims_false(self):
        modal, environments, workspace, volumes = self.sdk()
        with patch.dict(sys.modules, {"modal": modal, "modal.environments": environments}):
            result = collect_account_snapshot("synthetic-unit-test-workspace")
        workspace.hydrate.assert_called_once()
        self.assertEqual(5, result["volume_count"])
        self.assertTrue(result["all_volume_entries_listed"])
        self.assertFalse(result["jobs_started"])
        self.assertFalse(result["spend_limit_api_checked"])
        self.assertFalse(result["credit_expiry_checked"])
        modal.Volume.objects.list.assert_called_once_with(environment_name="synthetic-env", max_objects=101)
        for volume in volumes:
            volume.iterdir.assert_called_once_with("/", recursive=True)
            self.assertEqual(["iterdir"], [call[0] for call in volume.method_calls])

    def test_collector_stops_on_workspace_mismatch_and_bounded_listing_overflow(self):
        for mutation in ("workspace", "environments", "volumes", "entries"):
            with self.subTest(mutation=mutation):
                modal, environments, workspace, _ = self.sdk(
                    count=101 if mutation == "volumes" else 1, entries=5001 if mutation == "entries" else 1
                )
                if mutation == "environments":
                    environments.Environment.objects.list.return_value = [
                        SimpleNamespace(name=f"synthetic-env-{index}") for index in range(101)
                    ]
                with (
                    patch.dict(sys.modules, {"modal": modal, "modal.environments": environments}),
                    self.assertRaises(ValueError),
                ):
                    collect_account_snapshot(
                        "different-synthetic-workspace" if mutation == "workspace" else workspace.name
                    )
                if mutation == "workspace":
                    modal.Volume.objects.list.assert_not_called()
                    workspace.billing.summary.assert_not_called()


if __name__ == "__main__":
    unittest.main()
