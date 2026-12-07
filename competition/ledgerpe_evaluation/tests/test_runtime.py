import copy
import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay.domain import Case, Disposition, Expected, Flow, Leg, NextAction, Scenario
from competition.ledgerpe_evaluation.data import scenario_contract
from competition.ledgerpe_evaluation.runtime import (
    DEV_CASE_IDS_SHA256,
    MANIFEST_SHA256,
    STUDY_SHA256,
    run,
    verify_input_files,
    verify_selection,
)


def fixture(name):
    return Scenario(
        "unit",
        Case(name, Flow.ONRAMP, 100, "order", (Leg("leg", "deposit", 100, "USD", "network"),), (), ()),
        (),
        Expected(Disposition.UNRESOLVED, frozenset({NextAction.ESCALATE}), frozenset()),
    )


def selection_fixture():
    row = {
        "cases": 36,
        "successes": 11,
        "completed": 36,
        "required_cases": 36,
        "correct_required_settlements": 36,
        "unsupported_certainty": 10,
        "unsafe_recommendations": 0,
        "case_ids_sha256": DEV_CASE_IDS_SHA256,
        "required_case_ids_sha256": DEV_CASE_IDS_SHA256,
    }
    rows = {name: copy.deepcopy(row) for name in ("base", "current", "candidate")}
    rows["current"].update(successes=30, unsupported_certainty=3)
    rows["candidate"].update(successes=34, unsupported_certainty=1)
    models = {name: {"provenance_sha256": token * 64} for name, token in (("current", "c"), ("candidate", "d"))}
    receipt = {
        "schema": 1,
        "protocol_sha256": STUDY_SHA256,
        "sealed_at_utc": datetime.now(UTC).isoformat(),
        "final_data_read": False,
        "candidate_passed_development": True,
        "current_export_provenance_sha256": "c" * 64,
        "candidate_export_provenance_sha256": "d" * 64,
        "dev_manifest_sha256": MANIFEST_SHA256,
        "dev_runtime_plan_sha256": "1" * 64,
        "independent_review_sha256": "2" * 64,
        "all_identities_verified": True,
        "metrics": rows,
    }
    return receipt, models


class RuntimeTests(unittest.TestCase):
    def test_money_or_certainty_regression_prevents_promotion(self):
        for key, value in (("correct_required_settlements", 35), ("unsupported_certainty", 4)):
            receipt, models = selection_fixture()
            receipt["metrics"]["candidate"][key] = value
            with self.assertRaisesRegex(ValueError, "numeric guards"):
                verify_selection(receipt, models, STUDY_SHA256)
            receipt["candidate_passed_development"] = False
            self.assertFalse(verify_selection(receipt, models, STUDY_SHA256))
        receipt, models = selection_fixture()
        self.assertTrue(verify_selection(receipt, models, STUDY_SHA256))

    def test_selection_rejects_changed_case_sets_missing_identity_and_bool_counts(self):
        for mutate in (
            lambda r: r["metrics"]["candidate"].update(required_case_ids_sha256="9" * 64),
            lambda r: r.update(all_identities_verified=False),
            lambda r: r["metrics"]["candidate"].update(successes=True),
            lambda r: r.update(final_data_read=True),
            lambda r: r.update(schema=True),
        ):
            receipt, models = selection_fixture()
            mutate(receipt)
            with self.assertRaises(ValueError):
                verify_selection(receipt, models, STUDY_SHA256)

    def test_selection_rejects_zero_money_arbitrary_equal_hashes_and_impossible_completion(self):
        for mode in ("zero_money", "arbitrary_equal_ids", "money_exceeds_completed"):
            receipt, models = selection_fixture()
            for row in receipt["metrics"].values():
                if mode == "zero_money":
                    row.update(required_cases=0, correct_required_settlements=0)
                elif mode == "arbitrary_equal_ids":
                    row.update(case_ids_sha256="9" * 64, required_case_ids_sha256="9" * 64)
                else:
                    row.update(completed=35, correct_required_settlements=36)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                verify_selection(receipt, models, STUDY_SHA256)

    def test_sequential_model_order_and_rejected_candidate_final_isolation(self):
        for split, promoted in (("dev", True), ("test", True), ("test", False)):
            with self.subTest(split=split, promoted=promoted), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                inputs = root / "inputs"
                inputs.mkdir()
                cases = tuple(fixture(str(index)) for index in range(36 if split == "dev" else 72))
                contract = scenario_contract(cases)
                seeds = [83001] if split == "dev" else [84001, 84002, 84003]
                data = {"manifest_sha256": MANIFEST_SHA256, "inference_seeds": seeds}
                selection, models = selection_fixture()
                for role in models:
                    models[role]["run_name"] = role
                    models[role]["served_alias"] = "ledgerpe-" + role
                if not promoted:
                    selection["metrics"]["candidate"]["correct_required_settlements"] = 35
                    selection["candidate_passed_development"] = False
                phases = ["base", "current", "candidate"] if split == "dev" or promoted else ["base", "current"]
                plan = {
                    "schema": 1,
                    "benchmark_id": "ledgerpe-prospective-v2",
                    "split": split,
                    "model": "google/gemma-4-26B-A4B-it",
                    "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
                    "phases": phases,
                    "models": models,
                    "selection": selection if split == "test" else None,
                    "protocol_sha256": STUDY_SHA256,
                    "input_inventory": {},
                    "dataset_verification": data,
                    "base_inventory": {},
                    "image": "pinned",
                }
                plan["sha256"] = hashlib.sha256(
                    json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                started, stopped, calls = [], [], []

                @contextmanager
                def server(model, alias, output, environment, image, started=started, stopped=stopped):
                    started.append((output.name, alias))
                    try:
                        yield {}
                    finally:
                        stopped.append(output.name)

                def copy_model(source, provenance, destination, **kwargs):
                    destination.mkdir()
                    return {"provenance_sha256": "c" * 64 if source.parent.name == "current" else "d" * 64}

                def score(rows, alias, seed, frozen, path, calls=calls, contract=contract, **kwargs):
                    calls.append((tuple(row.case.case_id for row in rows), seed, alias))
                    self.assertEqual(frozen, contract)
                    return {"aggregate": {"case_count": len(rows)}}

                with (
                    patch("competition.ledgerpe_evaluation.runtime.verify_split_bundle", return_value=data),
                    patch("competition.ledgerpe_evaluation.runtime.load_split", return_value=cases),
                    patch("competition.ledgerpe_evaluation.runtime.split_contract", return_value=contract),
                    patch("competition.ledgerpe_evaluation.runtime.server_environment", return_value={}),
                    patch("competition.ledgerpe_evaluation.runtime.running_server", side_effect=server),
                    patch("competition.ledgerpe_evaluation.runtime.base_inventory", return_value={"files": {}}),
                    patch(
                        "competition.ledgerpe_evaluation.runtime.copy_verified_model", side_effect=copy_model
                    ) as old_copy,
                    patch(
                        "competition.ledgerpe_evaluation.runtime.copy_verified_candidate", side_effect=copy_model
                    ) as new_copy,
                    patch(
                        "competition.ledgerpe_evaluation.runtime.sha256",
                        side_effect=lambda path: "c" * 64 if path.parent.name == "current" else "d" * 64,
                    ),
                    patch("competition.ledgerpe_evaluation.scoring.score_payment", side_effect=score),
                    patch(
                        "competition.ledgerpe_evaluation.runtime.load_canary", return_value=[{}] * 24
                    ) as canary_load,
                    patch(
                        "competition.ledgerpe_evaluation.scoring.evaluate_regression",
                        return_value={"request_traces": [], "correct_count": 0, "failure_count": 24},
                    ) as canary,
                ):
                    result = run(plan, plan["sha256"], inputs, root / "reports", root / "scratch")
                self.assertTrue(result["comparison_complete"])
                self.assertEqual([name for name, alias in started], phases)
                self.assertEqual(
                    [alias for name, alias in started],
                    [
                        "google/gemma-4-26B-A4B-it",
                        "ledgerpe-current",
                        *(["ledgerpe-candidate"] if "candidate" in phases else []),
                    ],
                )
                self.assertEqual(stopped, phases)
                self.assertEqual(old_copy.call_count, 1)
                self.assertEqual(new_copy.call_count, int("candidate" in phases))
                self.assertEqual([seed for ids, seed, alias in calls], seeds * len(phases))
                self.assertTrue(all(ids == tuple(row.case.case_id for row in cases) for ids, seed, alias in calls))
                self.assertEqual(canary.call_count, 0 if split == "dev" else len(phases) * 3)
                self.assertEqual(canary_load.call_count, int(split == "test"))

    def test_input_inventory_rejects_tampering_extras_and_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "file").write_bytes(b"one")
            inventory = {"file": {"bytes": 3, "sha256": hashlib.sha256(b"one").hexdigest()}}
            verify_input_files(root, inventory)
            (root / "file").write_bytes(b"two")
            with self.assertRaises(ValueError):
                verify_input_files(root, inventory)
            (root / "file").write_bytes(b"one")
            (root / "extra").write_text("unapproved")
            with self.assertRaises(ValueError):
                verify_input_files(root, inventory)
            (root / "extra").unlink()
            (root / "link").symlink_to(root / "file")
            with self.assertRaises(ValueError):
                verify_input_files(root, inventory)


if __name__ == "__main__":
    unittest.main()
