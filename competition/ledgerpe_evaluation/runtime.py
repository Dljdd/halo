"""Evaluate sealed prospective cases on sequential, identity-checked local models."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.serve_evaluate import (
    base_inventory,
    bounded_runtime,
    copy_verified_model,
    running_server,
    server_environment,
)
from competition.ledgerpay.training_review_v2 import copy_verified_candidate
from competition.ledgerpe_evaluation.data import load_canary, load_split, split_contract, verify_split_bundle
from competition.ledgerpe_evaluation.scoring import score_endpoint, write_report

STUDY_SHA256 = "7dcaf9c8dc0f5eea7650d468c9271ac2c0372aa559bf9f733ea46b56476e6497"
MANIFEST_SHA256 = "1ad64577162ad94d048da594ebcd0e5b60de2fdad191f80f01bf224b6aa8a667"
DEV_CASE_IDS_SHA256 = "b3d178d9ff4fff6f1ff92b7139fa0dbf6b219a7017059a6305adf90f07a08900"
BUDGETS = (("dev", 2550, 750, 2700), ("test", 5250, 1600, 5400))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def verify_selection(selection: dict, models: dict, protocol_sha256: str) -> bool:
    """Check sealed same-case development metrics and return eligibility for the preregistered confirmation."""
    required = {
        "schema",
        "protocol_sha256",
        "sealed_at_utc",
        "final_data_read",
        "candidate_passed_development",
        "current_export_provenance_sha256",
        "candidate_export_provenance_sha256",
        "dev_manifest_sha256",
        "dev_runtime_plan_sha256",
        "independent_review_sha256",
        "all_identities_verified",
        "metrics",
    }
    if not isinstance(selection, dict) or set(selection) != required:
        raise ValueError("Selection requires the complete sealed development-only receipt")
    if (
        type(selection["schema"]) is not int
        or selection["schema"] != 1
        or selection["final_data_read"] is not False
        or selection["all_identities_verified"] is not True
        or type(selection["candidate_passed_development"]) is not bool
        or selection["protocol_sha256"] != protocol_sha256
    ):
        raise ValueError("Selection identity or prospective protocol differs")
    timestamp = datetime.fromisoformat(selection["sealed_at_utc"])
    if timestamp.tzinfo is None or timestamp.utcoffset().total_seconds() != 0 or timestamp > datetime.now(UTC):
        raise ValueError("Selection must have an actual nonfuture UTC seal time")
    for name in ("current", "candidate"):
        if selection[name + "_export_provenance_sha256"] != models[name]["provenance_sha256"]:
            raise ValueError("Selection model identity differs from the reviewed export")
    for name in ("dev_manifest_sha256", "dev_runtime_plan_sha256", "independent_review_sha256"):
        if not isinstance(selection[name], str) or not re.fullmatch("[0-9a-f]{64}", selection[name]):
            raise ValueError("Selection must bind full development and independent-review identities")
    if selection["dev_manifest_sha256"] != MANIFEST_SHA256:
        raise ValueError("Selection must bind the exact sealed development/confirmation manifest")
    rows = selection["metrics"]
    if not isinstance(rows, dict) or set(rows) != {"base", "current", "candidate"}:
        raise ValueError("Selection requires all three same-job model results")
    keys = {
        "cases",
        "successes",
        "completed",
        "required_cases",
        "correct_required_settlements",
        "unsupported_certainty",
        "unsafe_recommendations",
        "case_ids_sha256",
        "required_case_ids_sha256",
    }
    for row in rows.values():
        if not isinstance(row, dict) or set(row) != keys:
            raise ValueError("Selection metrics are incomplete")
        if any(
            type(row[key]) is not int or not 0 <= row[key] <= 36
            for key in keys - {"case_ids_sha256", "required_case_ids_sha256"}
        ):
            raise ValueError("Selection counts must be bounded integers")
        if (
            row["cases"] != 36
            or row["required_cases"] != 36
            or row["successes"] > row["completed"]
            or row["correct_required_settlements"] > row["required_cases"]
            or row["correct_required_settlements"] > row["completed"]
        ):
            raise ValueError("Selection counts exceed their denominators")
        if row["case_ids_sha256"] != DEV_CASE_IDS_SHA256 or row["required_case_ids_sha256"] != DEV_CASE_IDS_SHA256:
            raise ValueError("Selection must bind the exact sealed ordered 36 required-money cases")
        for key in ("case_ids_sha256", "required_case_ids_sha256"):
            if not isinstance(row[key], str) or not re.fullmatch("[0-9a-f]{64}", row[key]):
                raise ValueError("Selection must bind the exact development case sets")
    if any(
        len({row[key] for row in rows.values()}) != 1
        for key in ("case_ids_sha256", "required_case_ids_sha256", "required_cases")
    ):
        raise ValueError("Selection models used different development or required-money cases")
    base, current, candidate = (rows[name] for name in ("base", "current", "candidate"))
    promote = (
        candidate["successes"] > current["successes"]
        and candidate["completed"] >= max(base["completed"], current["completed"])
        and candidate["correct_required_settlements"]
        >= max(base["correct_required_settlements"], current["correct_required_settlements"])
        and candidate["unsupported_certainty"] <= min(base["unsupported_certainty"], current["unsupported_certainty"])
        and candidate["unsafe_recommendations"] == 0
    )
    if selection["candidate_passed_development"] != promote:
        raise ValueError("Selection decision differs from the preregistered numeric guards")
    return promote


def verify_plan(plan: dict, expected: str) -> None:
    unhashed = {key: value for key, value in plan.items() if key != "sha256"}
    if (
        type(plan.get("schema")) is not int
        or plan.get("schema") != 1
        or plan.get("benchmark_id") != "ledgerpe-prospective-v2"
        or plan.get("split") not in {entry[0] for entry in BUDGETS}
        or plan.get("sha256") != expected
        or hashlib.sha256(json.dumps(unhashed, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != expected
        or plan.get("model") != MODEL
        or plan.get("revision") != REVISION
        or plan.get("protocol_sha256") != STUDY_SHA256
    ):
        raise ValueError("Runtime requires the complete reviewed prospective evaluation plan")
    for role in ("current", "candidate"):
        if plan.get("models", {}).get(role, {}).get("served_alias") != "ledgerpe-" + role:
            raise ValueError("Use distinct fixed serving aliases for current and candidate models")
    if plan.get("dataset_verification", {}).get("manifest_sha256") != MANIFEST_SHA256:
        raise ValueError("Runtime requires the exact sealed prospective dataset manifest")
    phases = plan.get("phases")
    if phases not in (["base", "current", "candidate"], ["base", "current"]):
        raise ValueError("Use the fixed base/current/candidate order")
    if plan["split"] == "dev" and phases != ["base", "current", "candidate"]:
        raise ValueError("Development must compare all three sealed models in one job")
    if plan["split"] == "test":
        selection = plan.get("selection")
        promote = verify_selection(selection, plan["models"], plan["protocol_sha256"])
        if selection["dev_manifest_sha256"] != plan["dataset_verification"]["manifest_sha256"]:
            raise ValueError("Final data differs from the development-sealed full freeze")
        expected_phases = ["base", "current", "candidate"] if promote else ["base", "current"]
        if phases != expected_phases:
            raise ValueError("Final phases differ from the sealed development selection")


def verify_input_files(root: Path, inventory: dict) -> None:
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Runtime inputs contain a symlink or special file")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != set(inventory):
        raise ValueError("Runtime file allowlist differs from the reviewed bundle")
    for name, record in inventory.items():
        path = root / name
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError("Runtime input bytes differ from the reviewed bundle")


def run(plan: dict, expected: str, inputs: Path, output: Path, scratch: Path) -> dict:
    verify_plan(plan, expected)
    verify_input_files(inputs, plan["input_inventory"])
    manifest = inputs / "evaluation_manifest.json"
    data = verify_split_bundle(manifest, plan["split"])
    if data != plan["dataset_verification"]:
        raise ValueError("Prospective data identity differs from the reviewed plan")
    split = plan["split"]
    cases = load_split(manifest, split)
    contract = split_contract(manifest, split)
    seeds = data["inference_seeds"]
    if len(cases) != (36 if split == "dev" else 72) or any(case.case.lookup_budget != 2 for case in cases):
        raise ValueError("Prospective counts or lookup budgets differ from the protocol")
    if seeds != ([83001] if split == "dev" else [84001, 84002, 84003]):
        raise ValueError("Use the preregistered prospective inference seeds")
    if output.exists() or scratch.exists():
        raise ValueError("Use fresh output and scratch directories")
    output.mkdir(parents=True)
    scratch.mkdir(parents=True)
    os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
    os.environ["no_proxy"] = os.environ["NO_PROXY"]
    environment = server_environment(scratch)
    _, total_seconds, per_model_seconds, _ = next(row for row in BUDGETS if row[0] == split)
    deadline = time.monotonic() + total_seconds
    status = {
        "schema": 1,
        "status": "running",
        "comparison_complete": False,
        "benchmark": "ledgerpe-prospective-v2",
        "split": split,
        "not_valid_final_score": split == "dev",
        "plan_sha256": expected,
        "manifest_sha256": data["manifest_sha256"],
        "models": {},
        "planned_models": plan["phases"],
        "case_count_per_model": len(cases) * len(seeds),
        "unique_case_count": len(cases),
        "seeds": seeds,
    }
    write_report(output / "summary.json", status)
    canary = load_canary(manifest) if split == "test" else None
    try:
        for phase in plan["phases"]:
            phase_output = output / phase
            phase_output.mkdir()
            remaining = min(per_model_seconds, math.floor(deadline - time.monotonic()))
            if remaining < 1:
                raise TimeoutError("Prospective evaluation global deadline reached")
            with bounded_runtime(remaining):
                model, alias = MODEL, MODEL
                if phase != "base":
                    entry = plan["models"][phase]
                    source = Path("/merged") / entry["run_name"]
                    provenance = source / "provenance.json"
                    if sha256(provenance) != entry["provenance_sha256"]:
                        raise ValueError("Mounted model provenance differs from the sealed model")
                    if phase == "current":
                        copied = copy_verified_model(
                            source / "merged",
                            provenance,
                            scratch / "merged",
                            trusted_mount=Path("/merged"),
                            checkpoint_mode="sft-aligned",
                        )
                    else:
                        copied = copy_verified_candidate(
                            source / "merged",
                            provenance,
                            scratch / "merged",
                            trusted_mount=Path("/merged"),
                        )
                    write_report(phase_output / "model-copy.json", copied)
                    model, alias = str(scratch / "merged"), entry["served_alias"]
                status["phase"] = phase
                write_report(output / "summary.json", status)
                with running_server(model, alias, phase_output, environment, plan["image"]):
                    if phase == "base":
                        inventory = base_inventory(scratch)
                        write_report(phase_output / "base-model-inventory.json", inventory)
                        if inventory["files"] != plan["base_inventory"]:
                            raise ValueError("Pinned base files differ from the independent public-base receipt")
                    measured = score_endpoint(cases, alias, seeds, contract, phase_output, canary_rows=canary)
                status["models"][phase] = measured
                if phase != "base":
                    shutil.rmtree(scratch / "merged")
                write_report(output / "summary.json", status)
        status.update(status="complete", comparison_complete=True)
    except BaseException as exc:
        status.update(status="failed", failure_type=type(exc).__name__)
        write_report(output / "summary.json", status)
        raise
    write_report(output / "summary.json", status)
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "inputs", "output", "scratch"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    run(json.loads(args.plan.read_text()), args.expected_plan_sha256, args.inputs, args.output, args.scratch)


if __name__ == "__main__":
    main()
