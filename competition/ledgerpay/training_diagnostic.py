"""Freeze and compare training-family development cases without creating a final evaluation score."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.datasets import HELD_OUT_FAMILIES, benchmark_scenarios
from competition.ledgerpay.protocol import PROTOCOL_VERSION
from competition.ledgerpay.scenarios import FAMILIES
from competition.ledgerpay.training_preflight import MODEL, REVISION

PURPOSE = "training_family_development_only"
SEED = 61001
CASE_COUNT = 36
FILES = frozenset({"development_manifest.json", "development_cases.jsonl", "development_fixtures.jsonl"})
SOURCE_MODULES = (
    "__init__",
    "domain",
    "scenarios",
    "investigation",
    "baseline",
    "evaluation",
    "protocol",
    "policy",
    "hosted",
    "datasets",
    "training_preflight",
    "model_reference",
    "merge_report",
    "serve_evaluate",
    "training_diagnostic",
)


def development_scenarios():
    scenarios = benchmark_scenarios("train", SEED, CASE_COUNT)
    counts = Counter(row.family for row in scenarios)
    if set(counts) != set(FAMILIES) - HELD_OUT_FAMILIES or set(counts.values()) != {6}:
        raise ValueError("Development diagnostics require six cases from each of the six training families")
    return scenarios


def _frozen_bytes() -> dict[str, bytes]:
    scenarios = development_scenarios()
    return {
        "development_cases.jsonl": "".join(
            json.dumps({"case": asdict(row.case)}, sort_keys=True) + "\n" for row in scenarios
        ).encode(),
        "development_fixtures.jsonl": "".join(
            json.dumps(asdict(row), sort_keys=True, default=sorted) + "\n" for row in scenarios
        ).encode(),
    }


def _manifest(files: dict[str, bytes]) -> dict:
    return {
        "purpose": PURPOSE,
        "not_valid_final_score": True,
        "split": "train",
        "seed": SEED,
        "case_count": CASE_COUNT,
        "families": dict(sorted(Counter(row.family for row in development_scenarios()).items())),
        "protocol_version": PROTOCOL_VERSION,
        "model": MODEL,
        "revision": REVISION,
        "request_parameters": {"temperature": 0, "max_tokens": 768, "seed": SEED},
        "request_limit_per_model": 108,
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
        "source_sha256": {
            f"{name}.py": hashlib.sha256(Path(__file__).with_name(f"{name}.py").read_bytes()).hexdigest()
            for name in SOURCE_MODULES
        },
    }


def freeze(output: Path) -> dict:
    """Write model-blind deterministic development bytes to a new directory; never query a model."""
    files = _frozen_bytes()
    manifest = _manifest(files)
    output.mkdir(parents=True)
    for name, raw in files.items():
        (output / name).write_bytes(raw)
    (output / "development_manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def verify_frozen_development(path: Path) -> dict:
    """Reject changes to training-family cases, gold fixtures, generation settings or source bytes."""
    files = _frozen_bytes()
    manifest = _manifest(files)
    if path.name != "development_manifest.json" or path.is_symlink() or json.loads(path.read_text()) != manifest:
        raise ValueError("Development manifest differs from the frozen training-family contract")
    for name, raw in files.items():
        source = path.parent / name
        if source.is_symlink() or source.read_bytes() != raw:
            raise ValueError("Development case or fixture bytes differ from the frozen contract")
    return manifest


def check_development_pair(base: dict, trained: dict, trained_alias: str) -> dict:
    """Verify one matched development pair; this cannot certify the three-repeat final evaluation."""
    if not trained_alias or trained_alias == MODEL:
        raise ValueError("Development comparison needs a distinct trained serving alias")
    ids = [row.case.case_id for row in development_scenarios()]
    for report, alias in ((base, MODEL), (trained, trained_alias)):
        rows, aggregate = report.get("cases", []), report.get("aggregate", {})
        parameters = report.get("request_parameters", {})
        if (
            report.get("purpose") != PURPOSE
            or report.get("not_valid_final_score") is not True
            or report.get("split") != "train"
            or report.get("seed") != SEED
            or report.get("model") != alias
            or report.get("case_count") != CASE_COUNT
            or [row.get("case_id") for row in rows] != ids
            or any(type(row.get("task_success")) is not bool or type(row.get("completed")) is not bool for row in rows)
            or any(row["task_success"] and not row["completed"] for row in rows)
            or aggregate.get("case_count") != CASE_COUNT
            or aggregate.get("completed_case_count") != sum(row["completed"] for row in rows)
            or aggregate.get("failure_count") != sum(not row["completed"] for row in rows)
            or type(aggregate.get("task_success_rate")) not in (int, float)
            or not math.isclose(
                aggregate["task_success_rate"], sum(row["task_success"] for row in rows) / CASE_COUNT, abs_tol=1e-12
            )
            or parameters != {"model": alias, "temperature": 0, "max_tokens": 768, "seed": SEED}
        ):
            raise ValueError("Development reports must retain the complete matched training-family pair")
    if not base.get("evaluation_contract") or base["evaluation_contract"] != trained.get("evaluation_contract"):
        raise ValueError("Development reports use different scenario, scorer or protocol contracts")
    return {
        "passed": True,
        "purpose": PURPOSE,
        "not_valid_final_score": True,
        "pair_count": 1,
        "seed": SEED,
        "case_count_per_model": CASE_COUNT,
        "base_task_success_rate": base["aggregate"]["task_success_rate"],
        "trained_task_success_rate": trained["aggregate"]["task_success_rate"],
        "provenance_verified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    sys.stdout.write(json.dumps(freeze(parser.parse_args().output), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
