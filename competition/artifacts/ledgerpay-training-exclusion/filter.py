"""Apply a reviewed TRAIN-only ID exclusion while preserving every retained JSONL byte."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_sha(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def source_id(row):
    if set(row) != {"prompt"}:
        raise ValueError("Source model row must contain only visible prompt messages")
    return json.loads(row["prompt"][1]["content"])["case"]["case_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("Filtered output must be a new directory")
    exclusion_bytes = args.exclusions.read_bytes()
    declaration = json.loads(exclusion_bytes)
    expected_names = {
        "source-trajectories.jsonl",
        "training-fixtures.jsonl",
        "coverage-receipt.json",
    }
    excluded = declaration["exclude_training_case_ids"]
    if (
        declaration["schema"] != 1
        or declaration["exclusion_count"] != 1
        or len(excluded) != 1
        or not all(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{32}", value)
            for value in excluded
        )
        or set(declaration["input_files"]) != expected_names
        or declaration["training_cleared"] is not False
    ):
        raise ValueError(
            "Expected one reviewed TRAIN-only exclusion and exact immutable inputs"
        )
    original = {}
    for name, record in declaration["input_files"].items():
        path = args.raw / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Raw input must be a regular file")
        data = path.read_bytes()
        if len(data) != record["bytes"] or sha(data) != record["sha256"]:
            raise ValueError("Raw input differs from the custodian exclusion receipt")
        original[name] = data
    lines = {
        name: original[name].splitlines(keepends=True)
        for name in ("source-trajectories.jsonl", "training-fixtures.jsonl")
    }
    rows = {
        name: [json.loads(line) for line in values] for name, values in lines.items()
    }
    identifiers = {
        "source-trajectories.jsonl": [
            source_id(row) for row in rows["source-trajectories.jsonl"]
        ],
        "training-fixtures.jsonl": [
            row["case"]["case_id"] for row in rows["training-fixtures.jsonl"]
        ],
    }
    source_ids = identifiers["source-trajectories.jsonl"]
    if (
        len(source_ids) != 480
        or len(set(source_ids)) != 480
        or identifiers["training-fixtures.jsonl"] != source_ids
        or sum(value in excluded for value in source_ids) != 1
        or not all(line.endswith(b"\n") for values in lines.values() for line in values)
    ):
        raise ValueError(
            "Raw files must contain the same 480 unique ordered cases and exactly one excluded ID"
        )
    keep = [index for index, value in enumerate(source_ids) if value not in excluded]
    remove = [index for index, value in enumerate(source_ids) if value in excluded]
    remaining = {
        name: b"".join(values[index] for index in keep)
        for name, values in lines.items()
    }
    if any(len(data.splitlines()) != 479 for data in remaining.values()):
        raise ValueError("Exclusion must leave exactly 479 paired rows")
    remaining_fixtures = [rows["training-fixtures.jsonl"][index] for index in keep]
    remaining_sources = [rows["source-trajectories.jsonl"][index] for index in keep]
    coverage = {
        "dispositions": dict(
            Counter(row["expected"]["disposition"] for row in remaining_fixtures)
        ),
        "flows": dict(Counter(row["case"]["flow"] for row in remaining_fixtures)),
        "next_actions": dict(
            Counter(
                json.loads(row["prompt"][-1]["content"])["next_action"]
                for row in remaining_sources
            )
        ),
        "required_settlement_cases": sum(
            bool(row["expected"]["settlements"]) for row in remaining_fixtures
        ),
    }
    receipt = {
        "schema": 1,
        "purpose": "byte_preserving_TRAIN_only_custodian_exclusion_not_clearance",
        "exclusion_receipt_sha256": sha(exclusion_bytes),
        "normalizer_id": declaration["normalizer_id"],
        "normalizer_sha256": declaration["normalizer_sha256"],
        "excluded_training_case_ids": excluded,
        "raw_rows": 480,
        "remaining_rows": 479,
        "excluded_rows": 1,
        "raw_inputs": declaration["input_files"],
        "files": {},
        "raw_ordered_case_ids_sha256": canonical_sha(source_ids),
        "remaining_ordered_case_ids_sha256": canonical_sha(
            [source_ids[index] for index in keep]
        ),
        "remaining_coverage": coverage,
        "paired_case_ids_verified": True,
        "all_retained_line_bytes_preserved": True,
        "raw_inputs_modified": False,
        "replacement_rows_generated": False,
        "teacher_replay_audit_complete": False,
        "independent_overlap_audit_complete": False,
        "training_cleared": False,
        "script_sha256": sha(Path(__file__).read_bytes()),
    }
    for name, values in lines.items():
        raw_hashes = [sha(line) for line in values]
        receipt["files"][name] = {
            "sha256": sha(remaining[name]),
            "bytes": len(remaining[name]),
            "rows": 479,
            "raw_ordered_row_hashes_sha256": canonical_sha(raw_hashes),
            "remaining_ordered_row_hashes_sha256": canonical_sha(
                [raw_hashes[index] for index in keep]
            ),
            "excluded_row_sha256": raw_hashes[remove[0]],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="train-filter-", dir=args.output.parent
    ) as temporary:
        stage = Path(temporary) / "filtered"
        stage.mkdir()
        for name, data in remaining.items():
            (stage / name).write_bytes(data)
        (stage / "filter-receipt.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n"
        )
        (stage / "exclusions.json").write_bytes(exclusion_bytes)
        shutil.copyfile(__file__, stage / "filter.py")
        if args.exclusions.read_bytes() != exclusion_bytes or any(
            (args.raw / name).read_bytes() != data for name, data in original.items()
        ):
            raise ValueError("Immutable input changed during filtering")
        if any(
            (stage / name).read_bytes().splitlines(keepends=True)
            != [lines[name][index] for index in keep]
            for name in remaining
        ):
            raise ValueError("Retained line bytes changed")
        stage.rename(args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "files": receipt["files"],
                "filter_receipt_sha256": sha(
                    (args.output / "filter-receipt.json").read_bytes()
                ),
                "training_cleared": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
