"""Verify a TRAIN-only deletion without reading any final-test input."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_id(line):
    row = json.loads(line)
    return row["case"]["case_id"] if "case" in row else json.loads(row["prompt"][1]["content"])["case"]["case_id"]


def verify(args):
    assert sha(args.filter_receipt) == args.expected_filter_receipt_sha256
    filtered = json.loads(args.filter_receipt.read_text())
    assert sha(args.exclusions) == filtered["exclusion_receipt_sha256"]
    exclusions = json.loads(args.exclusions.read_text())
    independent = json.loads(args.independent_exclusions.read_text())
    assert (
        exclusions["exclude_training_case_ids"]
        == independent["exclude_training_case_ids"]
        == filtered["excluded_training_case_ids"]
    )
    excluded = set(exclusions["exclude_training_case_ids"])
    assert len(excluded) == 1
    for name in ("coverage-receipt.json", "source-trajectories.jsonl", "training-fixtures.jsonl"):
        assert (
            sha(args.raw / name) == filtered["raw_inputs"][name]["sha256"] == exclusions["input_files"][name]["sha256"]
        )
    checks, paired = {}, []
    for name in ("source-trajectories.jsonl", "training-fixtures.jsonl"):
        before = (args.raw / name).read_bytes().splitlines(keepends=True)
        after = (args.filtered / name).read_bytes().splitlines(keepends=True)
        assert len(before) == 480 and len(after) == 479
        assert after == [line for line in before if case_id(line) not in excluded]
        digest = sha(args.filtered / name)
        assert digest == filtered["files"][name]["sha256"]
        checks[name] = {
            "retained_rows": len(after),
            "all_retained_line_bytes_and_order_preserved": True,
            "sha256": digest,
        }
        paired.append([case_id(line) for line in after])
    assert paired[0] == paired[1]
    return {
        "schema": 1,
        "purpose": "independent_byte_preserving_TRAIN_only_filter_verification",
        "passed": True,
        "raw_rows": 480,
        "retained_rows": 479,
        "excluded_rows": 1,
        "replacement_rows": 0,
        "raw_files_unchanged": True,
        "filter_receipt_sha256": sha(args.filter_receipt),
        "files": checks,
        "normalizer_sha256": filtered["normalizer_sha256"],
        "final_ids_or_gold_in_output": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "filtered", "filter-receipt", "exclusions", "independent-exclusions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-filter-receipt-sha256", required=True)
    args = parser.parse_args()
    result = verify(args)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps({"passed": True, "retained_rows": 479, "raw_inputs_unchanged": True}) + "\n")
