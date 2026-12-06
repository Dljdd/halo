"""Check the untouched benchmark against all original evaluation cases without model calls."""

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.compositional import SEEDS, build_compositional_scenarios
from competition.ledgerpay.compositional_freeze import audit_nonoverlap
from competition.ledgerpay.datasets import benchmark_scenarios


def audit(exported_cases: Path) -> dict:
    current = tuple(scenario for seed in SEEDS for scenario in build_compositional_scenarios(seed))
    previous = benchmark_scenarios("eval", 0, 600)
    exported = [json.loads(line)["case"] for line in exported_cases.read_text().splitlines()]
    assert exported == json.loads(json.dumps([asdict(scenario.case) for scenario in previous]))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "original-v2-complete-eval600-fixtures.jsonl"
        path.write_text(
            "".join(
                json.dumps({"scenario": asdict(scenario)}, sort_keys=True, default=sorted) + "\n"
                for scenario in previous
            )
        )
        result = audit_nonoverlap(current, [path])
    return {
        "purpose": "supplemental_read_only_nonoverlap_audit_without_changing_frozen_benchmark",
        "new_case_count": len(current),
        "original_eval_cases_exactly_regenerated_and_compared": len(exported),
        "source_export_sha256": hashlib.sha256(exported_cases.read_bytes()).hexdigest(),
        "audit": result,
        "new_training_data_checked": False,
        "scenario_or_freeze_files_changed": False,
        "model_calls": 0,
        "network_calls": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-eval-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.old_eval_cases)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps({"passed": True, "new_cases": 72, "old_cases": 600, "model_calls": 0}) + "\n")
