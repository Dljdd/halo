"""Run the actual all-row verifier on the frozen, overlap-cleared aligned TRAIN bundle."""

import hashlib
import json
import shutil
import traceback
from pathlib import Path

from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.run_smoke import build_plan
from competition.ledgerpay.training_alignment import (
    aligned_dataset_inputs,
    verify_runtime_alignment,
)

ROOT = Path("/proof")
BUNDLE = ROOT / "bundle"
OUTPUT = Path("/tmp/alignment-full-cpu-proof.json")
SOURCE_SHA256 = "a3d90d4ab7d2246a42877f05da0ae494f65dea12c17f4ba2589332349b7f7c94"
INVENTORY_SHA256 = "203e4278b0cdf0049f1e85bacda2c97b04b5ad5fceeb5d80487ded10048cf5c0"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = BUNDLE / "source-trajectories.jsonl"
    if sha(source) != SOURCE_SHA256:
        raise ValueError("Approved training source bytes changed")
    manifest, expected = aligned_dataset_inputs(BUNDLE / "aligned-dataset")
    plan = build_plan(
        BUNDLE,
        Path("/tmp"),
        "ledgerpay-aligned-full-cpu",
        Path("/workspace"),
        steps=100,
        method="sft-aligned",
    )
    if (
        plan["inventory"]["sha256"] != INVENTORY_SHA256
        or manifest["source_sha256"] != SOURCE_SHA256
        or sum(item["case_count"] for item in manifest["splits"].values()) != 479
        or {name: len(rows) for name, rows in expected.items()}
        != {"train": 888, "test": 230}
    ):
        raise ValueError("Frozen training input identity/counts changed")
    cache = Path("/tmp/ledgerpay-alignment-full-assets")
    snapshot = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    paths = {
        name: ROOT / "tokenizer" / name
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    }
    paths["config.json"] = ROOT / "config.json"
    for name, path in paths.items():
        shutil.copyfile(path, snapshot / name)
    report = verify_runtime_alignment(
        BUNDLE / "aligned-dataset",
        expected,
        plan["config"],
        cache,
        manifest["tokenizer_files"],
    )
    report.update(
        source_cases=479,
        source_sha256=SOURCE_SHA256,
        bundle_inventory_sha256=INVENTORY_SHA256,
        original_recipe_sha256=sha(BUNDLE / "gemma-smoke.yaml"),
        alignment_manifest_sha256=sha(BUNDLE / "alignment-manifest.json"),
        prospective_max_steps=100,
        production_runtime_helpers="exact frozen root c37d5f5e seven-file bundle",
        heldout_benchmark_input=False,
        training_or_model_quality_claimed=False,
    )
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "decision_rows": report["decision_rows"],
                "source_cases": 479,
                "output": str(OUTPUT),
            }
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        report = {
            "passed": False,
            "error_type": type(exc).__name__,
            "failure_frames": [
                {
                    "filename": frame.filename[:256],
                    "line": frame.lineno,
                    "function": frame.name[:80],
                }
                for frame in traceback.extract_tb(exc.__traceback__)[-8:]
            ],
        }
        diagnostics = getattr(exc, "diagnostics", None)
        if isinstance(diagnostics, dict):
            report["proof_failure_diagnostics"] = diagnostics
        OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        raise SystemExit(1) from None
