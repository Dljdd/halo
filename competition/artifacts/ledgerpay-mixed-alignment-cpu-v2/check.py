"""Prove every mixed TRAIN decision with the exact effective 100 or 500 step GPU recipe."""

# ruff: noqa: PLC0415, T201 - CLI status output and source-free remote imports.

import argparse
import hashlib
import json
import shutil
import traceback
from pathlib import Path

from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.run_smoke import build_plan
from competition.ledgerpay.training_alignment import aligned_dataset_inputs, verify_runtime_alignment

SOURCE_SHA256 = "7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f"
INVENTORY_SHA256 = "a9e4d545c391fe2dc27b06562135d34258aa9a59e7426df209880f16176b56fa"
CONFIG_SHA256 = {
    100: "84b79b3fc390cec5317bb2e586087fae64d7d8101dc4de4c59260c340477bafb",
    500: "48ad165feeb67874485714ac4d143cb376e2490b5a985b065332c0fcbf60916e",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    root, bundle = Path("/proof"), Path("/inputs")
    if sha(bundle / "source-trajectories.jsonl") != SOURCE_SHA256:
        raise ValueError("Approved mixed training source bytes changed")
    manifest, expected = aligned_dataset_inputs(bundle / "aligned-dataset")
    scratch = Path("/tmp/ledgerpay-smoke")
    scratch.mkdir(exist_ok=True)
    run_name = f"ledgerpay-gemma-mixed-{args.steps}"
    plan = build_plan(bundle, scratch, run_name, Path("/workspace"), steps=args.steps, method="sft-aligned")
    frozen_config = json.loads((root / f"effective-config-{args.steps}.json").read_text())
    config_digest = hashlib.sha256(
        json.dumps(plan["config"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        plan["inventory"]["sha256"] != INVENTORY_SHA256
        or manifest["source_sha256"] != SOURCE_SHA256
        or sum(item["case_count"] for item in manifest["splits"].values()) != 1079
        or {name: item["case_count"] for name, item in manifest["splits"].items()} != {"train": 863, "test": 216}
        or {name: len(rows) for name, rows in expected.items()} != {"train": 2011, "test": 507}
        or plan["config"] != frozen_config
        or config_digest != CONFIG_SHA256[args.steps]
        or "use_cpu" in plan["config"]
        or plan["config"]["output_dir"] != f"/tmp/ledgerpay-smoke/{run_name}/checkpoints"
    ):
        raise ValueError("Mixed input or effective GPU recipe identity changed")
    cache = Path("/tmp/ledgerpay-mixed-alignment-cpu-v2-assets")
    snapshot = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    paths = {
        name: root / "tokenizer" / name for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    }
    paths["config.json"] = root / "config.json"
    for name, path in paths.items():
        shutil.copyfile(path, snapshot / name)
    report = verify_runtime_alignment(
        bundle / "aligned-dataset", expected, plan["config"], cache, manifest["tokenizer_files"]
    )
    if report["gpu_config_sha256"] != CONFIG_SHA256[args.steps]:
        raise ValueError("Native proof did not bind the exact effective GPU configuration")
    report.update(
        source_cases=1079,
        source_sha256=SOURCE_SHA256,
        bundle_inventory_sha256=INVENTORY_SHA256,
        original_recipe_sha256=sha(bundle / "gemma-smoke.yaml"),
        alignment_manifest_sha256=sha(bundle / "alignment-manifest.json"),
        prospective_max_steps=args.steps,
        prospective_run_name=run_name,
        effective_config_sha256=config_digest,
        production_runtime_helpers="exact frozen mixed1079 seven-file bundle from root 5ecb3c4b",
        heldout_benchmark_input=False,
        training_or_model_quality_claimed=False,
    )
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "steps": args.steps,
                "decision_rows": report["decision_rows"],
                "source_cases": 1079,
                "gpu_config_sha256": config_digest,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=(100, 500), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as exc:
        report = {
            "passed": False,
            "error_type": type(exc).__name__,
            "failure_frames": [
                {"filename": frame.filename[:256], "line": frame.lineno, "function": frame.name[:80]}
                for frame in traceback.extract_tb(exc.__traceback__)[-8:]
            ],
        }
        diagnostics = getattr(exc, "diagnostics", None)
        if isinstance(diagnostics, dict):
            report["proof_failure_diagnostics"] = diagnostics
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        raise SystemExit(1) from None
