"""Verify prospective K source/spec pins, then write one private TRAIN/internal-CE draw."""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pin(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def save(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    raw = args.plan.read_bytes()
    if pin(raw)["sha256"] != args.plan_sha256:
        raise ValueError("Prospective K source/method plan differs")
    plan = json.loads(raw)
    if plan["status"] != "K_SOURCE_METHOD_REGISTERED_BEFORE_DATA_NO_TRAINING_ADMISSION" or plan["seed"] != 730202:
        raise ValueError("Exact prospective K source method required")
    for name, expected in plan["source_files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Contained source name required")
        path = ROOT / relative
        if path.is_symlink() or path.resolve() != path or pin(path.read_bytes()) != expected:
            raise ValueError("Registered K source differs: " + name)
    if any(name == "competition" or name.startswith("competition.") for name in sys.modules):
        raise ValueError("Project preload before K source verification refused")
    output = Path(plan["private_output_directory"])
    if not output.is_absolute() or output.resolve() != output or output.exists():
        raise ValueError("Fresh canonical private K data output required")
    output.mkdir(mode=0o700)
    build_corpus = importlib.import_module("competition.ledgerpe_k.corpus").build_corpus

    try:
        splits, metadata, audit = build_corpus(plan["seed"])
        files = {}
        for split, rows in splits.items():
            raw_rows = b"".join(canonical(row) + b"\n" for row in rows)
            name = split + ".jsonl"
            save(output / name, raw_rows)
            files[name] = dict(pin(raw_rows), rows=len(rows))
        meta_raw = b"".join(canonical(row) + b"\n" for row in metadata)
        save(output / "row-metadata.jsonl", meta_raw)
        files["row-metadata.jsonl"] = dict(pin(meta_raw), rows=len(metadata))
        record = {
            "schema": 1,
            "status": "K_PRIVATE_DATA_FROZEN_TEACHER_VALID_NATIVE_MASK_PENDING",
            "method_plan": pin(raw),
            "source_grid_sha256": plan["source_grid_sha256"],
            "files": files,
            "audit": audit,
            "character_spans": plan["loss_mask"]["character_spans"],
            "new_native_model_or_training_proof_claimed": False,
            "public_release_submission": "HOLD",
        }
        record_raw = canonical(record) + b"\n"
        save(output / "manifest.json", record_raw)
        sys.stdout.write(
            json.dumps(
                {
                    "status": record["status"],
                    "manifest": pin(record_raw),
                    "files": files,
                    "source_grid_sha256": plan["source_grid_sha256"],
                    "native_mask_proof": False,
                }
            )
            + "\n"
        )
    except BaseException as error:
        save(
            output / "FAILED.json",
            canonical(
                {
                    "status": "K_FIXED_DATA_BUILD_FAILED_KEEP_ALL_OUTPUTS",
                    "type": type(error).__name__,
                    "error": str(error),
                    "retry_relabel_resample": False,
                }
            )
            + b"\n",
        )
        raise


if __name__ == "__main__":
    main()
