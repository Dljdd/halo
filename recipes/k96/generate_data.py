"""Reconstruct the frozen K TRAIN/internal-CE bytes from unchanged source, locally only."""

import argparse
import importlib
import json
import sys
from datetime import UTC, datetime

from prepare import ROOT, canonical, file_pin, physical, pin, require, verify_sources


def generate(output):
    contract = json.loads((ROOT / "scientific-ast-contract.json").read_bytes())
    for name, expected in contract["portable_K_source_files"].items():
        require(file_pin(ROOT / "source" / name) == expected, "Original frozen K generation source differs")
    require(not output.exists(), "Fresh outside-checkout local corpus directory required")
    require(
        not any(name == "competition" or name.startswith("competition.") for name in sys.modules),
        "Generation source must be checked before normal imports",
    )
    sys.path.insert(0, str(ROOT / "source"))
    build_corpus = importlib.import_module("competition.ledgerpe_k.corpus").build_corpus

    splits, metadata, audit = build_corpus(730202)
    original_raw = (ROOT / "frozen-data-manifest.json").read_bytes()
    original = json.loads(original_raw)
    require(json.loads(canonical(audit)) == original["audit"], "Reconstructed K teacher/coverage audit differs")
    values = {split + ".jsonl": b"".join(canonical(row) + b"\n" for row in rows) for split, rows in splits.items()}
    values["row-metadata.jsonl"] = b"".join(canonical(row) + b"\n" for row in metadata)
    for name, raw in values.items():
        require(
            pin(raw) == {key: original["files"][name][key] for key in ("bytes", "sha256")},
            "Reconstruction differs from actual frozen K bytes; no redraw or filtering allowed",
        )
    values["manifest.json"] = original_raw
    output.mkdir(mode=0o700)
    for name, raw in values.items():
        with (output / name).open("xb") as stream:
            stream.write(raw)
    receipt = {
        "schema": 1,
        "status": "CURRENT_LOCAL_K_DATA_RECONSTRUCTION_MATCHED_FROZEN_BYTES_NOT_NATIVE_PROOF",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "seed": 730202,
        "original_frozen_manifest": pin(original_raw),
        "source_grid": contract["portable_K_source_grid_sha256"],
        "historical_source_grid": contract["frozen_K_source_grid_sha256"],
        "files": {name: pin(raw) for name, raw in values.items()},
        "native_tokenizer_model_or_provider_calls": 0,
        "redraw_filter_relabel": False,
        "historical_manifest_rewritten": False,
        "public_release_authorized": False,
    }
    receipt_path = output.with_name(output.name + ".generation.json")
    with receipt_path.open("xb") as stream:
        stream.write(canonical(receipt) + b"\n")
    return receipt_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=physical, required=True)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    verify_sources()
    path = generate(args.output)
    sys.stdout.write(
        json.dumps(
            {
                "status": "EXACT_FROZEN_K_DATA_RECONSTRUCTED_LOCALLY",
                "receipt": str(path),
                "descriptor": file_pin(path),
                "native_execution": False,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
