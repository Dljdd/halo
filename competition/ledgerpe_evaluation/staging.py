"""Copy only the selected prospective phase and reviewed source to an external input bundle."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from competition.ledgerpe_evaluation.data import verify_split_bundle
from competition.ledgerpe_evaluation.modal import NEW_FILES, OLD_SOURCE_PINS, input_inventory, read_record
from competition.ledgerpe_evaluation.runtime import MANIFEST_SHA256, STUDY_SHA256, verify_plan, verify_selection


def stage_inputs(
    source: Path, destination: Path, split: str, *, selection: dict | None = None, dev_plan: dict | None = None
) -> dict:
    """Stage DEV alone, or open final bytes only after the complete development selection seal."""
    if split not in ("dev", "test"):
        raise ValueError("Select development or final input staging")
    if split == "test":
        if selection is None or dev_plan is None:
            raise ValueError("Do not open final fixtures or canary bytes before the development selection seal")
        verify_plan(dev_plan, dev_plan["sha256"])
        if dev_plan["split"] != "dev" or selection["dev_runtime_plan_sha256"] != dev_plan["sha256"]:
            raise ValueError("Selection must bind the actual reviewed development plan")
        verify_selection(selection, dev_plan["models"], STUDY_SHA256)
        if selection["dev_manifest_sha256"] != dev_plan["dataset_verification"]["manifest_sha256"]:
            raise ValueError("Selection differs from the development-sealed dataset freeze")
    elif selection is not None or dev_plan is not None:
        raise ValueError("Development staging cannot consume final selection inputs")
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Custodian inputs must be a regular local directory")
    if hashlib.sha256((source / "evaluation_manifest.json").read_bytes()).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Stage only the exact sealed prospective manifest")
    manifest = read_record(source / "evaluation_manifest.json")
    if manifest.get("study_protocol_sha256") != STUDY_SHA256:
        raise ValueError("Frozen data must bind the current preregistered study protocol")
    names = {"dev_cases.jsonl", "dev_fixtures.jsonl", "execution_protocol.json"}
    if split == "dev" and manifest.get("development_pair_count") == 18:
        names.add("dev_pairs.json")
    if split == "test":
        names = {
            "test_cases.jsonl",
            "test_fixtures.jsonl",
            "test_pairs.json",
            "execution_protocol.json",
            "regression/questions.jsonl",
            "regression/manifest.json",
        }
    repo = Path(__file__).parents[2]
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(repo.resolve()):
        raise ValueError("Use a fresh input directory outside the checkout")
    files = {"evaluation_manifest.json": source / "evaluation_manifest.json"}
    for name in names:
        entry = manifest["files"][name]
        path = source / name
        current = source
        for component in Path(name).parts:
            current /= component
            if current.is_symlink():
                raise ValueError("Selected data cannot contain a symlink below its root")
        if entry["name"] != name or path.is_symlink() or not path.is_file():
            raise ValueError("Selected data descriptor has an unsafe or missing path")
        if path.stat().st_size != entry["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Selected data bytes differ from the frozen descriptor")
        files[name] = path
    for name in {*dict(OLD_SOURCE_PINS), *NEW_FILES}:
        path = repo / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Reviewed source file is missing or symlinked")
        files[name] = path
    if (
        any(path.stat().st_size > 10 * 1024**2 for path in files.values())
        or sum(path.stat().st_size for path in files.values()) > 16 * 1024**2
    ):
        raise ValueError("Selected source/data staging exceeds its explicit byte caps")
    destination.mkdir(parents=True)
    try:
        for name, source_path in files.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, target)
        selected = verify_split_bundle(destination / "evaluation_manifest.json", split)
        inventory = input_inventory(destination, selected)
    except BaseException:
        shutil.rmtree(destination)
        raise
    return {
        "schema": 1,
        "split": split,
        "directory": str(destination),
        "dataset_verification": selected,
        "files": inventory,
        "test_or_canary_staged": split == "test",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--dev-plan", type=Path)
    args = parser.parse_args()
    selection = read_record(args.selection) if args.selection else None
    dev_plan = read_record(args.dev_plan) if args.dev_plan else None
    if dev_plan is not None and "plan" in dev_plan:
        dev_plan = dev_plan["plan"]
    result = stage_inputs(args.source, args.output, args.split, selection=selection, dev_plan=dev_plan)
    sys.stdout.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
