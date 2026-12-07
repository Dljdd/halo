"""Export reviewed visible training traces into a case-grouped aligned SFT bundle."""

import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from competition.ledgerpay.domain import NextAction
from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.run_smoke import ALIGNED_CONFIG_KEYS, build_plan
from competition.ledgerpay.training_alignment import (
    PRISTINE_TEMPLATE_SHA256,
    aligned_case_splits,
    aligned_chat_template,
    aligned_dataset_inputs,
    decision_rows,
    trajectory_case_id,
)

CODE_FILES = (
    "__init__.py",
    "run_smoke.py",
    "training_preflight.py",
    "training_alignment.py",
    "model_reference.py",
    "domain.py",
    "protocol.py",
)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _row_sha(row: dict) -> str:
    return _sha(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())


def _coverage(rows: list[dict]) -> dict:
    actions, dispositions, flows = Counter(), Counter(), Counter()
    for row in rows:
        final = json.loads(row["prompt"][-1]["content"])
        actions[final["next_action"]] += 1
        dispositions[final["disposition"]] += 1
        flows[json.loads(row["prompt"][1]["content"])["case"]["flow"]] += 1
    return {"actions": dict(actions), "dispositions": dict(dispositions), "flows": dict(flows)}


def prepare_export(
    source: bytes,
    source_sha256: str,
    tokenizer_paths: dict[str, Path],
    validation_cases: int = 96,
    partition_extension: dict | None = None,
) -> tuple[dict, dict[str, list[dict]], str, dict]:
    """Validate source identity and split complete source cases before generating decision rows."""
    if not re.fullmatch("[0-9a-f]{64}", source_sha256) or _sha(source) != source_sha256:
        raise ValueError("Visible source bytes differ from the reviewed SHA256")
    trajectories = [json.loads(line) for line in source.decode().splitlines()]
    for row in trajectories:
        trajectory_case_id(row)
        if json.loads(row["prompt"][-1]["content"])["next_action"] == NextAction.RESUBMIT_PAYMENT:
            raise ValueError("Unsafe resubmission cannot be an expert training target")
    partition = {"schema": 1, "split_seed": 42, "validation_cases": validation_cases}
    if partition_extension is not None:
        if not isinstance(partition_extension, dict) or set(partition_extension) != {
            "base_case_count",
            "base_source_sha256",
            "train_only_groups",
            "split_contract",
        }:
            raise ValueError("TRAIN-only partition extension must contain exactly the four schema2 fields")
        partition.update(partition_extension, schema=2)
    source_splits = aligned_case_splits(source, partition)
    coverage = {name: _coverage(rows) for name, rows in source_splits.items()}
    source_actions = set(_coverage(trajectories)["actions"])
    if set(coverage["train"]["actions"]) != source_actions:
        raise ValueError("Case split would withhold a source action label entirely from training")
    coverage["validation_missing_source_actions"] = sorted(source_actions - set(coverage["test"]["actions"]))
    if set(tokenizer_paths) != set(TOKENIZER_FILES):
        raise ValueError("Original pinned tokenizer metadata paths are required")
    tokenizer_hashes = {name: _sha(path.read_bytes()) for name, path in tokenizer_paths.items()}
    if tokenizer_hashes["chat_template.jinja"] != PRISTINE_TEMPLATE_SHA256:
        raise ValueError("Original template does not match the pinned Gemma revision")
    template = aligned_chat_template(tokenizer_paths["chat_template.jinja"].read_text())
    expanded = {
        name: [decision for row in rows for decision in decision_rows(row)] for name, rows in source_splits.items()
    }
    manifest = {
        "schema": partition["schema"],
        "model": MODEL,
        "revision": REVISION,
        "datasets_version": "5.0.1",
        "source_sha256": source_sha256,
        "split_seed": 42,
        "validation_cases": validation_cases,
        "template_sha256": _sha(template.encode()),
        "pristine_template_sha256": PRISTINE_TEMPLATE_SHA256,
        "tokenizer_files": tokenizer_hashes,
        "splits": {
            name: {
                "case_ids": [trajectory_case_id(row) for row in rows],
                "case_count": len(rows),
                "row_count": len(expanded[name]),
                "source_row_sha256": {trajectory_case_id(row): _row_sha(row) for row in rows},
            }
            for name, rows in source_splits.items()
        },
    }
    if partition_extension is not None:
        manifest.update(partition_extension)
    return manifest, expanded, template, coverage


def export_alignment_bundle(
    source_path: Path,
    source_sha256: str,
    output: Path,
    tokenizer_paths: dict[str, Path],
    recipe_path: Path,
    helpers: Path,
    validation_cases: int = 96,
    partition_extension: dict | None = None,
) -> dict:
    """Write a fresh local bundle; never overwrite sources, contact accounts, or start a model."""
    from datasets import Dataset, DatasetDict  # noqa: PLC0415 -- optional local Arrow export backend

    if importlib.metadata.version("datasets") != "5.0.1":
        raise ValueError("Export requires the image's pinned datasets==5.0.1")
    if output.exists() or output.is_symlink():
        raise ValueError("Export requires a new output directory")
    source = source_path.read_bytes()
    manifest, expected, template, coverage = prepare_export(
        source, source_sha256, tokenizer_paths, validation_cases, partition_extension
    )
    recipe = json.loads(recipe_path.read_text())
    for name in ("push_to_hub", "trust_remote_code"):
        if name in recipe and recipe.pop(name) is not False:
            raise ValueError("Export recipes cannot enable Hub uploads or remote model code")
    recipe.update(
        dataset=["/inputs/aligned-dataset"],
        chat_template="/inputs/gemma-aligned.jinja",
        test_size=None,
        max_steps=100,
        save_strategy="steps",
        save_steps=1,
        save_total_limit=2,
        save_only_model=False,
        eval_strategy="steps",
        eval_steps=10,
        report_to="none",
    )
    if set(recipe) != ALIGNED_CONFIG_KEYS:
        raise ValueError("Export recipe does not match the complete aligned runner input contract")
    for name in CODE_FILES:
        path = helpers / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Runtime helper source is missing or is a symlink")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aligned-export-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        (stage / "source-trajectories.jsonl").write_bytes(source)
        (stage / "gemma-aligned.jinja").write_text(template)
        (stage / "alignment-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (stage / "gemma-smoke.yaml").write_text(json.dumps(recipe, indent=2, sort_keys=True) + "\n")
        package = stage / "competition/ledgerpay"
        package.mkdir(parents=True)
        for name in CODE_FILES:
            shutil.copyfile(helpers / name, package / name)
        DatasetDict({name: Dataset.from_list(rows) for name, rows in expected.items()}).save_to_disk(
            str(stage / "aligned-dataset"),
            max_shard_size="8MB",
        )
        actual_manifest, actual_rows = aligned_dataset_inputs(stage / "aligned-dataset")
        if actual_manifest != manifest or actual_rows != expected:
            raise ValueError("Saved Arrow data differs from the reconstructed source decisions")
        build_plan(
            stage, Path(temporary), "ledgerpe-export-check", helpers.parents[1], steps=500, method="sft-aligned"
        )
        if source_path.read_bytes() != source:
            raise ValueError("Visible source changed during export")
        files = {
            str(path.relative_to(stage)): {"sha256": _sha(path.read_bytes()), "bytes": path.stat().st_size}
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        stage.rename(output)
    return {
        "schema": 1,
        "purpose": "local_aligned_TRAIN_bundle_not_model_quality_validation",
        "source_sha256": source_sha256,
        "split_seed": 42,
        "validation_cases": validation_cases,
        "splits": manifest["splits"],
        "coverage": coverage,
        "files": files,
        "arrow_semantics_verified": True,
        "runtime_token_mask_verified": False,
        "model_or_gpu_used": False,
        "heldout_benchmark_input": False,
        "publication_performed": False,
        "alignment_schema": manifest["schema"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--helpers", type=Path, required=True)
    parser.add_argument("--validation-cases", type=int, default=96)
    parser.add_argument("--partition-extension", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    extension = None
    if args.partition_extension is not None:
        path = args.partition_extension
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
            raise ValueError("Partition extension must be a regular JSON file of at most 64 KiB")
        extension = json.loads(path.read_text())
    result = export_alignment_bundle(
        args.source,
        args.source_sha256,
        args.output,
        {name: args.tokenizer_dir / name for name in TOKENIZER_FILES},
        args.recipe,
        args.helpers,
        args.validation_cases,
        extension,
    )
    args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "source_sha256": result["source_sha256"],
                "splits": {
                    name: {key: value[key] for key in ("case_count", "row_count")}
                    for name, value in result["splits"].items()
                },
                "coverage": result["coverage"],
                "arrow_semantics_verified": True,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
