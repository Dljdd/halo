"""Execute a current-local K native CPU gate or fixed96 training; never contact a provider."""

import argparse
import copy
import hashlib
import inspect
import json
import os
import re
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

from kdata import (
    COUNTS,
    DATASET_NAMES,
    ROOT,
    SPLITS,
    DecisionValueCollator,
    canonical,
    check_row,
    file_pin,
    inventory,
    load_rows,
    physical_path,
    pin,
    read,
    require,
    runtime_identity,
    save,
    setup,
    source_inventory,
    verify_loaded_rows,
)


def verify_native_cohort(identity):
    """Compare actual installed file/callable sources; keep current live-code identity local."""
    expected = json.loads((ROOT / "expected-cohort.json").read_bytes())
    require(identity["versions"] == expected["versions"], "Original K training package versions required")
    actual = {
        name: {key: value for key, value in row.items() if key not in ("path", "live_code_sha256")}
        for name, row in identity["api_sources"].items()
    }
    require(actual == expected["api_sources"], "Actual installed source/callable cohort differs from K")
    return identity


def configure_environment(spec):
    for name in list(os.environ):
        if re.search(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|ACCESS_KEY|AUTH", name, re.I):
            os.environ.pop(name)
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(
        HF_HUB_CACHE=spec["base_cache"],
        HF_DATASETS_CACHE=str(Path(spec["run_root"]) / (spec["operation"] + "-dataset-cache")),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_DISABLED="true",
    )
    if spec["operation"] == "bake":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.dont_write_bytecode = True


def token_summary(proofs, metadata):
    result = {}
    for split in COUNTS:
        rows = [row for row in proofs if row["split"] == split]
        selected = sum(row["selected_token_count"] for row in rows)
        stock = sum(row["stock_supervised_token_count"] for row in rows)
        full = sum(row["full_tokens"] for row in rows)
        by_action = {}
        for proof, meta in zip(proofs, metadata, strict=True):
            if proof["split"] == split:
                action = meta.get("action", meta.get("next_action"))
                if action is None:
                    action = next(
                        span["value"] for span in proof["decision_value_spans"] if span["field"] == "next_action"
                    )
                row = by_action.setdefault(action, {"rows": 0, "selected_tokens": 0, "stock_tokens": 0})
                row["rows"] += 1
                row["selected_tokens"] += proof["selected_token_count"]
                row["stock_tokens"] += proof["stock_supervised_token_count"]
        result[split] = {
            "rows": len(rows),
            "full_input_tokens": full,
            "original_stock_supervised_tokens": stock,
            "decision_value_supervised_tokens": selected,
            "decision_fraction_of_original_supervised_tokens": selected / stock,
            "decision_fraction_of_all_input_tokens": selected / full,
            "max_full_tokens": max(row["full_tokens"] for row in rows),
            "min_selected_tokens": min(row["selected_token_count"] for row in rows),
            "by_action": by_action,
        }
    return result


def observe_runtime():
    try:
        return {"capture_succeeded": True, **runtime_identity(diagnostics=True)}
    except BaseException as error:
        return {"capture_succeeded": False, "error_type": type(error).__name__, "error": str(error)[:2048]}


def observe_dataset(path):
    try:
        return {"capture_succeeded": True, "files": inventory(path, DATASET_NAMES)}
    except BaseException as error:
        return {"capture_succeeded": False, "error_type": type(error).__name__, "error": str(error)[:2048]}


def changed_fields(before, after, prefix=""):
    if type(before) is dict and type(after) is dict:
        result = []
        for name in sorted(set(before) | set(after)):
            if name not in before or name not in after:
                result.append(prefix + name)
            else:
                result.extend(changed_fields(before[name], after[name], prefix + name + "."))
        return result
    return [] if before == after else [prefix.rstrip(".")]


def bake(spec, run, source):
    from datasets import Dataset, DatasetDict, load_from_disk  # noqa: PLC0415 - optional native bake backend

    output = run / "bake"
    require(not output.exists() and not output.is_symlink(), "Fresh once-only K bake output required")
    output.mkdir(mode=0o700)
    rows, metadata = load_rows(spec)
    initial_runtime = observe_runtime()
    save(output / "runtime-initial.json", initial_runtime)
    require(initial_runtime["capture_succeeded"], "Initial native runtime capture failed; see runtime-initial.json")
    require(initial_runtime["expected_versions_match"], "Initial native versions differ; see runtime-initial.json")
    runtime = initial_runtime["identity"]
    verify_native_cohort(runtime)
    _recipe, tokenizer, processor, collator, eos = setup(spec)
    raw = DatasetDict({SPLITS[split]: Dataset.from_list(values) for split, values in rows.items()})
    raw_path = output / "raw-dataset"
    raw.save_to_disk(str(raw_path), num_shards={"train": 1, "test": 1})
    raw_files = inventory(raw_path, DATASET_NAMES)
    save(output / "dataset-initial.json", {"capture_succeeded": True, "files": raw_files})
    reloaded = load_from_disk(str(raw_path))
    bindings = {"corpus_files": {name: spec["data_files"][name] for name in ("train.jsonl", "internal_ce.jsonl")}}
    verify_loaded_rows(reloaded, bindings)
    require(
        type(reloaded) is DatasetDict
        and set(reloaded) == {"train", "test"}
        and all(reloaded[split].column_names == ["prompt"] for split in reloaded),
        "Exact raw DatasetDict reload required",
    )
    proofs, encoded_rows = [], []
    tokenized = {split: {"row_count": count} for split, count in COUNTS.items()}
    hashes = {split: hashlib.sha256() for split in COUNTS}
    for meta in metadata:
        split, index = meta["split"], meta["index"]
        encoded, proof = check_row(rows[split][index], meta, tokenizer, processor, collator, eos)
        require(reloaded[SPLITS[split]][index] == rows[split][index], "Reloaded Arrow row differs")
        hashes[split].update(canonical(encoded["input_ids"]) + b"\n")
        proofs.append(proof)
        encoded_rows.append(encoded)
    # The actual original collator is also tested with mixed-length padding.
    restricted = DecisionValueCollator(collator, proofs)
    for index in range(0, len(encoded_rows), 2):
        features = copy.deepcopy(encoded_rows[index : index + 2])
        baseline = collator(copy.deepcopy(features))
        actual = restricted(copy.deepcopy(features))
        require(set(baseline) == set(actual), "Label restriction changed native batch fields")
        for key in baseline:
            if key != "labels":
                equal = (
                    baseline[key].equal(actual[key])
                    if hasattr(baseline[key], "equal")
                    else baseline[key] == actual[key]
                )
                require(equal, "Label restriction changed native input/mask/position tensor")
    for split in COUNTS:
        tokenized[split]["ids_sha256"] = hashes[split].hexdigest()
    proof_path = output / "row-proof.jsonl"
    with proof_path.open("xb") as stream:
        for row in proofs:
            stream.write(canonical(row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    # Persist both actual observations unconditionally before comparing either.
    # A failed runtime capture never suppresses the independent dataset capture.
    final_runtime = observe_runtime()
    final_dataset = observe_dataset(raw_path)
    save(output / "runtime-final.json", final_runtime)
    save(output / "dataset-final.json", final_dataset)
    checks = {
        "final_runtime_capture_succeeded": final_runtime["capture_succeeded"],
        "final_expected_versions_match": final_runtime.get("expected_versions_match", False),
        "actual_semantic_source_version_identity_unchanged": final_runtime.get("identity") == runtime,
        "final_dataset_capture_succeeded": final_dataset["capture_succeeded"],
        "actual_seven_file_dataset_inventory_unchanged": final_dataset.get("files") == raw_files,
    }
    save(
        output / "post-row-boundary-checks.json",
        {
            "checks": checks,
            "runtime_changed_fields": changed_fields(runtime, final_runtime.get("identity")),
            "dataset_changed_fields": changed_fields(raw_files, final_dataset.get("files")),
            "legacy_marshal_differences_diagnostic_only": changed_fields(
                initial_runtime["diagnostics"], final_runtime.get("diagnostics")
            ),
        },
    )
    require(checks["final_runtime_capture_succeeded"], "Final runtime capture failed; see runtime-final.json")
    require(checks["final_expected_versions_match"], "Final native versions differ; see runtime-final.json")
    require(
        checks["actual_semantic_source_version_identity_unchanged"],
        "Actual semantic/source/version identity changed; see post-row-boundary-checks.json",
    )
    require(checks["final_dataset_capture_succeeded"], "Final dataset capture failed; see dataset-final.json")
    require(
        checks["actual_seven_file_dataset_inventory_unchanged"],
        "Actual seven-file dataset inventory changed; see post-row-boundary-checks.json",
    )
    requirements = json.loads((ROOT / "requirements.json").read_bytes())
    tokenizer_sources = {}
    for name, call in {
        "class": type(tokenizer),
        "encode": tokenizer.encode,
        "apply_chat_template": tokenizer.apply_chat_template,
    }.items():
        path = Path(inspect.getsourcefile(call)).resolve()
        tokenizer_sources[name] = {"path": str(path), **file_pin(path)}
    verify_native_cohort(runtime)
    reference = json.loads((ROOT / "expected-cohort.json").read_bytes())
    require(
        tokenized == reference["tokenized_rows"],
        "Actual local tokenized rows differ from historical K semantic reference",
    )
    mass = token_summary(proofs, metadata)
    require(
        mass == reference["actual_token_mass_reference"], "Actual local token-mask mass differs from original K method"
    )
    receipt = {
        "schema": 1,
        "status": "K_LOCAL_CPU_ALL1152_NATIVE_OFFSET_MASK_ARROW_RELOAD_PASSED",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "source_inventory": source,
        "current_local_spec": spec["_current_local_spec"],
        "current_local_spec_raw": spec["_current_local_spec_raw"],
        "current_input_custody": spec["current_input_custody"],
        "base_snapshot_file_bindings": spec["_base_file_bindings"],
        "corpus_files": spec["data_files"],
        "counts": COUNTS,
        "runtime": runtime,
        "tokenizer_sources": tokenizer_sources,
        "raw_dataset_files": raw_files,
        "raw_dataset_path": str(raw_path),
        "row_proof": file_pin(proof_path),
        "tokenized_rows": tokenized,
        "boundary_observations": {
            name: file_pin(output / name)
            for name in (
                "runtime-initial.json",
                "runtime-final.json",
                "dataset-initial.json",
                "dataset-final.json",
                "post-row-boundary-checks.json",
            )
        },
        "training_template": requirements["training_template"],
        "native_template": requirements["serving_template"],
        "recipe": requirements["recipe"],
        "eos_token_ids": sorted(eos),
        "actual_token_mass": mass,
        "gates": {
            "all1152_rows_retained": True,
            "no8192_truncation_or_drop": True,
            "native_input_ids_and_attention_masks_preserved": True,
            "all_native_batch_fields_except_labels_preserved": True,
            "both_decision_value_char_spans_fully_token_covered": True,
            "every_row_nonempty_supervision": True,
            "only_actual_assistant_value_overlap_tokens_labeled": True,
            "all_other_tokens_minus100": True,
            "raw_seven_file_dataset_saved_hashed_and_reloaded": True,
        },
        "native_tokenizer_and_cpu_collator_calls_performed": True,
        "model_loaded": False,
        "GPU_used": False,
        "historical_native_receipt_or_cloud_custody_authority_claimed": False,
        "interpretation": "Actual current local CPU execution; training must independently rehash and rederive every row mask.",
        "provider_calls": 0,
        "evaluation_accessed": False,
        "quality_claimed": False,
    }
    save(output / "receipt.json", receipt)
    return receipt


def checked_cpu(spec, run, source):
    raw = read(run / "bake/receipt.json", spec["cpu_receipt"])
    receipt = json.loads(raw)
    require(
        receipt["status"] == "K_LOCAL_CPU_ALL1152_NATIVE_OFFSET_MASK_ARROW_RELOAD_PASSED"
        and receipt["source_inventory"] == source
        and receipt["corpus_files"] == spec["data_files"]
        and receipt["current_input_custody"] == spec["current_input_custody"]
        and receipt["counts"] == COUNTS
        and set(receipt["gates"])
        == {
            "all1152_rows_retained",
            "no8192_truncation_or_drop",
            "native_input_ids_and_attention_masks_preserved",
            "all_native_batch_fields_except_labels_preserved",
            "both_decision_value_char_spans_fully_token_covered",
            "every_row_nonempty_supervision",
            "only_actual_assistant_value_overlap_tokens_labeled",
            "all_other_tokens_minus100",
            "raw_seven_file_dataset_saved_hashed_and_reloaded",
        }
        and all(value is True for value in receipt["gates"].values())
        and receipt["native_tokenizer_and_cpu_collator_calls_performed"] is True
        and receipt["model_loaded"] is False
        and receipt["GPU_used"] is False,
        "Actual same-source/data current local CPU gate required",
    )
    require(
        inventory(run / "bake/raw-dataset", DATASET_NAMES) == receipt["raw_dataset_files"],
        "Fresh training consumer seven-file rehash differs",
    )
    read(run / "bake/row-proof.jsonl", receipt["row_proof"])
    identity = verify_native_cohort(runtime_identity())
    require(identity == receipt["runtime"], "Current local CPU/training installed live callable cohort differs")
    reference = json.loads((ROOT / "expected-cohort.json").read_bytes())
    require(
        receipt["tokenized_rows"] == reference["tokenized_rows"]
        and receipt["actual_token_mass"] == reference["actual_token_mass_reference"],
        "Current CPU tokenized rows/mask differ from original K semantic reference",
    )
    return receipt


def train(spec, run, source):
    cpu = checked_cpu(spec, run, source)
    load_rows(spec)
    recipe, _, _, _, _ = setup(spec, hash_weights=True)
    adapter = physical_path(Path(spec["e500_adapter"]))
    requirements = json.loads((ROOT / "requirements.json").read_bytes())
    for name, expected in requirements["adapter_files"].items():
        require(file_pin(adapter / name) == expected, "Original E500 adapter raw SHA differs")
    require(not Path(recipe["output_dir"]).exists(), "Fresh fixed96 checkpoint output required")
    import native_train  # noqa: PLC0415 - optional GPU training backend

    plan = {
        "native_data_bindings": {
            "runtime": cpu["runtime"],
            "training_template": cpu["training_template"],
            "native_template": cpu["native_template"],
            "corpus_files": {name: spec["data_files"][name] for name in ("train.jsonl", "internal_ce.jsonl")},
            "tokenized_rows": cpu["tokenized_rows"],
        },
        "native_data_tokenizer_sources": cpu["tokenizer_sources"],
        "native_data_receipt_sha256": spec["cpu_receipt"]["sha256"],
        "counts": COUNTS,
        "expected_update_steps": 96,
        "training_template_path": recipe["chat_template"],
        "adapter_directory": str(adapter),
        "adapter_model_file": str(adapter / "adapter_model.safetensors"),
        "adapter_files": requirements["adapter_files"],
        "fresh_state": requirements["fresh_state"],
        "actor_spec": spec,
        "row_proof_path": str(run / "bake/row-proof.jsonl"),
        "row_proof": cpu["row_proof"],
    }
    save(run / "runtime-training-plan.json", plan)
    native_train.run_training(recipe, plan)
    output = Path(recipe["output_dir"])
    state = json.loads((output / "checkpoint-96/trainer_state.json").read_bytes())
    fresh = json.loads((output / "fresh-state.json").read_bytes())
    require(
        state["global_step"] == state["max_steps"] == 96
        and fresh["status"] == "FRESH_OPTIMIZER_SCHEDULER_STARTUP_VERIFIED",
        "Actual fixed96 and fresh AdamW required",
    )
    files = inventory(output)
    require(
        len(files) <= 128
        and files["checkpoint-96/adapter_model.safetensors"]["sha256"]
        != requirements["adapter_files"]["adapter_model.safetensors"]["sha256"],
        "New bounded K checkpoint bytes required",
    )
    result = {
        "schema": 1,
        "status": "K_LOCAL_NATIVE_CHECKPOINT96_VERIFIED_NOT_QUALITY_OR_DURABILITY_PROOF",
        "global_step": 96,
        "output_directory": str(output),
        "files": files,
        "fresh_state": fresh,
        "current_source_inventory": source,
        "current_input_custody": spec["current_input_custody"],
        "current_cpu_receipt": spec["cpu_receipt"],
        "corpus_files": spec["data_files"],
        "initial_adapter_files": requirements["adapter_files"],
        "model": requirements["model"],
        "revision": requirements["revision"],
        "runtime_recipe": pin(canonical(recipe)),
        "quality_claimed": False,
        "historical_cloud_or_native_receipt_authority_claimed": False,
        "publication_authorized": False,
    }
    save(run / "training-result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--spec-sha256", required=True)
    args = parser.parse_args()
    raw = args.spec.read_bytes()
    require(pin(raw)["sha256"] == args.spec_sha256, "Current explicit local spec hash differs")
    spec = json.loads(raw)
    require(
        spec["schema"] == 1 and spec["operation"] in ("bake", "train"), "Explicit local bake/train operation required"
    )
    run = physical_path(Path(spec["run_root"]))
    physical_path(Path(spec["data_root"]))
    physical_path(Path(spec["base_cache"]))
    physical_path(Path(spec["e500_adapter"]))
    source = source_inventory()
    require(source == spec["source_inventory"], "Current local native source inventory differs")
    custody = read(Path(spec["input_custody_path"]), spec["current_input_custody"])
    require(
        json.loads(custody)["status"] == "K_CURRENT_LOCAL_INPUT_BYTES_VERIFIED_NOT_NATIVE_OR_CLOUD_PROOF",
        "Actual current local input custody required",
    )
    spec["_current_local_spec"] = json.loads(raw)
    spec["_current_local_spec_raw"] = pin(raw)
    configure_environment(spec)
    try:
        result = bake(spec, run, source) if spec["operation"] == "bake" else train(spec, run, source)
        sys.stdout.write(json.dumps({"status": result["status"], "quality_claimed": False}) + "\n")
        sys.stdout.flush()
    except BaseException as error:
        traceback.print_exc()
        save(
            run / (spec["operation"] + "-failure.json"),
            {
                "status": "K_LOCAL_PIPELINE_FAILED_NO_AUTOMATIC_RETRY",
                "type": type(error).__name__,
                "error": str(error),
                "quality_claimed": False,
            },
        )
        raise


if __name__ == "__main__":
    main()
