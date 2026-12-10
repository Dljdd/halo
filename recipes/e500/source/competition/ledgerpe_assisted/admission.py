"""Typed admission of assisted training evidence before export or serving."""

import hashlib
import json
from pathlib import Path

from competition.ledgerpay.serve_evaluate import build_aligned_training_validator, verify_aligned_candidate
from competition.ledgerpe_assisted import alignment, training_bundle

CONTRACT = "ledgerpe-evidence-training-admission-v1"
RUN_NAME = "ledgerpe-evidence-e-500"
SIDECARS = (
    "metadata.json",
    "smoke.yaml",
    "alignment-manifest.json",
    "alignment-proof.json",
    "assisted-manifest.json",
    "assisted-proof.json",
)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def read_json(raw: bytes):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate evidence JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("Nonfinite evidence JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def validate_recipe(recipe: dict, *, paths: dict | None = None) -> dict:
    """Verify all44 fields; permit only three explicitly supplied path substitutions for helper tests."""
    normalized = read_json(canonical(recipe))
    if paths is not None:
        require(set(paths) == {"dataset", "chat_template", "output_dir"}, "Exactly three declared paths required")
        require(
            all(
                type(value) is str and str(Path(value)) == value and Path(value).is_absolute()
                for value in paths.values()
            ),
            "Declared paths must be canonical absolute paths",
        )
        require(
            recipe.get("dataset") == [paths["dataset"]]
            and recipe.get("chat_template") == paths["chat_template"]
            and recipe.get("output_dir") == paths["output_dir"],
            "Recipe paths differ from explicit plan",
        )
        normalized.update(
            dataset=["/inputs/aligned-dataset"],
            chat_template="/inputs/gemma-aligned.jinja",
            output_dir=f"/tmp/ledgerpay-smoke/{RUN_NAME}/checkpoints",
        )
    training_bundle.verify_recipe(canonical(normalized))
    return recipe


def validate_checkpoint_evidence(evidence: dict) -> None:
    """Require exact499/500 saves, unchanged preceding checkpoint and finite recorded metrics."""
    require(isinstance(evidence, dict) and set(evidence) == {"initial", "resumed"}, "Both training phases required")
    for phase in evidence.values():
        require(isinstance(phase, dict) and set(phase) == {"499", "500"}, "Both checkpoint steps required")
        for step, row in phase.items():
            require(set(row) == {"check", "inventory", "metrics"}, "Complete checkpoint evidence required")
            check = row["check"]
            require(
                check.get("passed") is True
                and type(check.get("global_step")) is int
                and check["global_step"] == int(step)
                and type(check.get("tensor_count")) is int
                and check["tensor_count"] == 230
                and check.get("weights_loaded") is False,
                "Checkpoint geometry or completed step differs",
            )
            inventory = row["inventory"]
            require(
                isinstance(inventory, dict)
                and {
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "trainer_state.json",
                    "optimizer.pt",
                    "scheduler.pt",
                    "rng_state.pth",
                }
                <= set(inventory),
                "Exact resume checkpoint inventory incomplete",
            )
            for value in inventory.values():
                require(
                    set(value) == {"bytes", "sha256"}
                    and type(value["bytes"]) is int
                    and value["bytes"] > 0
                    and isinstance(value["sha256"], str)
                    and len(value["sha256"]) == 64
                    and all(c in "0123456789abcdef" for c in value["sha256"]),
                    "Invalid checkpoint file inventory",
                )
            metrics = row["metrics"]
            require(
                metrics.get("passed") is True
                and type(metrics.get("loss_count")) is int
                and metrics["loss_count"] == int(step)
                and type(metrics.get("eval_count")) is int
                and metrics["eval_count"] == int(step) // 100,
                "Finite full-history metrics required",
            )
    require(
        canonical(evidence["initial"]["499"]) == canonical(evidence["resumed"]["499"]),
        "Checkpoint499 changed during exact resume",
    )


def validate_proof(proof: dict, binding: dict, manifest: dict) -> None:
    require(
        proof.get("passed") is True
        and proof.get("contract") == alignment.CONTRACT
        and type(proof.get("schema")) is int
        and proof["schema"] == 1
        and canonical(proof.get("binding")) == canonical(binding)
        and proof.get("native_supervision_context") == "selected_assisted_targets_with_history_only_recovery_actions"
        and proof.get("assisted_user_features_loss_masked") is True,
        "Assisted reconstruction proof or its exact binding differs",
    )
    require(
        proof.get("history_only_recovery_actions_loss_masked") is True
        and binding.get("source_row_sha256_contract") == training_bundle.SOURCE_ROW_HASH_CONTRACT
        and all(
            type(binding.get(key)) is int and binding[key] >= 0
            for key in ("history_only_actions", "history_only_action_occurrences_in_selected_rows")
        )
        and binding["history_only_action_occurrences_in_selected_rows"] >= binding["history_only_actions"],
        "Selected recovery-history supervision binding differs",
    )
    require(
        all(
            proof.get(key) is False
            for key in ("gpu_used", "weights_loaded", "generation_or_scoring_api_calls", "model_quality_validated")
        ),
        "Proof scope differs",
    )
    native, lengths = proof["native_alignment_proof"], proof["length_audit"]
    count = sum(value["row_count"] for value in manifest["splits"].values())
    require(
        native.get("gpu_config_sha256") == binding["config_sha256"]
        and native.get("verifier_sha256") == binding["source_pins"]["native_alignment"]
        and native.get("passed") is True,
        "Native proof binding differs",
    )
    require(
        all(
            native.get(key) is True
            for key in (
                "case_disjoint",
                "historical_turns_unchanged",
                "native_include_marker",
                "production_and_training_prefix_byte_and_token_equal",
            )
        ),
        "Native selected-prefix ownership evidence differs",
    )
    for name, batch_size in (("production_batch", 1), ("padding_batch", 4)):
        batch = native.get(name, {})
        require(
            batch.get("passed") is True
            and type(batch.get("batch_size")) is int
            and batch["batch_size"] == batch_size
            and type(batch.get("decision_rows")) is int
            and batch["decision_rows"] == count
            and type(batch.get("ownership_mismatches")) is int
            and batch["ownership_mismatches"] == 0,
            "Native historical or final-assistant loss ownership differs",
        )
    rows = lengths.get("rows")
    require(
        isinstance(rows, list)
        and len(rows) == count
        and type(lengths.get("decision_rows")) is int
        and lengths["decision_rows"] == count
        and lengths.get("passed") is True
        and lengths.get("config_sha256") == binding["config_sha256"]
        and lengths.get("expected_splits_sha256") == binding["expected_splits_sha256"]
        and lengths.get("rows_sha256") == sha(canonical(rows))
        and all(
            lengths.get(key) is True
            for key in ("all_rows_fit_context", "all_generation_prompts_have_768_token_room", "no_truncation")
        ),
        "All-row length proof differs",
    )
    for row in rows:
        require(
            all(
                type(row.get(key)) is int
                for key in ("row_index", "sequence_tokens", "generation_prompt_tokens", "target_tokens")
            )
            and 0 < row["generation_prompt_tokens"] < row["sequence_tokens"] <= 8192
            and row["generation_prompt_tokens"] + 768 <= 8192
            and 0 < row["target_tokens"] <= 768
            and row["sequence_tokens"] - row["generation_prompt_tokens"] == row["target_tokens"],
            "Length proof contains invalid or truncated decision",
        )
    for split, summary in manifest["splits"].items():
        selected = [row for row in rows if row.get("split") == split]
        require(
            [row["row_index"] for row in selected] == list(range(summary["row_count"]))
            and {row.get("case_id") for row in selected} == set(summary["case_ids"]),
            "Length audit split membership differs",
        )
    require(all(row.get("split") in manifest["splits"] for row in rows), "Unknown length-audit split")
    require(
        canonical(native.get("split_row_counts"))
        == canonical({key: value["row_count"] for key, value in manifest["splits"].items()})
        and canonical(native.get("split_case_counts")) == canonical(binding["split_case_counts"])
        and type(native.get("decision_rows")) is int
        and native["decision_rows"] == count,
        "Native proof row/case scalar counts differ",
    )
    for child in ("length_audit", "native_alignment"):
        receipt = proof.get("child_runs", {}).get(child, {})
        require(
            receipt.get("status") == "passed"
            and type(receipt.get("returncode")) is int
            and receipt["returncode"] == 0
            and receipt.get("timed_out") is False
            and receipt.get("log_limit_exceeded") is False,
            "Native child execution did not pass",
        )


def validate_training(
    reviewed: dict, assisted_manifest: dict, assisted_proof: dict, expected: dict, *, helper_paths: dict | None = None
) -> dict:
    """Admit complete assisted evidence against a previously reviewed immutable source/input plan."""
    recipe, metadata = reviewed["recipe"], reviewed["metadata"]
    validate_recipe(recipe, paths=helper_paths)
    require(canonical(recipe) == canonical(expected["config"]), "Effective recipe differs from reviewed plan")
    require(canonical(metadata.get("source")) == canonical(expected["source"]), "Training source inventory differs")
    require(
        canonical(assisted_manifest) == canonical(expected["assisted_manifest"])
        and canonical(reviewed["alignment_manifest"]) == canonical(expected["native_manifest"]),
        "Actual native/assisted manifests differ from reviewed inputs",
    )
    require(
        metadata.get("assisted_contract") == CONTRACT
        and canonical(metadata.get("assisted_binding")) == canonical(expected["binding"])
        and canonical(metadata.get("alignment_runtime_proof")) == canonical(reviewed["alignment_proof"])
        and canonical(assisted_proof.get("native_alignment_proof")) == canonical(reviewed["alignment_proof"]),
        "Assisted/native proof relationship differs",
    )
    validate_proof(assisted_proof, expected["binding"], assisted_manifest)
    validate_checkpoint_evidence(metadata.get("checkpoint_evidence"))
    build_aligned_training_validator()(reviewed, RUN_NAME)
    return {
        "schema": 1,
        "contract": CONTRACT,
        "passed": True,
        "training_review_sha256": sha(canonical(reviewed)),
        "assisted_manifest_sha256": sha(canonical(assisted_manifest)),
        "assisted_proof_sha256": sha(canonical(assisted_proof)),
        "binding": expected["binding"],
        "model_quality_validated": False,
        "serving_verified": False,
    }


def read_training(directory: Path, expected: dict, *, helper_paths: dict | None = None) -> tuple[dict, dict]:
    """Read bounded raw sidecars and verify their actual bytes before admitting training."""
    values, files = {}, {}
    require(
        directory.is_dir() and not directory.is_symlink() and directory.resolve() == directory.absolute(),
        "Training evidence must use a canonical regular directory",
    )
    for name in SIDECARS:
        path = directory / name
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_size <= 4 * 1024**2,
            "Missing or oversized assisted sidecar",
        )
        raw = path.read_bytes()
        require(len(raw) <= 4 * 1024**2, "Assisted sidecar grew beyond limit")
        files[name] = {"bytes": len(raw), "sha256": sha(raw)}
        values[name] = read_json(raw)
    reviewed = {
        "files": {name: files[name] for name in SIDECARS[:4]},
        "metadata": values["metadata.json"],
        "recipe": values["smoke.yaml"],
        "alignment_manifest": values["alignment-manifest.json"],
        "alignment_proof": values["alignment-proof.json"],
    }
    require(
        canonical(reviewed["metadata"].get("assisted_files"))
        == canonical({name: files[name] for name in SIDECARS[4:]}),
        "Assisted raw sidecar hashes differ",
    )
    return reviewed, validate_training(
        reviewed, values["assisted-manifest.json"], values["assisted-proof.json"], expected, helper_paths=helper_paths
    )


def admit_export(
    provenance_raw: bytes,
    assisted_manifest_raw: bytes,
    assisted_proof_raw: bytes,
    expected: dict,
    *,
    helper_paths: dict | None = None,
) -> dict:
    """Bind a complete stock arithmetic export to the independently admitted assisted training contract."""
    provenance = read_json(provenance_raw)
    reviewed = provenance["plan"]["training_provenance"]
    require(
        type(assisted_manifest_raw) is bytes and type(assisted_proof_raw) is bytes,
        "Exact raw assisted export companions required",
    )
    companions = {"assisted-manifest.json": assisted_manifest_raw, "assisted-proof.json": assisted_proof_raw}
    require(
        canonical(reviewed["metadata"].get("assisted_files"))
        == canonical({name: {"bytes": len(raw), "sha256": sha(raw)} for name, raw in companions.items()}),
        "Export companion raw bytes differ from training metadata",
    )
    receipt = validate_training(
        reviewed, read_json(assisted_manifest_raw), read_json(assisted_proof_raw), expected, helper_paths=helper_paths
    )
    require(
        provenance["plan"].get("arithmetic_audit", {}).get("required") is True,
        "Assisted export requires the complete stock arithmetic audit",
    )
    checkpoint = reviewed["metadata"]["checkpoint_evidence"]["resumed"]["500"]
    require(
        canonical(provenance["plan"].get("checkpoint_inventory", {}).get("files"))
        == canonical(checkpoint["inventory"])
        and canonical(provenance.get("source_checkpoint")) == canonical(checkpoint["check"]),
        "Export source checkpoint differs from actual resumed training bytes/geometry",
    )
    require(verify_aligned_candidate(provenance) == 500, "Assisted export must contain approved checkpoint500")
    return {
        "schema": 1,
        "contract": CONTRACT,
        "passed": True,
        "export_provenance_sha256": sha(provenance_raw),
        "training_admission": receipt,
        "structural_and_tensor_arithmetic_verified": True,
        "numerical_forward_equivalence_established": False,
        "serving_verified": False,
        "model_quality_validated": False,
    }


def verify_export(
    provenance_raw: bytes,
    receipt: dict,
    assisted_manifest_raw: bytes,
    assisted_proof_raw: bytes,
    expected: dict,
    *,
    helper_paths: dict | None = None,
) -> None:
    """Reject generic-only or mismatched assisted admission before the unchanged stock model-copy guard."""
    actual = admit_export(
        provenance_raw, assisted_manifest_raw, assisted_proof_raw, expected, helper_paths=helper_paths
    )
    require(
        canonical(receipt) == canonical(actual), "Assisted export admission or its original provenance bytes differ"
    )
