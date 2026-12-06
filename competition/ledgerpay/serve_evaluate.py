"""Bounded, sequential loopback evaluation of a pinned base and stock-merged checkpoint."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from competition.ledgerpay.datasets import benchmark_scenarios
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.policy import ChatPolicy, RejectRedirects
from competition.ledgerpay.protocol import PROTOCOL_VERSION
from competition.ledgerpay.training_diagnostic import (
    PURPOSE as DEVELOPMENT_PURPOSE,
)
from competition.ledgerpay.training_diagnostic import (
    SEED as DEVELOPMENT_SEED,
)
from competition.ledgerpay.training_diagnostic import (
    check_development_pair,
    development_scenarios,
    verify_frozen_development,
)
from competition.ledgerpay.training_preflight import MODEL, REVISION, check_comparison

SEEDS = (101, 202, 303)
TRAINED_ALIAS = "ledgerpay-trained"
PORT = 19001
URL = f"http://127.0.0.1:{PORT}"
MERGED_MOUNT = Path("/merged")
LEGACY_BENCHMARK = "legacy-v2"
COMPOSITIONAL_BENCHMARK = "ledgerpay-compositional-v1"
COMPOSITIONAL_MANIFEST_SHA256 = "b308ab2f3e729773cefa07826747a9f3dd8a15382270952eea1ad91421a1e05e"
COMPOSITIONAL_SEEDS = (71001, 71002, 71003)
EXECUTION_PROTOCOL_ID = "ledgerpay-compositional-v1-three-pass-v1"
EXECUTION_PROTOCOL_SHA256 = "c8e0f7769748f1cf26d82eced64c878f7ab478d8fce1d4065e85fc4f948c884d"
CANARY_QUESTIONS_SHA256 = "04928cd431f3264b702a0483f5548913d4075266660eb793b49522ea116c96cd"
CANARY_SOURCE_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"


class RuntimeDeadline(RuntimeError):
    pass


def _write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluation_contract(scenarios) -> dict:
    """Identify the complete generated fixtures and the canonical scorer/protocol sources."""
    serialized = json.dumps([asdict(row) for row in scenarios], sort_keys=True, default=sorted)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "scenarios_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        **{
            f"{name}_sha256": _sha(Path(__file__).with_name(f"{name}.py"))
            for name in ("evaluation", "protocol", "domain", "investigation")
        },
    }


def verify_frozen_evaluation(path: Path) -> dict:
    """Reject changes in either generated scenarios, scoring sources, or frozen uploaded files."""
    manifest = json.loads(path.read_text())
    if (
        manifest.get("seeds") != list(SEEDS)
        or manifest.get("case_count") != 72
        or manifest.get("cases_per_seed") != 24
        or manifest.get("protocol_version") != PROTOCOL_VERSION
        or set(manifest.get("contracts", {})) != {str(seed) for seed in SEEDS}
        or set(manifest.get("files", {})) != {"frozen_eval_cases.jsonl", "frozen_eval_fixtures.jsonl"}
    ):
        raise ValueError("Frozen evaluation must identify all 72 cases across the three fixed seeds")
    for name, digest in manifest["files"].items():
        if _sha(path.parent / name) != digest:
            raise ValueError("Frozen evaluation file hash mismatch")
    for seed in SEEDS:
        if evaluation_contract(benchmark_scenarios("eval", seed, 24)) != manifest["contracts"][str(seed)]:
            raise ValueError("Generated fixtures or scorer sources differ from the frozen evaluation")
    return manifest


def compositional_batches(path: Path, execution_path: Path | None) -> tuple[dict, dict, tuple]:
    """Require the prospective same-pool three-pass execution, leaving the original freeze untouched."""
    from competition.ledgerpay.compositional_freeze import load_frozen_compositional  # noqa: PLC0415

    if _sha(path) != COMPOSITIONAL_MANIFEST_SHA256:
        raise ValueError("Compositional manifest differs from the committed untouched final freeze")
    if execution_path is None or execution_path.is_symlink() or _sha(execution_path) != EXECUTION_PROTOCOL_SHA256:
        raise ValueError("Compositional evaluation requires the exact prospective execution protocol")
    manifest, execution = json.loads(path.read_text()), json.loads(execution_path.read_text())
    pool = tuple(case for seed in COMPOSITIONAL_SEEDS for case in load_frozen_compositional(path, seed))
    compact = json.dumps([asdict(case.case) for case in pool], sort_keys=True, separators=(",", ":")).encode()
    contract = evaluation_contract(pool)
    if (
        execution.get("schema") != 1
        or execution.get("execution_protocol_id") != EXECUTION_PROTOCOL_ID
        or execution.get("benchmark_id") != COMPOSITIONAL_BENCHMARK
        or execution.get("model") != MODEL
        or execution.get("revision") != REVISION
        or execution.get("frozen_manifest_sha256") != COMPOSITIONAL_MANIFEST_SHA256
        or execution.get("frozen_files")
        != {"frozen_eval_manifest.json": COMPOSITIONAL_MANIFEST_SHA256, **manifest["files"]}
        or execution.get("frozen_source_sha256") != manifest["source_sha256"]
        or execution.get("fixture_generation_seeds") != list(COMPOSITIONAL_SEEDS)
        or execution.get("inference_seeds") != list(COMPOSITIONAL_SEEDS)
        or len(pool) != 72
        or len({case.case.case_id for case in pool}) != 72
        or execution.get("ordered_case_pool_sha256") != hashlib.sha256(compact).hexdigest()
        or execution.get("ordered_case_ids_sha256")
        != hashlib.sha256(
            json.dumps([case.case.case_id for case in pool], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        or execution.get("contracts") != {str(seed): contract for seed in COMPOSITIONAL_SEEDS}
        or execution.get("inference_passes") != 3
        or execution.get("unique_cases_per_model") != 72
        or execution.get("episodes_per_pass") != 72
        or execution.get("episodes_per_model") != 216
        or execution.get("same_ordered_pool_every_pass") is not True
        or execution.get("maximum_investigation_action_attempts_per_pass") != 216
        or execution.get("maximum_investigation_action_attempts_per_model") != 648
        or execution.get("maximum_total_action_attempts_per_model") != 720
        or execution.get("original_frozen_metadata", {}).get("maximum_action_attempts_per_model") != 216
        or manifest.get("maximum_action_attempts_per_model") != 216
        or execution.get("supersedes_execution_multiplicity_only") is not True
        or execution.get("changes_cases_or_scorer") is not False
        or execution.get("generation") != {"temperature": 0, "max_tokens": 768}
    ):
        raise ValueError(
            "Prospective execution protocol does not describe three matched passes over the frozen72 pool"
        )
    return manifest, execution, tuple((seed, pool) for seed in COMPOSITIONAL_SEEDS)


def verify_compositional_canary(path: Path | None) -> tuple[list[dict], dict]:
    """Keep the existing 24 unique questions, source revision and selection fixed on the new path."""
    if path is None:
        raise ValueError("Compositional final evaluation requires the existing frozen regression canary")
    rows, manifest = verify_regression(path)
    if (
        manifest.get("questions_sha256") != CANARY_QUESTIONS_SHA256
        or _sha(path) != CANARY_QUESTIONS_SHA256
        or manifest.get("source_revision") != CANARY_SOURCE_REVISION
        or manifest.get("source_dataset") != "cais/mmlu"
        or manifest.get("source_path") != "anatomy/test-00000-of-00001.parquet"
        or manifest.get("question_count") != 24
        or manifest.get("selection") != "first_24_rows_in_published_file_order_without_filtering"
    ):
        raise ValueError("Compositional canary must match the pinned existing questions and source revision")
    return rows, manifest


def _volume_descendant(path: Path, trusted_mount: Path) -> Path:
    if (
        not path.is_absolute()
        or not trusted_mount.is_absolute()
        or ".." in path.parts
        or ".." in trusted_mount.parts
        or not path.is_relative_to(trusted_mount)
        or path == trusted_mount
    ):
        raise ValueError("Merged inputs must be lexical descendants of the trusted Volume mount")
    current = trusted_mount
    for component in path.relative_to(trusted_mount).parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("Merged input contains a symlink below the trusted Volume mount")
    canonical_mount, canonical = trusted_mount.resolve(strict=True), path.resolve(strict=True)
    if canonical == canonical_mount or not canonical.is_relative_to(canonical_mount):
        raise ValueError("Merged input escapes the trusted Volume mount")
    return canonical


def build_aligned_training_validator():
    """Return one pure, by-value validator shared by aligned export and serving review."""
    model, revision = MODEL, REVISION

    def validate(reviewed: dict, source_run: str) -> dict:
        if (
            not isinstance(reviewed, dict)
            or set(reviewed) != {"files", "metadata", "recipe", "alignment_proof", "alignment_manifest"}
            or any(not isinstance(value, dict) for value in reviewed.values())
            or not isinstance(source_run, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", source_run)
        ):
            raise ValueError("Aligned review must identify the complete typed training evidence and source run")
        names = {"metadata.json", "smoke.yaml", "alignment-proof.json", "alignment-manifest.json"}
        if set(reviewed["files"]) != names:
            raise ValueError("Aligned review must inventory exactly four training sidecars")
        for entry in reviewed["files"].values():
            if (
                not isinstance(entry, dict)
                or set(entry) != {"bytes", "sha256"}
                or type(entry["bytes"]) is not int
                or not 0 < entry["bytes"] <= 4 * 1024**2
                or not isinstance(entry["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            ):
                raise ValueError("Aligned training sidecar inventory has an invalid size or digest")
        files = reviewed["files"]
        metadata, recipe = reviewed["metadata"], reviewed["recipe"]
        proof, manifest = reviewed["alignment_proof"], reviewed["alignment_manifest"]
        expected = {
            "model_name_or_path": model,
            "model_revision": revision,
            "max_steps": 100,
            "test_size": None,
            "force_chat_template": True,
            "train_on_last_assistant_only": True,
            "train_on_completions_only": True,
            "assistant_message_template": "<|turn>model\n<|channel>thought\n<channel|>",
            "report_to": "none",
            "push_to_hub": False,
            "trust_remote_code": False,
            "lora_r": 16,
            "use_peft": True,
            "bf16": True,
            "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        }
        if any(
            recipe.get(key) != value or type(recipe.get(key)) is not type(value) for key, value in expected.items()
        ):
            raise ValueError("Aligned export requires the pinned 100-step SFT recipe")
        output = Path(recipe.get("output_dir", ""))
        template = Path(recipe.get("chat_template", ""))
        if output.name != "checkpoints" or output.parent.name != source_run or template.name != "gemma-aligned.jinja":
            raise ValueError("Aligned recipe must identify the reviewed source run and template")
        launch = ["halo", "launch", "sft", str(output.parent / "smoke.yaml"), "-n", "1"]
        if (
            metadata.get("status") != "complete"
            or metadata.get("training_verified") is not True
            or metadata.get("method") != "sft-aligned"
            or type(metadata.get("steps")) is not int
            or metadata["steps"] != recipe["max_steps"]
            or metadata.get("commands") != [launch, [*launch, f"--resume_from_checkpoint={output / 'checkpoint-99'}"]]
            or metadata.get("alignment_runtime_proof") != proof
        ):
            raise ValueError("Aligned training completion or resume provenance is invalid")
        splits = manifest.get("splits", {})
        if set(splits) != {"train", "test"}:
            raise ValueError("Aligned manifest must contain exactly train and test")
        counts, case_ids = {}, set()
        for name, split in splits.items():
            ids, hashes = split.get("case_ids"), split.get("source_row_sha256")
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(value, str) and value for value in ids)
                or len(set(ids)) != len(ids)
                or case_ids.intersection(ids)
                or type(split.get("case_count")) is not int
                or split["case_count"] != len(ids)
                or type(split.get("row_count")) is not int
                or split["row_count"] < len(ids)
                or not isinstance(hashes, dict)
                or set(hashes) != set(ids)
                or not all(
                    isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()
                )
            ):
                raise ValueError("Aligned manifest split identity is invalid")
            counts[name] = split["row_count"]
            case_ids.update(ids)
        if (
            type(manifest.get("schema")) is not int
            or manifest["schema"] != 1
            or manifest.get("model") != model
            or manifest.get("revision") != revision
            or manifest.get("datasets_version") != "5.0.1"
            or type(manifest.get("split_seed")) is not int
            or manifest["split_seed"] != 42
            or type(manifest.get("validation_cases")) is not int
            or manifest["validation_cases"] != splits["test"]["case_count"]
            or manifest.get("pristine_template_sha256")
            != "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
            or type(proof.get("schema")) is not int
            or proof["schema"] != 1
            or any(
                proof.get(key) is not True
                for key in (
                    "case_disjoint",
                    "production_and_training_prefix_byte_and_token_equal",
                    "historical_turns_unchanged",
                )
            )
            or proof.get("split_case_counts") != {name: split["case_count"] for name, split in splits.items()}
            or proof.get("passed") is not True
            or proof.get("supervision_contract") != "native_final_assistant_marker_json_terminator"
            or type(proof.get("decision_rows")) is not int
            or proof["decision_rows"] != sum(counts.values())
            or proof.get("split_row_counts") != counts
            or metadata.get("preflight", {}).get("dataset", {}).get("row_count") != sum(counts.values())
            or metadata.get("preflight", {}).get("dataset", {}).get("split_row_counts") != counts
        ):
            raise ValueError("Aligned manifest or actual runtime mask proof is invalid")
        source = metadata.get("source", {})
        source_files = source.get("files", {})
        if (
            source.get("sha256")
            != hashlib.sha256(json.dumps(source_files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        ):
            raise ValueError("Aligned source inventory digest is invalid")
        bindings = {
            "alignment-manifest.json": files["alignment-manifest.json"]["sha256"],
            "source-trajectories.jsonl": manifest.get("source_sha256"),
            "gemma-aligned.jinja": manifest.get("template_sha256"),
        }
        tokenizer = manifest.get("tokenizer_files", {})
        if set(tokenizer) != {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"} or (
            tokenizer.get("chat_template.jinja") != manifest["pristine_template_sha256"]
        ):
            raise ValueError("Aligned pinned tokenizer identity is invalid")
        for digest in [*bindings.values(), *tokenizer.values()]:
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Aligned evidence requires complete SHA256 hashes")
        if any(source_files.get(name, {}).get("sha256") != digest for name, digest in bindings.items()):
            raise ValueError("Aligned source inventory differs from the manifest")
        config_digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        verifier = source_files.get("competition/ledgerpay/training_alignment.py", {}).get("sha256")
        if (
            proof.get("gpu_config_sha256") != config_digest
            or not isinstance(verifier, str)
            or not re.fullmatch(r"[0-9a-f]{64}", verifier)
            or proof.get("verifier_sha256") != verifier
        ):
            raise ValueError("Actual alignment proof is not bound to the reviewed recipe and verifier source")
        proof_assets = proof.get("tokenizer_files")
        if (
            not isinstance(proof_assets, dict)
            or not set(tokenizer) <= set(proof_assets)
            or set(proof_assets) - set(tokenizer) not in (set(), {"config.json"})
            or any(proof_assets.get(name) != digest for name, digest in tokenizer.items())
            or (
                "config.json" in proof_assets
                and proof_assets["config.json"] != "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3"
            )
        ):
            raise ValueError("Actual alignment proof tokenizer assets differ from the pinned training manifest")
        for name, batch_size in (("production_batch", 1), ("padding_batch", 4)):
            batch = proof.get(name)
            if (
                not isinstance(batch, dict)
                or batch.get("passed") is not True
                or type(batch.get("batch_size")) is not int
                or batch["batch_size"] != batch_size
                or type(batch.get("decision_rows")) is not int
                or batch["decision_rows"] != sum(counts.values())
                or type(batch.get("ownership_mismatches")) is not int
                or batch["ownership_mismatches"] != 0
            ):
                raise ValueError("Actual production and padding mask proofs must cover every row without mismatches")
        return reviewed

    return validate


def build_arithmetic_report_validator():
    """Return a pure by-value validator for the explicitly required stock-fold arithmetic proof."""
    source_files = {
        "halo/checkpoint/tools/adapter_stream_merge.py": {
            "bytes": 34145,
            "sha256": "7aa610f17152d637cad846344ccb0d627eeb935cf7d136e40fa2ff49c9f3b6a7",
        },
        "halo/models/peft_adapters.py": {
            "bytes": 12005,
            "sha256": "d4e043ace77cbcec0d166365ae2bfb9a1a7525d6afbdba3d32379085ee13b3d8",
        },
        "peft/tuners/lora/layer.py": {
            "bytes": 136909,
            "sha256": "330c4c3ca13f25421097fb8f1d2f5cb73c1c92ca497a52c9399461f162e8ed1a",
        },
        "peft/utils/other.py": {
            "bytes": 91381,
            "sha256": "ef3a46f386961443cad22ebf9bf767e5574ff710bcdf0c8408a3141f13528762",
        },
    }
    shared_layers = [5, 11, 17, 23, 29]
    expected_targets = {
        f"model.language_model.layers.{layer}.self_attn.{projection}_proj.weight"
        for layer in range(30)
        for projection in ("q", "k", "o", "v")
        if projection != "v" or layer not in shared_layers
    }

    def validate(
        report: dict,
        *,
        model: str,
        revision: str,
        checkpoint_step: int,
        base_receipt_sha256: str,
        structural_snapshot_sha256: str,
    ) -> dict:
        if not isinstance(report, dict):
            raise ValueError("Arithmetic audit report must be a JSON object")

        def digest(value):
            return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None

        if (
            not digest(base_receipt_sha256)
            or not digest(structural_snapshot_sha256)
            or type(checkpoint_step) is not int
            or checkpoint_step < 1
            or type(report.get("schema")) is not int
            or report["schema"] != 1
            or report.get("purpose") != "merge_tensor_arithmetic_audit"
            or report.get("status") != "tensor_arithmetic_verified"
            or report.get("complete") is not True
            or report.get("arithmetic_verified") is not True
            or report.get("model") != model
            or report.get("revision") != revision
            or type(report.get("checkpoint_step")) is not int
            or report["checkpoint_step"] != checkpoint_step
            or report.get("base_integrity_receipt_sha256") != base_receipt_sha256
            or report.get("merge_provenance_sha256") != structural_snapshot_sha256
            or report.get("numerical_forward_equivalence_established") is not False
            or type(report.get("stock_peft_reference_requested")) is not bool
        ):
            raise ValueError("Required arithmetic audit is incomplete or belongs to different reviewed inputs")
        counts = {
            "adapter_tensors_consumed": 230,
            "adapted_projection_count": 115,
            "unadapted_tensor_count": 898,
            "tensor_count": 1013,
        }
        if any(type(report.get(key)) is not int or report[key] != value for key, value in counts.items()):
            raise ValueError("Arithmetic audit tensor and adapter coverage changed")
        identity = report.get("source_identity")
        if (
            not isinstance(identity, dict)
            or set(identity) != {"verified", "versions", "files"}
            or identity.get("verified") is not True
            or identity.get("versions") != {"halo": "1.3.0", "peft": "0.22.0"}
            or identity.get("files") != source_files
        ):
            raise ValueError("Arithmetic audit did not verify the pinned Halo and PEFT implementation sources")
        alias = report.get("alias_scope")
        if (
            not isinstance(alias, dict)
            or type(alias.get("num_kv_shared_layers")) is not int
            or alias["num_kv_shared_layers"] != 0
            or alias.get("attention_k_eq_v") is not True
            or alias.get("full_attention_k_used_as_v_layers") != shared_layers
            or any(type(value) is not int for value in alias["full_attention_k_used_as_v_layers"])
            or alias.get("inference_alias_execution_verified") is not False
        ):
            raise ValueError(
                "Arithmetic audit changed the pinned five-layer K-equals-V geometry or claimed inference proof"
            )
        rows = report.get("rows")
        if not isinstance(rows, list) or len(rows) != 1013:
            raise ValueError("Arithmetic audit must retain every tensor result")
        keys, targets, adapters, unadapted = set(), set(), set(), 0
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("key"), str)
                or not row["key"]
                or row["key"] in keys
                or row.get("bitwise_equal") is not True
                or not digest(row.get("base_sha256"))
                or not digest(row.get("merged_sha256"))
                or not isinstance(row.get("shape"), list)
                or any(type(size) is not int or size < 0 for size in row["shape"])
                or not isinstance(row.get("dtype"), str)
                or row["dtype"]
                not in {"BOOL", "U8", "I8", "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "I64", "U64", "F64"}
            ):
                raise ValueError("Arithmetic audit contains a missing, duplicate or mismatched tensor result")
            keys.add(row["key"])
            elements = math.prod(row["shape"])
            if row.get("kind") == "unadapted":
                if (
                    row["key"] in expected_targets
                    or type(row.get("elements")) is not int
                    or row["elements"] != elements
                    or row["base_sha256"] != row["merged_sha256"]
                ):
                    raise ValueError("An unadapted tensor changed or hides an adapter target")
                unadapted += 1
                continue
            expected_keys = {
                half: "base_model.model." + row["key"].removesuffix(".weight") + f".lora_{half}.weight"
                for half in ("A", "B")
            }
            if (
                row.get("kind") != "adapted"
                or row["key"] not in expected_targets
                or row.get("adapter_keys") != expected_keys
                or row.get("analytic_bitwise_equal") is not True
                or row.get("finite") is not True
                or row.get("dtype") != "BF16"
                or len(row["shape"]) != 2
                or not all(size > 0 for size in row["shape"])
                or elements * 4 > 128 * 1024**2
                or type(row.get("scaling")) not in (int, float)
                or row["scaling"] != 2.0
                or not digest(row.get("expected_sha256"))
                or row["expected_sha256"] != row["merged_sha256"]
                or type(row.get("max_abs_stored_dtype_error")) not in (int, float)
                or row["max_abs_stored_dtype_error"] != 0
                or row.get("stock_peft_bitwise_equal") is not None
                and type(row["stock_peft_bitwise_equal"]) is not bool
            ):
                raise ValueError("An adapted tensor failed the exact analytic stock-fold criterion")
            for field in ("stored_update_nonzero_elements", "float32_delta_nonzero_elements"):
                if type(row.get(field)) is not int or not 0 <= row[field] <= elements:
                    raise ValueError("Adapted update counts are invalid")
            maximum = row.get("float32_delta_absmax")
            if type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum < 0:
                raise ValueError("Adapted update magnitude is invalid")
            targets.add(row["key"])
            adapters.update(expected_keys.values())
        if targets != expected_targets or len(adapters) != 230 or unadapted != 898:
            raise ValueError("Arithmetic audit does not cover all 115 projections and 230 adapter tensors")
        return report

    return validate


def verify_required_arithmetic(provenance: dict) -> dict | None:
    """Validate the strong arithmetic flag and embedded report; no files or model tensors are loaded."""
    plan = provenance.get("plan", {})
    required = plan.get("arithmetic_audit")
    if required is None:
        return None
    if not isinstance(required, dict) or type(required.get("required")) is not bool:
        raise ValueError("Arithmetic requirement must be an explicit boolean")
    if required["required"] is False:
        return None
    audit = provenance.get("arithmetic_audit")
    if (
        provenance.get("status") != "complete"
        or provenance.get("arithmetic_verified") is not True
        or not isinstance(audit, dict)
        or audit.get("passed") is not True
        or audit.get("report_file") != "arithmetic-audit.json"
        or audit.get("structural_snapshot_file") != "pre-arithmetic-provenance.json"
        or audit.get("source_preflight_file") != "arithmetic-source-preflight.json"
    ):
        raise ValueError("A required arithmetic audit cannot be replaced by a structural or pre-audit snapshot")
    for field in ("report_sha256", "structural_snapshot_sha256", "source_preflight_sha256"):
        if not isinstance(audit.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", audit[field]):
            raise ValueError("Required arithmetic sidecars need complete raw-byte SHA256 receipts")
    try:
        receipt_sha = required["inputs"]["base_integrity_review"]["sha256"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Required arithmetic audit must bind the reviewed public-base receipt") from exc
    return build_arithmetic_report_validator()(
        audit.get("report"),
        model=MODEL,
        revision=REVISION,
        checkpoint_step=100,
        base_receipt_sha256=receipt_sha,
        structural_snapshot_sha256=audit["structural_snapshot_sha256"],
    )


def verify_arithmetic_sidecars(
    provenance_path: Path, provenance: dict, source: Path, trusted_mount: Path | None = None
) -> None:
    """Verify required audit sidecars and the tensor-key index before any weight file copy."""
    report = verify_required_arithmetic(provenance)
    if report is None:
        return
    audit = provenance["arithmetic_audit"]
    documents = {}
    for kind in ("report", "structural_snapshot", "source_preflight"):
        path = provenance_path.parent / audit[kind + "_file"]
        if trusted_mount is not None:
            path = _volume_descendant(path, trusted_mount.resolve(strict=True))
        if (
            path.is_symlink()
            or path.resolve() != path
            or not path.is_file()
            or not 0 < path.stat().st_size <= 10_000_000
        ):
            raise ValueError("Required arithmetic sidecar path or raw-byte hash differs from the reviewed export")
        with path.open("rb") as stream:
            raw = stream.read(10_000_001)
        if not 0 < len(raw) <= 10_000_000 or hashlib.sha256(raw).hexdigest() != audit[kind + "_sha256"]:
            raise ValueError("Required arithmetic sidecar raw-byte hash differs from the reviewed export")
        documents[kind] = json.loads(raw)
    snapshot, preflight = documents["structural_snapshot"], documents["source_preflight"]
    if (
        documents["report"] != report
        or not isinstance(snapshot, dict)
        or snapshot.get("status") != "structural_snapshot"
        or snapshot.get("purpose") != "pre_arithmetic_structural_snapshot"
        or snapshot.get("arithmetic_verified") is not False
        or "arithmetic_audit" in snapshot
        or any(snapshot.get(key) != provenance.get(key) for key in ("plan", "source_checkpoint", "merged"))
    ):
        raise ValueError("Arithmetic report or structural snapshot differs from the final reviewed export")
    if (
        not isinstance(preflight, dict)
        or type(preflight.get("schema")) is not int
        or preflight["schema"] != 1
        or preflight.get("purpose") != "merge_arithmetic_source_preflight"
        or preflight.get("status") != "source_identity_verified"
        or preflight.get("arithmetic_verified") is not False
        or preflight.get("numerical_forward_equivalence_established") is not False
        or preflight.get("source_identity") != report["source_identity"]
    ):
        raise ValueError("Arithmetic source preflight differs from the actual full audit implementation identity")
    index_path = source / "model.safetensors.index.json"
    expected = provenance.get("merged", {}).get("files", {}).get("model.safetensors.index.json", {})
    if (
        index_path.is_symlink()
        or not index_path.is_file()
        or index_path.stat().st_size != expected.get("bytes")
        or _sha(index_path) != expected.get("sha256")
    ):
        raise ValueError("Arithmetic tensor-key coverage must use the reviewed merged index")
    index = json.loads(index_path.read_text())
    if (
        not isinstance(index, dict)
        or not isinstance(index.get("weight_map"), dict)
        or set(index["weight_map"]) != {row["key"] for row in report["rows"]}
    ):
        raise ValueError("Arithmetic audit tensor keys differ from the reviewed merged model index")


def verify_aligned_candidate(provenance: dict) -> None:
    """Require the explicitly reviewed completed aligned SFT100 checkpoint and validator bytes."""
    if not isinstance(provenance, dict) or not isinstance(provenance.get("plan"), dict):
        raise ValueError("Aligned candidate requires complete export provenance")
    plan = provenance["plan"]
    checkpoint = provenance.get("source_checkpoint", {})
    source_run = plan.get("source_run")
    if (
        provenance.get("status") != "complete"
        or plan.get("model") != MODEL
        or plan.get("revision") != REVISION
        or plan.get("method") != "sft-aligned"
        or type(plan.get("expected_step")) is not int
        or plan["expected_step"] != 100
        or plan.get("source_checkpoint") != f"/source/{source_run}/checkpoint-100"
        or plan.get("export_ready") is not True
        or not isinstance(checkpoint, dict)
        or checkpoint.get("passed") is not True
        or type(checkpoint.get("global_step")) is not int
        or checkpoint["global_step"] != 100
        or plan.get("aligned_validator_source_sha256") != _sha(Path(__file__))
    ):
        raise ValueError("Compositional candidate must be a reviewed pinned aligned checkpoint-100 export")
    expected_plan = {key: value for key, value in plan.items() if key != "sha256"}
    if (
        plan.get("sha256")
        != hashlib.sha256(json.dumps(expected_plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    ):
        raise ValueError("Aligned export plan digest is invalid")
    build_aligned_training_validator()(plan.get("training_provenance"), source_run)
    inventory = plan.get("checkpoint_inventory", {})
    files = inventory.get("files", {})
    if (
        not isinstance(files, dict)
        or not {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"} <= files.keys()
        or inventory.get("sha256") != hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    ):
        raise ValueError("Aligned candidate checkpoint review inventory is incomplete")
    for entry in files.values():
        if (
            not isinstance(entry, dict)
            or set(entry) != {"bytes", "sha256"}
            or type(entry["bytes"]) is not int
            or not 0 < entry["bytes"] <= 2 * 1024**3
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("Aligned candidate checkpoint inventory has an invalid size or digest")

    verify_required_arithmetic(provenance)


def copy_verified_model(
    source: Path,
    provenance_path: Path,
    destination: Path,
    *,
    trusted_mount: Path | None = None,
    checkpoint_mode: str = "sft",
) -> dict:
    """Copy only inventoried merged weights to local scratch and verify every copied byte."""
    if trusted_mount is not None:
        source = _volume_descendant(source, trusted_mount)
        provenance_path = _volume_descendant(provenance_path, trusted_mount)
    if provenance_path.is_symlink() or provenance_path.resolve() != provenance_path or not provenance_path.is_file():
        raise ValueError("Merged provenance must be a regular local file")
    provenance = json.loads(provenance_path.read_text())
    if checkpoint_mode not in ("sft", "sft-aligned"):
        raise ValueError("Select the legacy SFT20 or explicitly aligned SFT100 checkpoint mode")
    if checkpoint_mode == "sft-aligned":
        verify_aligned_candidate(provenance)
    expected_step = 100 if checkpoint_mode == "sft-aligned" else 20
    plan, merged = provenance.get("plan", {}), provenance.get("merged", {})
    files = merged.get("files", {})
    if (
        provenance.get("status") != "complete"
        or plan.get("model") != MODEL
        or plan.get("revision") != REVISION
        or merged.get("structural_verified") is not True
        or provenance.get("source_checkpoint", {}).get("passed") is not True
        or provenance.get("source_checkpoint", {}).get("global_step") != expected_step
        or not plan.get("checkpoint_inventory", {}).get("files")
        or not isinstance(files, dict)
        or not {"config.json", "model.safetensors.index.json", "tokenizer.json"} <= files.keys()
        or any(
            Path(name).name.startswith("adapter_") and name != "original_adapter_config/adapter_config.json"
            for name in files
        )
        or source.is_symlink()
        or source.resolve() != source
        or not source.is_dir()
        or destination.exists()
    ):
        raise ValueError("A complete stock-merged pinned Gemma model and checkpoint provenance are required")
    if checkpoint_mode == "sft-aligned":
        verify_arithmetic_sidecars(provenance_path, provenance, source, trusted_mount)
    sidecar = files.get("original_adapter_config/adapter_config.json")
    if sidecar is not None and sidecar != plan["checkpoint_inventory"]["files"].get("adapter_config.json"):
        raise ValueError("Original adapter configuration differs from the reviewed checkpoint")
    actual = set()
    for item in source.rglob("*"):
        if item.is_symlink() or not (item.is_file() or item.is_dir()):
            raise ValueError("Merged model contains a symlink or special file")
        if item.is_file():
            actual.add(str(item.relative_to(source)))
    if actual != set(files):
        raise ValueError("Merged file tree differs from the export inventory")
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "gemma4" or config.get("architectures") != ["Gemma4ForConditionalGeneration"]:
        raise ValueError("Merged architecture differs from the pinned Gemma model")
    total = 0
    for name, record in files.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not isinstance(record, dict)
            or type(record.get("bytes")) is not int
            or record["bytes"] <= 0
            or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")))
        ):
            raise ValueError("Invalid merged file inventory entry")
        total += record["bytes"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < 2 * total + 10 * 1024**3:
        raise ValueError("Local scratch needs space for merged weights, the pinned base, and runtime outputs")
    destination.mkdir()
    for name, record in files.items():
        item, target = source / name, destination / name
        if item.stat().st_size != record["bytes"]:
            raise ValueError("Merged source size differs from export provenance")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)
        if target.stat().st_size != record["bytes"] or _sha(target) != record["sha256"]:
            raise ValueError("Copied merged weights differ from export provenance")
    return {
        "provenance_sha256": _sha(provenance_path),
        "export_provenance": provenance,
        "source_model": str(source),
        "source_provenance": str(provenance_path),
        "trusted_mount": str(trusted_mount) if trusted_mount is not None else None,
        "local_model": str(destination),
        "copied_files": files,
        "copied_bytes": total,
    }


def server_command(model: str, alias: str) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--tokenizer",
        MODEL,
        "--tokenizer-revision",
        REVISION,
        "--served-model-name",
        alias,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "8192",
        "--gpu-memory-utilization",
        "0.9",
        "--moe-backend",
        "triton",
        "--seed",
        "0",
        "--generation-config",
        "vllm",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
        "--no-enable-log-requests",
    ]
    if model == MODEL:
        command.extend(["--revision", REVISION])
    return command


def server_environment(scratch: Path) -> dict:
    environment = {
        key: value for key, value in os.environ.items() if not re.search(r"(?:TOKEN|SECRET|API_KEY|CREDIT_CODE)", key)
    }
    paths = environment.get("PYTHONPATH", "").split(":")
    if environment.get("VLLM_SERVER_DEV_MODE") != "1":
        raise ValueError("Private loopback identity verification requires the server-info route")
    if paths[:2] != ["/opt/vllm_patches", "/opt/nccl_compat"]:
        raise ValueError("Preserve the pinned image PYTHONPATH patches and NCCL compatibility shim")
    if "/inputs" not in paths:
        paths.append("/inputs")
    environment.update(
        PYTHONPATH=":".join(paths),
        HF_HOME=str(scratch / "cache"),
        HF_HUB_CACHE=str(scratch / "cache/hub"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    return environment


def _get(path: str) -> dict:
    with build_opener(ProxyHandler({}), RejectRedirects()).open(Request(URL + path), timeout=30) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise ValueError("Serving identity response must be a JSON object")
    return value


def verify_server_identity(models: dict, version: dict, info: dict, alias: str, root: str) -> None:
    """Check the stock API model root and documented image identity before any evaluation request."""
    data = models.get("data")
    identity = info.get("vllm_env", {}).get("VLLM_HALO_PATCHES", "")
    config = info.get("vllm_config", {})
    model = config.get("model_config", {})
    if (
        version.get("version") != "0.32.0"
        or not isinstance(identity, str)
        or not identity.startswith("0.32.0|")
        or len(identity) <= len("0.32.0|")
        or not isinstance(data, list)
        or len(data) != 1
        or data[0].get("id") != alias
        or data[0].get("root") != root
        or data[0].get("parent") is not None
        or model.get("model") != root
        or model.get("tokenizer") != MODEL
        or model.get("tokenizer_revision") != REVISION
        or (root == MODEL and model.get("revision") != REVISION)
        or model.get("dtype") not in ("bfloat16", "torch.bfloat16")
        or model.get("max_model_len") != 8192
        or model.get("quantization") is not None
        or config.get("lora_config")
        or config.get("kernel_config", {}).get("moe_backend") != "triton"
    ):
        raise ValueError("Serving version, image patches, model alias, or model root differs from the launched model")


def _port_open() -> bool:
    with socket.socket() as connection:
        connection.settimeout(0.2)
        return connection.connect_ex(("127.0.0.1", PORT)) == 0


def stop_process_group(process: subprocess.Popen, grace_seconds: float = 10) -> None:
    """Terminate the whole owned process group, including workers after the leader exits."""
    try:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=max(1, grace_seconds))


@contextmanager
def running_server(model: str, alias: str, output: Path, environment: dict, image_id: str):
    if _port_open():
        raise ValueError("Loopback serving port is already occupied")
    command = server_command(model, alias)
    identity = {
        "alias": alias,
        "model_root": model,
        "image_id": image_id,
        "command": command,
        "vllm_version": importlib.metadata.version("vllm"),
        "ready": False,
        "stopped": False,
    }
    if identity["vllm_version"] != "0.32.0":
        raise ValueError("This runtime requires the pinned vLLM 0.32.0 image")
    phase = "trained" if alias == TRAINED_ALIAS else "base"
    identity_path = output / f"serving-identity-{phase}.json"
    process = None
    with (output / f"server-{phase}.log").open("wb") as log:
        try:
            process = subprocess.Popen(
                command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            identity["pid"] = process.pid
            _write(identity_path, identity)
            deadline = time.monotonic() + 600
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Serving process exited before readiness")
                if time.monotonic() >= deadline:
                    raise RuntimeDeadline("Serving readiness exceeded 600 seconds")
                try:
                    models = _get("/v1/models")
                except OSError:
                    time.sleep(1)
                    continue
                version, info = _get("/version"), _get("/server_info?config_format=json")
                identity.update(models=models, server_version=version, server_info=info)
                verify_server_identity(models, version, info, alias, model)
                identity["ready"] = True
                _write(identity_path, identity)
                break
            yield identity
        finally:
            if process is not None:
                stop_process_group(process)
                identity.update(stopped=True, returncode=process.returncode)
            _write(identity_path, identity)
            if _port_open():
                raise RuntimeError("Serving workers retained the loopback port after process-group cleanup")


@contextmanager
def bounded_runtime(seconds: int):
    if type(seconds) is not int or not 1 <= seconds <= 3300:
        raise ValueError("Runtime deadline must be between one and 3300 seconds")

    def expired(signum, frame):
        raise RuntimeDeadline("Global serving evaluation deadline reached")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def verify_regression(path: Path) -> tuple[list[dict], dict]:
    manifest = json.loads(path.with_name("manifest.json").read_text())
    if manifest.get("questions_sha256") != _sha(path):
        raise ValueError("Regression canary differs from its frozen manifest")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 24 or len({row.get("id") for row in rows}) != 24:
        raise ValueError("Regression canary must contain exactly 24 distinct frozen questions")
    for row in rows:
        if (
            not isinstance(row.get("id"), str)
            or not row["id"]
            or not isinstance(row.get("question"), str)
            or not row["question"]
            or not isinstance(row.get("choices"), list)
            or len(row["choices"]) != 4
            or not all(isinstance(choice, str) and choice for choice in row["choices"])
            or type(row.get("answer")) is not int
            or not 0 <= row["answer"] <= 3
        ):
            raise ValueError("Malformed regression canary question")
    return rows, manifest


def _verify_trace_models(traces, alias: str) -> None:
    if any(trace["returned_model"] != alias for trace in traces if trace["error_type"] is None):
        raise ValueError("A completed model response identified a different serving alias")


def evaluate_regression(
    rows: list[dict],
    alias: str,
    seed: int,
    *,
    base_url: str | None = None,
    api_key_env: str = "",
    verify_alias: bool = True,
    on_interrupted: Callable[[dict], None] | None = None,
) -> dict:
    policy = ChatPolicy(
        base_url or URL + "/v1", alias, api_key_env=api_key_env, seed=seed, request_limit=24, max_output_tokens=8
    )
    outcomes = []

    def snapshot() -> dict:
        return {
            "scope": "24_question_MMLU_anatomy_canary_not_full_MMLU",
            "model": alias,
            "seed": seed,
            "case_count": len(rows),
            "correct_count": sum(row["correct"] for row in outcomes),
            "accuracy": sum(row["correct"] for row in outcomes) / len(rows),
            "failure_count": sum(row["failure"] is not None for row in outcomes),
            "grading": "exact_single_ABCD_letter_after_whitespace_strip; all_failures_in_denominator",
            "cases": outcomes,
            "request_traces": list(policy.request_traces),
            "usage": policy.usage,
        }

    try:
        for row in rows:
            options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
            messages = [
                {
                    "role": "user",
                    "content": f"{row['question']}\n{options}\nReply with exactly one letter: A, B, C, or D.",
                }
            ]
            response, error = None, None
            try:
                response = policy.complete(messages, case_id=row["id"])
            except (ValueError, OSError) as exc:
                error = type(exc).__name__
            answer = response.strip() if response is not None else None
            valid = answer in ("A", "B", "C", "D")
            outcomes.append(
                {
                    "id": row["id"],
                    "expected_answer_index": row["answer"],
                    "expected_letter": "ABCD"[row["answer"]],
                    "response": response,
                    "valid_letter": valid,
                    "correct": valid and answer == "ABCD"[row["answer"]],
                    "failure": error if error else (None if valid else "invalid_letter"),
                }
            )
        if verify_alias:
            _verify_trace_models(policy.request_traces, alias)
        return snapshot()
    except BaseException as exc:
        if on_interrupted is not None:
            partial = snapshot()
            partial.update(
                status="interrupted",
                complete=False,
                planned_case_count=len(rows),
                case_count=len(outcomes),
                completed_case_count=len(outcomes),
                unscored_case_count=len(rows) - len(outcomes),
                accuracy=None,
                interruption={"type": type(exc).__name__},
            )
            on_interrupted(partial)
        raise


def interrupted_canary_writer(path: Path, completed_seeds: list[dict]) -> Callable[[dict], None]:
    """Keep prior completed seeds and exact current outcomes/traces without claiming a final score."""

    def write(partial: dict) -> None:
        seeds = [*completed_seeds, partial]
        planned = partial["planned_case_count"] * 3
        measured = sum(row["case_count"] for row in seeds)
        _write(
            path,
            {
                "scope": "24_unique_question_canary_repeated_at_three_seeds_not_full_MMLU",
                "status": "interrupted",
                "complete": False,
                "unique_question_count": partial["planned_case_count"],
                "planned_episode_count": planned,
                "completed_seed_count": len(completed_seeds),
                "interrupted_seed": partial["seed"],
                "seeds": seeds,
                "episode_count": measured,
                "unscored_episode_count": planned - measured,
                "correct_count": sum(row["correct_count"] for row in seeds),
                "failure_count": sum(row["failure_count"] for row in seeds),
                "accuracy": None,
            },
        )

    return write


def base_inventory(scratch: Path) -> dict:
    root = scratch / "cache/hub/models--google--gemma-4-26B-A4B-it/snapshots" / REVISION
    index = json.loads((root / "model.safetensors.index.json").read_text())
    names = set(index["weight_map"].values()) | {"model.safetensors.index.json", "config.json", "tokenizer.json"}
    names.update(name for name in ("tokenizer_config.json", "chat_template.jinja") if (root / name).is_file())
    if any(Path(name).name != name for name in names):
        raise ValueError("Pinned base index has an unsafe shard name")
    return {
        "model": MODEL,
        "revision": REVISION,
        "snapshot": str(root),
        "files": {
            name: {"bytes": (root / name).stat().st_size, "sha256": _sha(root / name)} for name in sorted(names)
        },
    }


def run(args) -> dict:
    purpose = getattr(args, "purpose", "final_evaluation")
    if purpose not in ("final_evaluation", DEVELOPMENT_PURPOSE):
        raise ValueError("Select final evaluation or explicitly non-final training-family development")
    development = purpose == DEVELOPMENT_PURPOSE
    benchmark = getattr(args, "benchmark", LEGACY_BENCHMARK)
    if benchmark not in (LEGACY_BENCHMARK, COMPOSITIONAL_BENCHMARK) or (development and benchmark != LEGACY_BENCHMARK):
        raise ValueError("Select the legacy development/final path or the explicit compositional final benchmark")
    compositional = benchmark == COMPOSITIONAL_BENCHMARK
    candidate_method = getattr(args, "candidate_method", "sft")
    if candidate_method not in ("sft", "sft-aligned") or (compositional and candidate_method != "sft-aligned"):
        raise ValueError("Select the legacy SFT20 or explicit aligned SFT100 candidate; new final requires aligned")
    if development and args.regression_jsonl is not None:
        raise ValueError("Training-family development cannot include a regression canary")
    output, scratch = args.output, args.scratch_root
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a new output directory so partial reports cannot be mistaken for a complete run")
    status = {
        "status": "running",
        "comparison_complete": False,
        "reports": [],
        "image_id": args.image_id,
        "global_deadline_seconds": args.global_deadline_seconds,
        "base_model": MODEL,
        "revision": REVISION,
        "trained_model": TRAINED_ALIAS,
    }
    if candidate_method == "sft-aligned":
        status.update(candidate_method=candidate_method, expected_checkpoint_step=100)
    if compositional:
        status.update(benchmark=benchmark)
    if development:
        status.update(purpose=DEVELOPMENT_PURPOSE, not_valid_final_score=True)
    _write(output / "summary.json", status)
    try:
        with bounded_runtime(args.global_deadline_seconds):
            if not re.search(r"@sha256:[0-9a-f]{64}$", args.image_id):
                raise ValueError("Record the exact digest-pinned serving image")
            if scratch.exists():
                raise ValueError("Use a fresh local scratch directory")
            scratch.mkdir(parents=True)
            status["frozen_manifest_sha256"] = _sha(args.frozen_eval_manifest)
            if development:
                status["frozen_evaluation"] = verify_frozen_development(args.frozen_eval_manifest)
                batches = ((DEVELOPMENT_SEED, development_scenarios()),)
                contracts = {str(seed): evaluation_contract(cases) for seed, cases in batches}
            elif compositional:
                status["frozen_evaluation"], status["execution_protocol"], batches = compositional_batches(
                    args.frozen_eval_manifest, getattr(args, "execution_protocol", None)
                )
                status["execution_protocol_sha256"] = _sha(args.execution_protocol)
                contracts = status["execution_protocol"]["contracts"]
            else:
                status["frozen_evaluation"] = verify_frozen_evaluation(args.frozen_eval_manifest)
                batches = tuple((seed, benchmark_scenarios("eval", seed, 24)) for seed in SEEDS)
                contracts = status["frozen_evaluation"]["contracts"]
            regression = (
                verify_compositional_canary(args.regression_jsonl)
                if compositional
                else verify_regression(args.regression_jsonl)
                if args.regression_jsonl
                else None
            )
            if regression:
                status["regression_manifest"] = regression[1]
            status["merged_model"] = copy_verified_model(
                args.merged_model,
                args.merge_provenance,
                scratch / "merged",
                trusted_mount=MERGED_MOUNT,
                **({"checkpoint_mode": "sft-aligned"} if candidate_method == "sft-aligned" else {}),
            )
            os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
            os.environ["no_proxy"] = os.environ["NO_PROXY"]
            environment = server_environment(scratch)
            paths = {"base": [], "trained": []}
            for phase, model, alias in (("base", MODEL, MODEL), ("trained", str(scratch / "merged"), TRAINED_ALIAS)):
                status["phase"] = phase
                _write(output / "summary.json", status)
                with running_server(model, alias, output, environment, args.image_id):
                    if phase == "base":
                        _write(output / "base-model-inventory.json", base_inventory(scratch))
                    for seed, cases in batches:
                        policy = ChatPolicy(
                            URL + "/v1", alias, seed=seed, request_limit=3 * len(cases), max_output_tokens=768
                        )
                        try:
                            report = evaluate_model(cases, policy)
                        except BaseException:
                            _write(
                                output / f"{phase}-seed{seed}-interrupted.json",
                                {
                                    "status": "interrupted",
                                    "planned_case_count": len(cases),
                                    "request_traces": list(policy.request_traces),
                                    "usage": policy.usage,
                                },
                            )
                            raise
                        report.update(seed=seed, split="train" if development else "eval")
                        if compositional:
                            report["benchmark"] = benchmark
                        if development:
                            report.update(purpose=DEVELOPMENT_PURPOSE, not_valid_final_score=True)
                        path = output / f"{phase}-seed{seed}.json"
                        _write(path, report)
                        _verify_trace_models(report["request_traces"], alias)
                        if report["evaluation_contract"] != contracts[str(seed)]:
                            raise ValueError("Evaluation report no longer matches the frozen contract")
                        paths[phase].append(path)
                        status["reports"].append(path.name)
                        _write(output / "summary.json", status)
                    if regression:
                        canaries = []
                        for seed in COMPOSITIONAL_SEEDS if compositional else SEEDS:
                            canaries.append(
                                evaluate_regression(
                                    regression[0],
                                    alias,
                                    seed,
                                    **(
                                        {
                                            "verify_alias": False,
                                            "on_interrupted": interrupted_canary_writer(
                                                output / f"{phase}-regression-interrupted.json", canaries
                                            ),
                                        }
                                        if compositional
                                        else {}
                                    ),
                                )
                            )
                            _write(
                                output / f"{phase}-regression.json",
                                {
                                    "scope": "24_unique_question_canary_repeated_at_three_seeds_not_full_MMLU",
                                    "unique_question_count": 24,
                                    "planned_episode_count": 72,
                                    "complete": len(canaries) == 3,
                                    "seeds": canaries,
                                    "episode_count": sum(row["case_count"] for row in canaries),
                                    "correct_count": sum(row["correct_count"] for row in canaries),
                                    "failure_count": sum(row["failure_count"] for row in canaries),
                                },
                            )
                            if compositional:
                                _verify_trace_models(canaries[-1]["request_traces"], alias)
            if development:
                comparison = check_development_pair(
                    json.loads(paths["base"][0].read_text()),
                    json.loads(paths["trained"][0].read_text()),
                    TRAINED_ALIAS,
                )
            else:
                comparison = check_comparison(paths["base"], paths["trained"], MODEL, TRAINED_ALIAS)
            if compositional:
                comparison.update(
                    benchmark=benchmark,
                    execution_protocol_id=EXECUTION_PROTOCOL_ID,
                    case_count_per_model=216,
                    unique_case_count_per_model=72,
                    inference_pass_count=3,
                    points=[
                        {
                            "seed": seed,
                            **{
                                phase: {
                                    "case_count": report["case_count"],
                                    "success_count": sum(row["task_success"] for row in report["cases"]),
                                    "failure_count": report["aggregate"]["failure_count"],
                                    "task_success_rate": report["aggregate"]["task_success_rate"],
                                }
                                for phase, report in (
                                    ("base", json.loads(base.read_text())),
                                    ("trained", json.loads(trained.read_text())),
                                )
                            },
                        }
                        for seed, base, trained in zip(
                            COMPOSITIONAL_SEEDS, paths["base"], paths["trained"], strict=True
                        )
                    ],
                )
            _write(output / "comparison.json", comparison)
            status.update(status="complete", comparison_complete=True, comparison=comparison)
    except BaseException as exc:
        status.update(status="failed", failure={"type": type(exc).__name__, "message": str(exc)[:1000]})
        _write(output / "summary.json", status)
        raise
    _write(output / "summary.json", status)
    return status


def score_single(args) -> dict:
    """Score one already-served model; endpoint weight identity is deliberately unverified."""
    if args.benchmark != COMPOSITIONAL_BENCHMARK:
        raise ValueError("Single-model scoring requires explicit compositional benchmark selection")
    manifest, execution, batches = compositional_batches(args.frozen_eval_manifest, args.execution_protocol)
    regression = verify_compositional_canary(args.regression_jsonl)
    # Validate endpoint and credential destination before creating any outputs or making requests.
    ChatPolicy(args.base_url, args.model, api_key_env=args.api_key_env, request_limit=216)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Single-model scoring requires a fresh output directory")
    summary = {
        "status": "running",
        "benchmark": args.benchmark,
        "model": args.model,
        "serving_identity_verified": False,
        "comparison_complete": False,
        "scope": "Single already-served model; endpoint/weight provenance unverified; no training or server launch.",
        "frozen_manifest_sha256": _sha(args.frozen_eval_manifest),
        "frozen_evaluation": manifest,
        "execution_protocol": execution,
        "execution_protocol_sha256": _sha(args.execution_protocol),
        "reports": [],
        "regression_manifest": regression[1],
        "request_parameters": {"temperature": 0, "max_tokens": 768},
        "maximum_investigation_attempts": 648,
        "maximum_canary_attempts": 72,
        "maximum_total_action_attempts": 720,
    }
    _write(args.output / "summary.json", summary)
    try:
        with bounded_runtime(args.global_deadline_seconds):
            canaries, points = [], []
            for seed, cases in batches:
                policy = ChatPolicy(
                    args.base_url,
                    args.model,
                    api_key_env=args.api_key_env,
                    seed=seed,
                    request_limit=3 * len(cases),
                    max_output_tokens=768,
                )
                try:
                    report = evaluate_model(cases, policy)
                except BaseException:
                    _write(
                        args.output / f"model-seed{seed}-interrupted.json",
                        {
                            "status": "interrupted",
                            "planned_case_count": len(cases),
                            "request_traces": list(policy.request_traces),
                            "usage": policy.usage,
                        },
                    )
                    raise
                report.update(seed=seed, split="eval", benchmark=args.benchmark, serving_identity_verified=False)
                name = f"model-seed{seed}.json"
                _write(args.output / name, report)
                summary["reports"].append(name)
                _write(args.output / "summary.json", summary)
                _verify_trace_models(report["request_traces"], args.model)
                if report["evaluation_contract"] != execution["contracts"][str(seed)]:
                    raise ValueError("Single-model report differs from the frozen contract")
                points.append(
                    {
                        "seed": seed,
                        "case_count": report["case_count"],
                        "success_count": sum(row["task_success"] for row in report["cases"]),
                        "failure_count": report["aggregate"]["failure_count"],
                        "task_success_rate": report["aggregate"]["task_success_rate"],
                    }
                )
                canaries.append(
                    evaluate_regression(
                        regression[0],
                        args.model,
                        seed,
                        base_url=args.base_url,
                        api_key_env=args.api_key_env,
                        verify_alias=False,
                        on_interrupted=interrupted_canary_writer(
                            args.output / "model-regression-interrupted.json", canaries
                        ),
                    )
                )
                _write(
                    args.output / "model-regression.json",
                    {
                        "scope": "24_unique_question_canary_repeated_at_three_seeds_not_full_MMLU",
                        "unique_question_count": 24,
                        "planned_episode_count": 72,
                        "complete": len(canaries) == 3,
                        "seeds": canaries,
                        "episode_count": sum(row["case_count"] for row in canaries),
                        "correct_count": sum(row["correct_count"] for row in canaries),
                        "failure_count": sum(row["failure_count"] for row in canaries),
                    },
                )
                _verify_trace_models(canaries[-1]["request_traces"], args.model)
                summary["points"] = points
                _write(args.output / "summary.json", summary)
            summary.update(
                status="complete",
                case_count=216,
                unique_case_count=72,
                inference_pass_count=3,
                success_count=sum(point["success_count"] for point in points),
                failure_count=sum(point["failure_count"] for point in points),
            )
    except BaseException as exc:
        summary.update(status="failed", failure={"type": type(exc).__name__, "message": str(exc)[:1000]})
        _write(args.output / "summary.json", summary)
        raise
    _write(args.output / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["score"]:
        parser = argparse.ArgumentParser(description="Score one endpoint on the frozen final benchmark and canary.")
        parser.add_argument("--benchmark", choices=(COMPOSITIONAL_BENCHMARK,), required=True)
        for name in ("frozen-eval-manifest", "execution-protocol", "regression-jsonl", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--base-url", required=True)
        parser.add_argument("--model", required=True)
        parser.add_argument("--api-key-env", default="")
        parser.add_argument("--global-deadline-seconds", type=int, default=3300)
        score_single(parser.parse_args(arguments[1:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("merged-model", "merge-provenance", "frozen-eval-manifest", "output", "scratch-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--regression-jsonl", type=Path)
    parser.add_argument("--candidate-method", choices=("sft", "sft-aligned"), default="sft")
    parser.add_argument("--execution-protocol", type=Path)
    parser.add_argument("--purpose", choices=("final_evaluation", DEVELOPMENT_PURPOSE), default="final_evaluation")
    parser.add_argument("--benchmark", choices=(LEGACY_BENCHMARK, COMPOSITIONAL_BENCHMARK), default=LEGACY_BENCHMARK)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--global-deadline-seconds", type=int, default=3300)
    run(parser.parse_args(arguments))


if __name__ == "__main__":
    main()
