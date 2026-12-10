"""Strict assisted-frontend reconstruction and CPU-only native alignment proofs."""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from contextlib import suppress
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from competition.ledgerpay import arithmetic_features, arithmetic_prompt
from competition.ledgerpay import training_alignment as native
from competition.ledgerpe_assisted import training, training_bundle
from competition.ledgerpe_curriculum import composition, curriculum, frontend

NATIVE_SOURCE_SHA256 = "1c6198593126d69d8ea9a890815d80eb8151b8bff75aa4da5d9b75c6b1ae6a8e"
BASE_CONFIG_SHA256 = "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3"
CONTRACT = "ledgerpe-selected-curriculum-native-alignment-v1"
MAX_LENGTH = 8192
MAX_OUTPUT_TOKENS = 768
CPU_TIMEOUT_SECONDS = 180
CHILD_LOG_BYTES = 4 * 1024**2
NATIVE_MODULE = "competition.ledgerpay.training_alignment"
LENGTH_MODULE = "competition.ledgerpe_assisted.alignment"


class AssistedAlignmentError(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise AssistedAlignmentError(reason)


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _source_pins() -> dict:
    pins = {
        "native_alignment": _sha(Path(native.__file__).read_bytes()),
        "training_frontend": _sha(Path(frontend.__file__).read_bytes()),
        "training_bundle": _sha(Path(training_bundle.__file__).read_bytes()),
        "D_transform": _sha(Path(training.__file__).read_bytes()),
        "curriculum": _sha(Path(curriculum.__file__).read_bytes()),
        "composition": _sha(Path(composition.__file__).read_bytes()),
        "arithmetic_prompt": _sha(Path(arithmetic_prompt.__file__).read_bytes()),
        "arithmetic_features": _sha(Path(arithmetic_features.__file__).read_bytes()),
        "assisted_alignment": _sha(Path(__file__).read_bytes()),
    }
    _require(pins["native_alignment"] == NATIVE_SOURCE_SHA256, "immutable_native_alignment_changed")
    return pins


def build_alignment_request(
    original_source: bytes,
    original_source_sha256: str,
    assisted_source: bytes,
    manifest: dict,
    dataset_path: Path,
    config: dict,
    expected_tokenizer_files: dict,
) -> tuple[dict, dict]:
    """Reconstruct the versioned frontend and return exact native request fields plus their binding."""
    manifest, config, expected_tokenizer_files = deepcopy((manifest, config, expected_tokenizer_files))
    _require(
        isinstance(manifest, dict) and type(manifest.get("schema")) is int and manifest["schema"] == 1,
        "assisted_manifest_schema_required",
    )
    generated, splits, audit, generated_source = frontend.prepare_training(original_source, original_source_sha256)
    _require(
        _canonical(manifest) == _canonical(generated) and assisted_source == generated_source,
        "assisted_manifest_or_source_differs_from_visible_frontend",
    )
    required = {
        "model_name_or_path": native.MODEL,
        "model_revision": native.REVISION,
        "test_size": None,
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "force_chat_template": True,
        "assistant_message_template": native.ASSISTANT_PREFIX,
        "packing": False,
        "max_length": MAX_LENGTH,
        "bf16": True,
        "attn_implementation": "sdpa",
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
    }
    _require(
        all(
            key in config and type(config[key]) is type(value) and config[key] == value
            for key, value in required.items()
        )
        and "use_cpu" not in config
        and config.get("padding_free", False) is False
        and config.get("dataset") == [str(dataset_path)]
        and isinstance(config.get("chat_template"), str),
        "assisted_8192_gpu_recipe_required",
    )
    _require(
        set(expected_tokenizer_files) == {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
        and all(
            isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{64}", pin) for pin in expected_tokenizer_files.values()
        )
        and expected_tokenizer_files["chat_template.jinja"] == native.PRISTINE_TEMPLATE_SHA256,
        "pinned_tokenizer_assets_required",
    )
    request = {"dataset_path": str(dataset_path), "expected_splits": splits, "config": config}
    binding = {
        "schema": 1,
        "contract": CONTRACT,
        "frontend_representation": generated["representation"],
        "original_source_sha256": original_source_sha256,
        "assisted_source_sha256": _sha(assisted_source),
        "assisted_manifest_sha256": _sha(_canonical(manifest)),
        "config_sha256": _sha(_canonical(config)),
        "expected_splits_sha256": _sha(_canonical(splits)),
        "source_pins": _source_pins(),
        "tokenizer_files": expected_tokenizer_files,
        "max_length": MAX_LENGTH,
        "generation_max_tokens": MAX_OUTPUT_TOKENS,
        "split_case_counts": {k: v["case_count"] for k, v in manifest["splits"].items()},
        "source_row_sha256_contract": training_bundle.SOURCE_ROW_HASH_CONTRACT,
        "selected_case_rows_sha256": _sha(_canonical(training_bundle.selected_case_row_hashes(splits))),
        "selection_audit_sha256": _sha(_canonical(audit)),
        "selection_groups_sha256": _sha(_canonical(audit["groups"])),
        "selection_variants_sha256": _sha(_canonical(audit["variants"])),
        "history_only_actions": audit["coverage"]["excluded_history_actions"],
        "history_only_action_occurrences_in_selected_rows": audit["coverage"][
            "history_only_action_occurrences_in_selected_rows"
        ],
        "past_action_mask_contract": "all_prior_tokens_-100_only_final_actor_JSON_EOS",
    }
    return request, binding


def token_length_audit(expected_splits, tokenizer, pristine_template: str, aligned_template: str) -> dict:
    """Measure every saved decision and its actual generation prefix without truncating either."""
    rows = []
    for split, decisions in expected_splits.items():
        for index, row in enumerate(decisions):
            messages = row["prompt"]
            prompt = tokenizer.apply_chat_template(
                messages[:-1],
                chat_template=pristine_template,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            complete = tokenizer.apply_chat_template(
                messages,
                chat_template=aligned_template,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            prompt_tokens = len(tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"])
            sequence_tokens = len(tokenizer(complete, add_special_tokens=False, truncation=False)["input_ids"])
            target_tokens = sequence_tokens - prompt_tokens
            _require(0 < prompt_tokens < sequence_tokens <= MAX_LENGTH, "assisted_decision_exceeds_context")
            _require(prompt_tokens + MAX_OUTPUT_TOKENS <= MAX_LENGTH, "assisted_generation_lacks_output_room")
            _require(0 < target_tokens <= MAX_OUTPUT_TOKENS, "assisted_target_exceeds_generation_budget")
            rows.append(
                {
                    "split": split,
                    "row_index": index,
                    "case_id": json.loads(messages[1]["content"])["case"]["case_id"],
                    "sequence_tokens": sequence_tokens,
                    "generation_prompt_tokens": prompt_tokens,
                    "target_tokens": target_tokens,
                }
            )
    _require(bool(rows), "assisted_decisions_required")
    return {
        "schema": 1,
        "passed": True,
        "decision_rows": len(rows),
        "rows": rows,
        "rows_sha256": _sha(_canonical(rows)),
        "maximum_sequence_tokens": max(r["sequence_tokens"] for r in rows),
        "maximum_generation_prompt_tokens": max(r["generation_prompt_tokens"] for r in rows),
        "maximum_target_tokens": max(r["target_tokens"] for r in rows),
        "sequence_length_histogram": sorted(Counter(r["sequence_tokens"] for r in rows).items()),
        "prompt_length_histogram": sorted(Counter(r["generation_prompt_tokens"] for r in rows).items()),
        "all_rows_fit_context": True,
        "all_generation_prompts_have_768_token_room": True,
        "no_truncation": True,
    }


def _cpu_environment(cache_dir: Path) -> dict:
    environment = {
        key: os.environ[key]
        for key in ("PATH", "LANG", "LC_ALL", "TZ", "LD_LIBRARY_PATH", "PYTHONPATH", "HOME", "SSL_CERT_FILE")
        if key in os.environ
    }
    environment.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        HF_HOME=str(cache_dir),
        HF_DATASETS_CACHE=str(cache_dir / "datasets"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    return environment


def _file_record(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    hasher = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024**2):
            hasher.update(chunk)
            size += len(chunk)
    return {"path": str(path), "exists": True, "bytes": size, "sha256": hasher.hexdigest()}


def _run_cpu(module: str, request: dict, cache_dir: Path) -> tuple[dict, dict]:
    _require(module in (NATIVE_MODULE, LENGTH_MODULE), "unapproved_cpu_proof_module")
    stage = Path(tempfile.mkdtemp(prefix="assisted-proof-" + module.rsplit(".", 1)[-1] + "-", dir=cache_dir))
    input_path, output_path = stage / "request.json", stage / "proof.json"
    stdout_path, stderr_path = stage / "stdout.log", stage / "stderr.log"
    input_path.write_bytes(_canonical(request))
    command = [sys.executable, "-m", module, "--proof-input", str(input_path), "--proof-output", str(output_path)]
    started = time.monotonic()
    receipt = {
        "schema": 1,
        "module": module,
        "command": command,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "timeout_seconds": CPU_TIMEOUT_SECONDS,
        "maximum_log_bytes_per_stream": CHILD_LOG_BYTES,
        "returncode": None,
        "timed_out": False,
        "log_limit_exceeded": False,
        "status": "starting",
        "raw_proof_json_modified": False,
        "log_retention_truncated": False,
    }
    process = None
    transport_error = None
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        try:
            process = subprocess.Popen(
                command, env=_cpu_environment(cache_dir), stdout=stdout, stderr=stderr, start_new_session=True
            )
            while True:
                code = process.poll()
                if code is not None:
                    receipt["returncode"] = code
                    break
                if any(path.stat().st_size > CHILD_LOG_BYTES for path in (stdout_path, stderr_path)):
                    receipt["log_limit_exceeded"] = True
                    break
                remaining = CPU_TIMEOUT_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    receipt["timed_out"] = True
                    break
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=min(0.25, remaining))
        except OSError as exc:
            transport_error = type(exc).__name__
        finally:
            if process is not None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                try:
                    receipt["returncode"] = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    transport_error = "TimeoutExpired"
                    receipt["cleanup_wait_timed_out"] = True
    receipt["logs"] = {"stdout": _file_record(stdout_path), "stderr": _file_record(stderr_path)}
    receipt["log_limit_exceeded"] |= any(item["bytes"] > CHILD_LOG_BYTES for item in receipt["logs"].values())
    receipt["proof_output"] = _file_record(output_path)
    proof = {}
    if receipt["proof_output"]["exists"] and receipt["proof_output"]["bytes"] <= 4 * 1024**2:
        try:
            proof = json.loads(output_path.read_bytes())
        except ValueError:
            transport_error = "ValueError"
    valid = (
        receipt["returncode"] == 0
        and not receipt["timed_out"]
        and not receipt["log_limit_exceeded"]
        and transport_error is None
        and isinstance(proof, dict)
        and proof.get("passed") is True
    )
    receipt.update(
        status="passed" if valid else "failed",
        finished_at_utc=datetime.now(UTC).isoformat(),
        elapsed_seconds=time.monotonic() - started,
        transport_error_type=transport_error,
    )
    receipt_path = stage / "child-run.json"
    receipt["receipt_path"] = str(receipt_path)
    receipt_path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    if not valid:
        failure = (
            proof
            if isinstance(proof, dict) and proof.get("passed") is False
            else {
                "error_type": "TimeoutExpired" if receipt["timed_out"] else transport_error or "RuntimeError",
                "reason": (
                    "assisted_cpu_child_timed_out"
                    if receipt["timed_out"]
                    else "assisted_cpu_child_log_limit_exceeded"
                    if receipt["log_limit_exceeded"]
                    else "assisted_cpu_child_did_not_complete"
                ),
            }
        )
        try:
            native._proof_failure(cache_dir, failure)
        except ValueError as exc:
            exc.child_run_receipt = receipt
            raise
    return proof, receipt


def _verify_native_results(proof: dict, lengths: dict, binding: dict, request: dict, asset_inventory: dict) -> None:
    total = sum(map(len, request["expected_splits"].values()))
    _require(
        set(asset_inventory) == {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"},
        "native_asset_inventory_fields_differ",
    )
    _require(
        type(proof.get("schema")) is int
        and proof["schema"] == 1
        and proof.get("passed") is True
        and lengths.get("passed") is True
        and lengths.get("config_sha256") == binding["config_sha256"]
        and lengths.get("expected_splits_sha256") == binding["expected_splits_sha256"]
        and lengths.get("tokenizer_files") == {name: item["sha256"] for name, item in asset_inventory.items()}
        and lengths.get("all_rows_fit_context") is True
        and lengths.get("all_generation_prompts_have_768_token_room") is True
        and lengths.get("no_truncation") is True
        and proof.get("native_include_marker") is True
        and proof.get("supervision_contract") == native.SUPERVISION_CONTRACT
        and type(proof.get("decision_rows")) is int
        and type(lengths.get("decision_rows")) is int
        and proof["decision_rows"] == lengths["decision_rows"] == total
        and _canonical(proof.get("split_row_counts"))
        == _canonical({k: len(v) for k, v in request["expected_splits"].items()})
        and _canonical(proof.get("split_case_counts")) == _canonical(binding["split_case_counts"])
        and proof.get("case_disjoint") is True
        and proof.get("gpu_config_sha256") == binding["config_sha256"]
        and proof.get("verifier_sha256") == NATIVE_SOURCE_SHA256
        and proof.get("production_and_training_prefix_byte_and_token_equal") is True
        and proof.get("historical_turns_unchanged") is True
        and type(proof.get("maximum_sequence_tokens")) is int
        and type(lengths.get("maximum_sequence_tokens")) is int
        and 0 < proof["maximum_sequence_tokens"] == lengths["maximum_sequence_tokens"] <= MAX_LENGTH
        and type(lengths.get("maximum_generation_prompt_tokens")) is int
        and 0 < lengths["maximum_generation_prompt_tokens"] <= MAX_LENGTH - MAX_OUTPUT_TOKENS
        and type(lengths.get("maximum_target_tokens")) is int
        and 0 < lengths["maximum_target_tokens"] <= MAX_OUTPUT_TOKENS
        and proof.get("gpu_used") is False
        and proof.get("weights_loaded") is False
        and proof.get("generation_or_scoring_api_calls") is False
        and proof.get("model_quality_validated") is False
        and proof.get("tokenizer_files") == {name: item["sha256"] for name, item in asset_inventory.items()},
        "assisted_native_proof_contract_mismatch",
    )
    for name, batch_size in (("production_batch", 1), ("padding_batch", 4)):
        _require(
            proof.get(name, {}).get("passed") is True
            and type(proof[name].get("batch_size")) is int
            and proof[name]["batch_size"] == batch_size
            and type(proof[name].get("decision_rows")) is int
            and proof[name]["decision_rows"] == total
            and type(proof[name].get("ownership_mismatches")) is int
            and proof[name]["ownership_mismatches"] == 0,
            "assisted_native_label_ownership_mismatch",
        )


def verify_assisted_alignment(
    original_source: bytes,
    original_source_sha256: str,
    assisted_source: bytes,
    manifest: dict,
    dataset_path: Path,
    config: dict,
    cache_dir: Path,
    expected_tokenizer_files: dict,
) -> dict:
    """Run strict assisted reconstruction, all-row lengths and the immutable native CPU CLI proof."""
    training_bundle.verify_bound_pins()
    _require(
        original_source_sha256 == training_bundle.ORIGINAL_SOURCE_SHA256
        and _sha(assisted_source) == training_bundle.ASSISTED_SOURCE_SHA256,
        "frozen_E_source_binding_differs",
    )
    training_bundle.verify_recipe(_canonical(config))
    request, binding = build_alignment_request(
        original_source,
        original_source_sha256,
        assisted_source,
        manifest,
        dataset_path,
        config,
        expected_tokenizer_files,
    )
    _require(
        dataset_path.is_dir() and not any(p.is_symlink() for p in (dataset_path, *dataset_path.rglob("*"))),
        "assisted_dataset_cannot_contain_links",
    )
    _require(not cache_dir.resolve().is_relative_to(dataset_path.resolve()), "proof_cache_must_be_outside_dataset")
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        assets = native._tokenizer_assets(cache_dir, binding["tokenizer_files"])
    except Exception:
        raise ValueError("pinned_tokenizer_assets_unavailable") from None
    native_request = {**request, "assets": assets}
    asset_inventory = {
        name: {"bytes": Path(path).stat().st_size, "sha256": _sha(Path(path).read_bytes())}
        for name, path in assets.items()
    }
    _require(
        set(asset_inventory) == {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"}
        and asset_inventory["config.json"]["sha256"] == BASE_CONFIG_SHA256,
        "pinned_base_config_required_before_cpu_proof",
    )
    child_runs = {}
    try:
        lengths, child_runs["length_audit"] = _run_cpu(
            LENGTH_MODULE, {**native_request, "asset_inventory": asset_inventory}, cache_dir
        )
        proof, child_runs["native_alignment"] = _run_cpu(NATIVE_MODULE, native_request, cache_dir)
    except ValueError as exc:
        exc.child_runs = {**child_runs, "failed_child": getattr(exc, "child_run_receipt", None)}
        raise
    try:
        _verify_native_results(proof, lengths, binding, request, asset_inventory)
        _require(
            binding["source_pins"] == _source_pins()
            and _sha(_canonical(config)) == binding["config_sha256"]
            and _sha(_canonical(manifest)) == binding["assisted_manifest_sha256"],
            "assisted_source_or_config_changed_during_proof",
        )
    except ValueError as exc:
        exc.child_runs = child_runs
        raise
    return {
        "schema": 1,
        "contract": CONTRACT,
        "passed": True,
        "binding": binding,
        "native_alignment_proof": proof,
        "length_audit": lengths,
        "child_runs": child_runs,
        "native_supervision_context": "selected_assisted_targets_with_history_only_recovery_actions",
        "assisted_user_features_loss_masked": True,
        "history_only_recovery_actions_loss_masked": True,
        "gpu_used": False,
        "weights_loaded": False,
        "generation_or_scoring_api_calls": False,
        "model_quality_validated": False,
    }


def _length_audit_cpu(request: dict) -> dict:
    import torch  # noqa: PLC0415 -- optional native CPU proof backend
    from transformers import AutoTokenizer  # noqa: PLC0415

    _require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized(), "cpu_isolation_required"
    )
    _require(
        set(request) == {"dataset_path", "expected_splits", "config", "assets", "asset_inventory"},
        "length_audit_request_fields_differ",
    )
    assets = request["assets"]
    _require(
        set(assets) == {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json"},
        "length_audit_assets_differ",
    )
    for name, path in assets.items():
        raw = Path(path).read_bytes()
        _require(
            {"bytes": len(raw), "sha256": _sha(raw)} == request["asset_inventory"].get(name),
            "length_audit_asset_changed",
        )
    with tempfile.TemporaryDirectory(prefix="assisted-tokenizer-") as temp:
        for name, path in assets.items():
            (Path(temp) / name).write_bytes(Path(path).read_bytes())
        tokenizer = AutoTokenizer.from_pretrained(temp, local_files_only=True, use_fast=True)
    _require(tokenizer.is_fast, "fast_tokenizer_required")
    pristine = tokenizer.chat_template
    aligned = Path(request["config"]["chat_template"]).read_text()
    _require(aligned == native.aligned_chat_template(pristine), "aligned_template_mismatch")
    result = token_length_audit(request["expected_splits"], tokenizer, pristine, aligned)
    result.update(
        config_sha256=_sha(_canonical(request["config"])),
        expected_splits_sha256=_sha(_canonical(request["expected_splits"])),
        tokenizer_files={name: item["sha256"] for name, item in request["asset_inventory"].items()},
        gpu_used=False,
        weights_loaded=False,
        generation_or_scoring_api_calls=False,
    )
    _require(not torch.cuda.is_initialized(), "length_audit_initialized_cuda")
    return result


def _proof_main() -> int:
    parser = argparse.ArgumentParser(description="Isolated assisted length audit; no weights or generation")
    parser.add_argument("--proof-input", type=Path, required=True)
    parser.add_argument("--proof-output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = _length_audit_cpu(json.loads(args.proof_input.read_text()))
    except Exception as exc:
        result = {
            "schema": 1,
            "passed": False,
            "error_type": type(exc).__name__,
            "reason": "assisted_length_audit_failed",
        }
        result["failure_frames"] = [
            {"filename": frame.filename[:256], "function": frame.name[:80], "line": frame.lineno}
            for frame in traceback.extract_tb(exc.__traceback__)[-8:]
        ]
        if isinstance(exc, AssistedAlignmentError):
            result["reason"] = exc.reason
    args.proof_output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(_proof_main())
