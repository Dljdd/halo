"""Read only the fixed completed contrastive training run; never create compute or retain checkpoint weights."""

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from competition.ledgerpay.training_preflight import MODEL, REVISION
from competition.ledgerpay.training_review_v2 import build_training_validator

RUN = "ledgerpe-contrastive-500-v2"
VOLUME = "ledgerpay-private-mixed-aligned"
PLAN_SHA = "531e868172ef03a63caf4b869811a41e39afa0f157193d9f59d50b04c8b969e6"
BUNDLE_SHA = "c8b179f4e081c57ea87401f29049d10964242a3a604921eb33a5bf0b18a85559"
SOURCE_SHA = "7b3f44905d0ac24b226edf9ab64ddfa5729940f5608ffc33340776ce64eaa5f3"
ROOT_FILES = {
    "metadata.json",
    "smoke.yaml",
    "alignment-proof.json",
    "alignment-manifest.json",
    "train.log",
    "resume.log",
    "modal-plan.json",
}
CHECKPOINT_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "README.md",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "tokenizer.model",
    "training_args.bin",
}
REQUIRED_CHECKPOINT = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "trainer_state.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
}
KEPT_CHECKPOINT = {
    "adapter_config.json",
    "trainer_state.json",
    "README.md",
    "processor_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_json(path, cap=4 * 1024**2):
    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve() == path
        and 0 < path.stat().st_size <= cap,
        "unsafe_local_input",
    )
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), "json_object_required")
    return value


def check_gate(callback, plan):
    require(
        callback.get("training_verified") is True
        and callback.get("volume") == VOLUME
        and callback.get("path") == "/" + RUN,
        "completed_fixed_run_callback_required",
    )
    require(
        plan.get("sha256") == PLAN_SHA
        and digest(canonical({k: v for k, v in plan.items() if k != "sha256"}))
        == PLAN_SHA,
        "reviewed_plan_changed",
    )
    require(
        plan.get("run_name") == RUN
        and plan.get("volume") == VOLUME
        and plan.get("artifact_path") == "/artifacts/" + RUN
        and plan.get("method") == "sft-aligned"
        and type(plan.get("steps")) is int
        and plan["steps"] == 500,
        "fixed_run_plan_required",
    )
    require(
        plan.get("bundle_inventory", {}).get("sha256") == BUNDLE_SHA,
        "training_bundle_changed",
    )
    inventory = plan["bundle_inventory"]
    require(
        digest(canonical(inventory["files"])) == BUNDLE_SHA
        and inventory["files"]["source-trajectories.jsonl"]["sha256"] == SOURCE_SHA,
        "training_source_changed",
    )


def listing(volume):
    entries = {}
    directories = set()
    for entry in volume.iterdir("/" + RUN, recursive=True):
        require(len(entries) + len(directories) < 64, "too_many_remote_paths")
        path = PurePosixPath("/" + entry.path.lstrip("/"))
        require(
            ".." not in path.parts and path.is_relative_to(PurePosixPath("/" + RUN)),
            "remote_path_escape",
        )
        relative = str(path.relative_to("/" + RUN))
        require(
            relative not in entries and relative not in directories,
            "duplicate_remote_path",
        )
        kind = int(entry.type)
        if kind == 2:
            require(relative in (".", "checkpoint-500"), "unexpected_remote_directory")
            directories.add(relative)
            continue
        require(
            kind == 1 and type(entry.size) is int and entry.size > 0,
            "remote_symlink_special_or_empty_file",
        )
        parts = PurePosixPath(relative).parts
        if len(parts) == 1:
            require(
                relative in ROOT_FILES
                and entry.size
                <= (16 * 1024**2 if relative.endswith(".log") else 4 * 1024**2),
                "unexpected_or_oversize_training_file",
            )
        else:
            require(
                len(parts) == 2
                and parts[0] == "checkpoint-500"
                and parts[1] in CHECKPOINT_FILES
                and entry.size <= 128 * 1024**2,
                "unexpected_or_oversize_checkpoint_file",
            )
        entries[relative] = {"bytes": entry.size, "mtime": entry.mtime, "type": kind}
    require(
        {name for name in entries if "/" not in name} == ROOT_FILES,
        "incomplete_training_sidecars_or_logs",
    )
    checkpoint = {
        name.split("/")[1] for name in entries if name.startswith("checkpoint-500/")
    }
    require(
        REQUIRED_CHECKPOINT <= checkpoint
        and sum(
            row["bytes"]
            for name, row in entries.items()
            if name.startswith("checkpoint-500/")
        )
        <= 256 * 1024**2,
        "incomplete_or_oversize_resume_checkpoint",
    )
    return entries


def read_bounded(volume, name, expected_size, keep=False, prefix_bytes=0):
    total = 0
    hasher = hashlib.sha256()
    retained = bytearray()
    prefix = bytearray()
    for chunk in volume.read_file("/" + RUN + "/" + name):
        require(
            isinstance(chunk, bytes) and total + len(chunk) <= expected_size,
            "remote_file_exceeded_declared_size",
        )
        total += len(chunk)
        hasher.update(chunk)
        if keep:
            retained.extend(chunk)
        if len(prefix) < prefix_bytes:
            prefix.extend(chunk[: prefix_bytes - len(prefix)])
    require(total == expected_size, "remote_file_size_changed")
    return (
        {"bytes": total, "sha256": hasher.hexdigest()},
        bytes(retained),
        bytes(prefix),
    )


def check_adapter(prefix, size, config):
    require(
        config.get("base_model_name_or_path") == MODEL
        and config.get("revision") == REVISION
        and config.get("peft_type") == "LORA"
        and type(config.get("r")) is int
        and config["r"] == 16,
        "adapter_base_or_rank_changed",
    )
    require(len(prefix) >= 8, "missing_adapter_header")
    length = struct.unpack("<Q", prefix[:8])[0]
    require(
        2 <= length <= 1024**2 and len(prefix) >= 8 + length,
        "adapter_header_size_invalid",
    )
    header = json.loads(prefix[8 : 8 + length])
    require(isinstance(header, dict), "adapter_header_invalid")
    spans, pairs = [], {}
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        require(
            isinstance(tensor, dict) and tensor.get("dtype") in ("BF16", "F16", "F32"),
            "adapter_dtype_invalid",
        )
        shape, span = tensor.get("shape"), tensor.get("data_offsets")
        require(
            isinstance(shape, list)
            and len(shape) == 2
            and all(type(n) is int and n > 0 for n in shape)
            and isinstance(span, list)
            and len(span) == 2
            and all(type(n) is int and n >= 0 for n in span),
            "adapter_dimensions_invalid",
        )
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", name)
        require(
            match is not None
            and shape[0 if match[2] == "A" else 1] == 16
            and span[1] - span[0]
            == math.prod(shape) * (4 if tensor["dtype"] == "F32" else 2),
            "adapter_tensor_shape_invalid",
        )
        pairs.setdefault(match[1], set()).add(match[2])
        spans.append(span)
    end = 0
    for start, stop in sorted(spans):
        require(start == end, "adapter_ranges_not_contiguous")
        end = stop
    require(
        len(spans) == 230
        and len(pairs) == 115
        and all(pair == {"A", "B"} for pair in pairs.values())
        and end == size - 8 - length,
        "adapter_230_tensor_coverage_invalid",
    )
    return {
        "passed": True,
        "tensor_count": 230,
        "rank": 16,
        "dtype_header_and_byte_coverage_checked": True,
        "tensor_values_loaded": False,
    }


def _collect(volume, plan, output, stream_checkpoint):
    evidence, small = output / "training-evidence", output / "checkpoint-metadata"
    evidence.mkdir()
    small.mkdir()
    entries = listing(volume)
    write_json(output / "remote-listing-before.json", entries)
    records = {}
    for name in sorted(ROOT_FILES):
        records[name], raw, _ = read_bounded(
            volume, name, entries[name]["bytes"], keep=True
        )
        (evidence / name).write_bytes(raw)
    require(
        json.loads((evidence / "modal-plan.json").read_bytes()) == plan,
        "persisted_plan_differs_from_reviewed_plan",
    )
    metadata = json.loads((evidence / "metadata.json").read_bytes())
    require(
        metadata.get("source") == plan["bundle_inventory"],
        "actual_training_input_inventory_changed",
    )
    proof = json.loads((evidence / "alignment-proof.json").read_bytes())
    require(
        proof.get("decision_rows") == 3238
        and proof.get("split_row_counts") == {"train": 2731, "test": 507}
        and proof.get("split_case_counts") == {"train": 1103, "test": 216},
        "all_row_native_proof_counts_changed",
    )
    reviewed = {
        "files": {
            name: records[name]
            for name in (
                "metadata.json",
                "smoke.yaml",
                "alignment-proof.json",
                "alignment-manifest.json",
            )
        },
        "metadata": metadata,
        "recipe": json.loads((evidence / "smoke.yaml").read_bytes()),
        "alignment_proof": proof,
        "alignment_manifest": json.loads(
            (evidence / "alignment-manifest.json").read_bytes()
        ),
    }
    build_training_validator()(reviewed, RUN)
    require(
        reviewed["alignment_manifest"]["source_sha256"] == SOURCE_SHA
        and records["alignment-manifest.json"]
        == plan["bundle_inventory"]["files"]["alignment-manifest.json"],
        "actual_schema2_manifest_changed",
    )
    resume = (evidence / "resume.log").read_text()
    checkpoint_path = f"/tmp/ledgerpay-smoke/{RUN}/checkpoints/checkpoint-499"
    require(
        "Resuming from checkpoint: " + checkpoint_path in resume
        and "Restored adapters from " + checkpoint_path + "/adapter_model.safetensors"
        in resume,
        "actual_checkpoint499_resume_log_missing",
    )
    inventory, header, config, state = {}, None, None, None
    for relative in sorted(
        name for name in entries if name.startswith("checkpoint-500/")
    ):
        name = relative.split("/")[1]
        if not stream_checkpoint and name not in KEPT_CHECKPOINT:
            continue
        keep = name in KEPT_CHECKPOINT
        if keep:
            require(
                entries[relative]["bytes"] <= 4 * 1024**2,
                "checkpoint_metadata_exceeds_cap",
            )
        row, raw, prefix = read_bounded(
            volume,
            relative,
            entries[relative]["bytes"],
            keep=keep,
            prefix_bytes=1024**2 + 8 if name == "adapter_model.safetensors" else 0,
        )
        records[relative] = row
        if stream_checkpoint:
            inventory[name] = row
        if keep:
            (small / name).write_bytes(raw)
        if name == "adapter_model.safetensors":
            header = prefix
        elif name == "adapter_config.json":
            config = json.loads(raw)
        elif name == "trainer_state.json":
            state = json.loads(raw)
    require(
        isinstance(state, dict)
        and type(state.get("global_step")) is int
        and state["global_step"] == 500
        and isinstance(state.get("log_history"), list)
        and state["log_history"],
        "fresh_completed_global_step500_required",
    )
    losses = [row for row in state["log_history"] if "loss" in row]
    require(
        losses
        and any(row.get("step") == 499 for row in losses)
        and any(row.get("step") == 500 for row in losses),
        "missing_actual499_and500_loss_records",
    )
    for row in state["log_history"]:
        for key in ("loss", "eval_loss", "grad_norm", "train_loss"):
            if key in row:
                require(
                    type(row[key]) in (int, float) and math.isfinite(row[key]),
                    "nonfinite_training_statistic",
                )
    checkpoint_review = None
    structure = None
    if stream_checkpoint:
        structure = check_adapter(
            header, inventory["adapter_model.safetensors"]["bytes"], config
        )
        checkpoint_review = {
            "files": inventory,
            "sha256": digest(json.dumps(inventory, sort_keys=True).encode()),
        }
        write_json(output / "checkpoint-review.json", checkpoint_review)
    require(listing(volume) == entries, "completed_remote_tree_changed_during_read")
    write_json(output / "download-inventory.json", records)
    result = {
        "schema": 1,
        "status": "complete_review" if stream_checkpoint else "metadata_review_only",
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "run_name": RUN,
        "volume": VOLUME,
        "plan_sha256": PLAN_SHA,
        "bundle_inventory_sha256": BUNDLE_SHA,
        "training_source_sha256": SOURCE_SHA,
        "training_verified": bool(stream_checkpoint),
        "training_completion_metadata_verified": True,
        "global_step": 500,
        "resume_from_step": 499,
        "native_runtime_proof_rows": 3238,
        "training_review": str(evidence),
        "checkpoint_review": str(output / "checkpoint-review.json")
        if stream_checkpoint
        else None,
        "checkpoint_inventory_sha256": checkpoint_review["sha256"]
        if checkpoint_review
        else None,
        "checkpoint_structural_checks": structure,
        "all_train_and_resume_logs_retained": True,
        "model_tensor_values_loaded": False,
        "torch_state_unpickled": False,
        "checkpoint_weight_files_saved": False,
        "checkpoint_hash_stream_bytes": sum(row["bytes"] for row in inventory.values()),
        "export_plan_inputs_ready": bool(stream_checkpoint),
        "merge_or_serving_verified": False,
        "evaluation_performed": False,
        "provider_compute_created": False,
        "remaining": []
        if stream_checkpoint
        else [
            "Exact CPU merge review requires --stream-checkpoint-hashes; the worker did not persist final checkpoint hashes."
        ],
    }
    write_json(output / "review.json", result)
    return result


def collect(volume, plan, output, stream_checkpoint):
    output.mkdir(parents=True, exist_ok=False)
    try:
        return _collect(volume, plan, output, stream_checkpoint)
    except Exception as error:
        write_json(
            output / "retrieval-failure.json",
            {
                "complete": False,
                "export_plan_inputs_ready": False,
                "error_type": type(error).__name__,
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--callback", type=Path, required=True)
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("/tmp/ledgerpe-v2-training-reviewed-plan.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream-checkpoint-hashes", action="store_true")
    args = parser.parse_args()
    try:
        callback, wrapped = load_json(args.callback), load_json(args.plan)
        plan = wrapped.get("plan", wrapped)
        check_gate(callback, plan)
        require(
            args.output.is_absolute()
            and not args.output.exists()
            and not args.output.is_symlink()
            and args.output.parent.resolve() == args.output.parent,
            "fresh_canonical_output_required",
        )
        import modal  # noqa: PLC0415 -- optional authenticated read-only Volume SDK

        require(modal.__version__ == "1.7.0", "reviewed_modal_sdk_170_required")
        volume = modal.Volume.from_name(VOLUME, create_if_missing=False, version=2)
        result = collect(volume, plan, args.output, args.stream_checkpoint_hashes)
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        return 0
    except Exception as error:
        sys.stderr.write(
            "Fixed-run training retrieval/review failed; inspect retained evidence. Error type: "
            + type(error).__name__
            + "\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
