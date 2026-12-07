"""Prepare case-grouped decision targets aligned with pinned non-thinking Gemma inference."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from copy import deepcopy
from dataclasses import asdict, fields
from pathlib import Path

from competition.ledgerpay.domain import Case, Diagnosis
from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.protocol import PROTOCOL_VERSION, SYSTEM_PROMPT, parse_action

PRISTINE_TEMPLATE_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
ASSISTANT_PREFIX = "<|turn>model\n<|channel>thought\n<channel|>"
SUPERVISION_CONTRACT = "native_final_assistant_marker_json_terminator"
PROOF_TIMEOUT_SECONDS = 180
PARTITION_BASE_CASES = 1079
PARTITION_BASE_SHA256 = "7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f"
TRAIN_ONLY_SPLIT_CONTRACT = "base_seed42_validation_unchanged_supplemental_train_only"
_THINKING_BLOCK = """    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- endif -%}"""
_ALIGNED_BLOCK = """    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- elif role == 'model' and loop.last and not add_generation_prompt -%}
        {{- '<|channel>thought\\n<channel|>' -}}
    {%- endif -%}"""


def aligned_chat_template(original: str) -> str:
    """Change only a completed row's final assistant prefix; generation and history stay pristine."""
    if hashlib.sha256(original.encode()).hexdigest() != PRISTINE_TEMPLATE_SHA256:
        raise ValueError("Alignment requires the exact pinned Gemma chat template")
    if original.count(_THINKING_BLOCK) != 1:
        raise ValueError("Pinned Gemma thought-rendering block was not found exactly once")
    return original.replace(_THINKING_BLOCK, _ALIGNED_BLOCK, 1)


def trajectory_case_id(row: dict) -> str:
    """Validate the visible JSON-action trace without accepting references or hidden scenario fields."""
    if not isinstance(row, dict) or set(row) != {"prompt"}:
        raise ValueError("Training trajectory must contain only prompt messages")
    messages = row["prompt"]
    if not isinstance(messages, list) or len(messages) < 3 or len(messages) % 2 != 1:
        raise ValueError("Trajectory must end with an assistant action after a visible user message")
    for index, message in enumerate(messages):
        role = "system" if index == 0 else "user" if index % 2 else "assistant"
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] != role
            or not isinstance(message["content"], str)
        ):
            raise ValueError("Training messages must alternate plain user observations and assistant actions")
    if messages[0]["content"] != SYSTEM_PROMPT:
        raise ValueError("Training trajectory must use the current visible protocol prompt")
    initial = json.loads(messages[1]["content"])
    if not isinstance(initial, dict) or "case" not in initial or not isinstance(initial["case"], dict):
        raise ValueError("Initial user message must contain the visible case")
    if set(initial["case"]) != {field.name for field in fields(Case)}:
        raise ValueError("Initial case must contain only the visible Case contract")
    case_id, budget = initial["case"].get("case_id"), initial["case"].get("lookup_budget")
    if not isinstance(case_id, str) or not case_id or type(budget) is not int or budget < 0:
        raise ValueError("Visible case needs a nonempty ID and nonnegative lookup budget")
    used = 0
    for index in range(1, len(messages), 2):
        payload = json.loads(messages[index]["content"])
        field = "case" if index == 1 else "observation"
        if (
            not isinstance(payload, dict)
            or set(payload) != {field, "protocol_version", "lookups_used", "lookups_remaining", "must_finish"}
            or payload["protocol_version"] != PROTOCOL_VERSION
            or type(payload["lookups_used"]) is not int
            or payload["lookups_used"] != used
            or type(payload["lookups_remaining"]) is not int
            or payload["lookups_remaining"] != max(0, budget - used)
            or type(payload["must_finish"]) is not bool
            or payload["must_finish"] != (used >= budget)
        ):
            raise ValueError("Visible user messages must preserve protocol counters and contain no reference fields")
        action = parse_action(messages[index + 1]["content"])
        last = index + 1 == len(messages) - 1
        if isinstance(action, Diagnosis):
            if not last:
                raise ValueError("A finish action must end its trajectory")
        else:
            if last or used >= budget:
                raise ValueError("Lookup requires a subsequent actual observation within budget")
            next_payload = json.loads(messages[index + 2]["content"])
            observation = next_payload.get("observation") if isinstance(next_payload, dict) else None
            if (
                not isinstance(observation, dict)
                or set(observation) != {"lookup", "evidence", "error"}
                or observation.get("lookup") != asdict(action)
            ):
                raise ValueError("Observation lookup must match the preceding assistant action")
            used += 1
    return case_id


def case_splits(trajectories: list[dict], validation_cases: int, seed: int = 42) -> dict[str, list[dict]]:
    """Split whole cases before expansion; ordering is stable across input permutations."""
    if type(seed) is not int or type(validation_cases) is not int or not 0 < validation_cases < len(trajectories):
        raise ValueError("Split needs an integer seed and a positive proper subset of validation cases")
    cases = {trajectory_case_id(row): row for row in trajectories}
    if len(cases) != len(trajectories):
        raise ValueError("Each original training case must appear exactly once")
    ordered = sorted(cases, key=lambda case_id: (hashlib.sha256(f"{seed}:{case_id}".encode()).digest(), case_id))
    return {
        "train": [deepcopy(cases[case_id]) for case_id in ordered[validation_cases:]],
        "test": [deepcopy(cases[case_id]) for case_id in ordered[:validation_cases]],
    }


def aligned_case_splits(source: bytes, manifest: dict) -> dict[str, list[dict]]:
    """Reconstruct the unchanged base split and append declared paired TRAIN-only cases in source order."""
    lines = source.splitlines(keepends=True)
    trajectories = [json.loads(line) for line in lines]
    if type(manifest.get("schema")) is not int or manifest["schema"] not in (1, 2):
        raise ValueError("Unsupported aligned partition schema")
    if manifest["schema"] == 1:
        return case_splits(trajectories, manifest["validation_cases"], manifest["split_seed"])
    if (
        type(manifest.get("base_case_count")) is not int
        or manifest["base_case_count"] != PARTITION_BASE_CASES
        or manifest.get("base_source_sha256") != PARTITION_BASE_SHA256
        or hashlib.sha256(b"".join(lines[:PARTITION_BASE_CASES])).hexdigest() != PARTITION_BASE_SHA256
        or type(manifest.get("split_seed")) is not int
        or manifest["split_seed"] != 42
        or type(manifest.get("validation_cases")) is not int
        or manifest["validation_cases"] != 216
        or manifest.get("split_contract") != TRAIN_ONLY_SPLIT_CONTRACT
    ):
        raise ValueError("TRAIN-only extension requires the exact original 1079-case source and seed42 split")
    base, supplemental = trajectories[:PARTITION_BASE_CASES], trajectories[PARTITION_BASE_CASES:]
    groups = manifest.get("train_only_groups")
    if not isinstance(groups, dict) or len(groups) != 120 or len(supplemental) != 240:
        raise ValueError("TRAIN-only extension requires exactly 120 complete two-case groups")
    members = []
    for group_id, identifiers in groups.items():
        if (
            not isinstance(group_id, str)
            or not group_id
            or not isinstance(identifiers, list)
            or len(identifiers) != 2
            or any(not isinstance(identifier, str) or not identifier for identifier in identifiers)
        ):
            raise ValueError("TRAIN-only groups must declare two ordered case IDs under a nonempty group ID")
        members.extend(identifiers)
    base_ids = {trajectory_case_id(row) for row in base}
    extra_ids = [trajectory_case_id(row) for row in supplemental]
    if (
        len(set(members)) != 240
        or len(set(extra_ids)) != 240
        or set(members) != set(extra_ids)
        or base_ids & set(extra_ids)
        or {tuple(identifiers) for identifiers in groups.values()}
        != {tuple(extra_ids[index : index + 2]) for index in range(0, 240, 2)}
    ):
        raise ValueError("TRAIN-only groups must cover disjoint supplemental cases in adjacent source order")
    splits = case_splits(base, 216, 42)
    splits["train"].extend(deepcopy(supplemental))
    return splits


def decision_rows(trajectory: dict) -> list[dict]:
    """One target action per row; prior messages stay visible but receive no target loss."""
    trajectory_case_id(trajectory)
    return [
        {"prompt": deepcopy(trajectory["prompt"][: index + 1])} for index in range(2, len(trajectory["prompt"]), 2)
    ]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class _AlignmentFailure(ValueError):
    """Only static verifier failure codes, safe to preserve across the isolated child boundary."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
        self.diagnostics = None


def _require(condition, reason: str) -> None:
    if not condition:
        raise _AlignmentFailure(reason)


def _proof_failure(cache_dir: Path, result: dict) -> None:
    """Preserve bounded parsed diagnostics without traceback source lines or exception values."""
    kind = result.get("error_type", "RuntimeError")
    if not isinstance(kind, str) or not re.fullmatch("[A-Za-z_][A-Za-z_0-9]{0,79}", kind):
        kind = "RuntimeError"
    diagnostics = {"schema": 1, "passed": False, "error_type": kind, "failure_frames": []}
    reason = result.get("reason")
    if isinstance(reason, str) and re.fullmatch("[a-z_]{1,80}", reason):
        diagnostics["reason"] = reason
    frames = result.get("failure_frames", [])
    for frame in frames[-8:] if isinstance(frames, list) else []:
        if (
            isinstance(frame, dict)
            and isinstance(frame.get("filename"), str)
            and isinstance(frame.get("function"), str)
            and type(frame.get("line")) is int
            and 0 < frame["line"] < 10**8
        ):
            diagnostics["failure_frames"].append(
                {
                    "filename": re.sub(r"[\x00-\x1f\x7f]", "?", frame["filename"])[:256],
                    "function": re.sub(r"[\x00-\x1f\x7f]", "?", frame["function"])[:80],
                    "line": frame["line"],
                }
            )
    (cache_dir / "alignment-proof-failure.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    failure = _AlignmentFailure("alignment_cpu_proof_failed")
    failure.diagnostics = diagnostics
    raise failure from None


def _tokenizer_assets(cache_dir: Path, expected: dict) -> dict[str, str]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 -- optional runtime proof backend

    assets = {}
    for name in (*expected, "config.json"):
        path = Path(hf_hub_download(MODEL, name, revision=REVISION, token=False, cache_dir=cache_dir, etag_timeout=10))
        if name in expected:
            _require(hashlib.sha256(path.read_bytes()).hexdigest() == expected[name], "tokenizer_asset_hash_mismatch")
        assets[name] = str(path.resolve(strict=True))
    return assets


def aligned_dataset_inputs(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    """Load actual Arrow rows and reconstruct their exact ordered decisions from disjoint source cases."""
    try:
        from datasets import DatasetDict, load_from_disk  # noqa: PLC0415 — optional aligned-dataset backend.
    except ImportError:
        raise ValueError("Aligned semantic validation requires optional datasets==5.0.1") from None

    if importlib.metadata.version("datasets") != "5.0.1":
        raise ValueError("Aligned datasets require the image's pinned datasets==5.0.1")
    if path.name != "aligned-dataset" or path.is_symlink() or not path.is_dir():
        raise ValueError("Aligned input must be the regular aligned-dataset directory")
    actual_paths = set()
    for item in path.rglob("*"):
        relative = item.relative_to(path)
        if item.is_symlink() or any(part.startswith(".") for part in relative.parts):
            raise ValueError("Aligned dataset contains a hidden path or symlink")
        if item.is_dir():
            if str(relative) not in ("train", "test"):
                raise ValueError("Aligned dataset has an unsupported directory")
        elif item.is_file():
            if item.stat().st_size > 10_000_000:
                raise ValueError("Aligned Arrow and metadata files must each be at most 10 MB")
            actual_paths.add(str(relative))
        else:
            raise ValueError("Aligned dataset contains a special file")
    expected_paths = {"dataset_dict.json"}
    if json.loads((path / "dataset_dict.json").read_text()) != {"splits": ["train", "test"]}:
        raise ValueError("Aligned DatasetDict must contain exactly ordered train and test splits")
    for split in ("train", "test"):
        state = json.loads((path / split / "state.json").read_text())
        data_files = state.get("_data_files")
        if (
            not isinstance(data_files, list)
            or not data_files
            or state.get("_format_type") is not None
            or state.get("_format_kwargs") != {}
            or state.get("_indices_data_files") not in (None, [])
        ):
            raise ValueError("Aligned dataset state must reference plain local Arrow rows")
        expected_paths.update((f"{split}/state.json", f"{split}/dataset_info.json"))
        for entry in data_files:
            if (
                not isinstance(entry, dict)
                or set(entry) != {"filename"}
                or not isinstance(entry["filename"], str)
                or not re.fullmatch(r"data-\d{5}-of-\d{5}\.arrow", entry["filename"])
            ):
                raise ValueError("Arrow state may name only local numbered shard files")
            expected_paths.add(f"{split}/{entry['filename']}")
    if actual_paths != expected_paths:
        raise ValueError("Aligned Arrow files differ from their exact state metadata")
    root = path.parent
    for name in ("alignment-manifest.json", "source-trajectories.jsonl", "gemma-aligned.jinja"):
        item = root / name
        if item.is_symlink() or not item.is_file() or item.stat().st_size > 10_000_000:
            raise ValueError("Aligned metadata must be regular reviewed files of at most 10 MB")
    manifest = json.loads((root / "alignment-manifest.json").read_text())
    keys = {
        "schema",
        "model",
        "revision",
        "datasets_version",
        "source_sha256",
        "split_seed",
        "validation_cases",
        "template_sha256",
        "pristine_template_sha256",
        "tokenizer_files",
        "splits",
    }
    extension_keys = {"base_case_count", "base_source_sha256", "train_only_groups", "split_contract"}
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema")) is not int
        or manifest["schema"] not in (1, 2)
        or set(manifest) != keys | (extension_keys if manifest["schema"] == 2 else set())
        or manifest["model"] != MODEL
        or manifest["revision"] != REVISION
        or manifest["datasets_version"] != "5.0.1"
        or manifest["pristine_template_sha256"] != PRISTINE_TEMPLATE_SHA256
        or type(manifest["split_seed"]) is not int
        or type(manifest["validation_cases"]) is not int
    ):
        raise ValueError("Invalid pinned aligned-data manifest")
    assets = manifest["tokenizer_files"]
    if (
        not isinstance(assets, dict)
        or set(assets) != {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in assets.values())
        or assets["chat_template.jinja"] != PRISTINE_TEMPLATE_SHA256
    ):
        raise ValueError("Aligned manifest must pin the original tokenizer assets")
    source = root / "source-trajectories.jsonl"
    template = root / "gemma-aligned.jinja"
    if source.is_symlink() or template.is_symlink():
        raise ValueError("Aligned source and template must be regular files")
    if (
        hashlib.sha256(source.read_bytes()).hexdigest() != manifest["source_sha256"]
        or hashlib.sha256(template.read_bytes()).hexdigest() != manifest["template_sha256"]
    ):
        raise ValueError("Aligned source or template differs from its reviewed manifest")
    splits = aligned_case_splits(source.read_bytes(), manifest)
    expected = {name: [decision for row in rows for decision in decision_rows(row)] for name, rows in splits.items()}
    declarations = {}
    for name, rows in splits.items():
        identifiers = [trajectory_case_id(row) for row in rows]
        declarations[name] = {
            "case_ids": identifiers,
            "case_count": len(rows),
            "row_count": len(expected[name]),
            "source_row_sha256": {
                trajectory_case_id(row): hashlib.sha256(
                    json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                for row in rows
            },
        }
    if not isinstance(manifest["splits"], dict) or set(manifest["splits"]) != {"train", "test"}:
        raise ValueError("Aligned manifest needs exact train/test split declarations")
    for info in manifest["splits"].values():
        if (
            not isinstance(info, dict)
            or type(info.get("case_count")) is not int
            or type(info.get("row_count")) is not int
        ):
            raise ValueError("Aligned split counts must be explicit integers")
    if manifest["splits"] != declarations:
        raise ValueError("Aligned manifest does not match the reconstructed whole-case split")
    loaded = load_from_disk(str(path), keep_in_memory=False)
    if not isinstance(loaded, DatasetDict) or set(loaded) != {"train", "test"}:
        raise ValueError("Aligned Arrow input must load as train/test DatasetDict")
    if any(list(loaded[name]) != rows for name, rows in expected.items()):
        raise ValueError("Actual Arrow rows or order differ from reconstructed source decisions")
    return manifest, expected


def verify_runtime_alignment(
    dataset_path: Path,
    expected_splits: dict[str, list[dict]],
    config: dict,
    cache_dir: Path,
    expected_tokenizer_files: dict,
) -> dict:
    """Run every reconstructed decision through stock Halo in an isolated, bounded CPU child."""
    _require(
        set(expected_splits) == {"train", "test"}
        and all(isinstance(rows, list) and rows for rows in expected_splits.values()),
        "alignment_splits_required",
    )
    _require(
        set(expected_tokenizer_files) == {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
        and all(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
            for value in expected_tokenizer_files.values()
        )
        and expected_tokenizer_files["chat_template.jinja"] == PRISTINE_TEMPLATE_SHA256,
        "pinned_tokenizer_hashes_required",
    )
    required = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "test_size": None,
        "train_on_completions_only": True,
        "train_on_last_assistant_only": True,
        "force_chat_template": True,
        "assistant_message_template": ASSISTANT_PREFIX,
        "packing": False,
        "max_length": 4096,
        "bf16": True,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
    }
    _require(
        all(
            key in config and config[key] == value and type(config[key]) is type(value)
            for key, value in required.items()
        )
        and "use_cpu" not in config
        and isinstance(config.get("chat_template"), str)
        and config.get("dataset") == [str(dataset_path)],
        "aligned_gpu_recipe_required",
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    _require(not cache_dir.resolve().is_relative_to(dataset_path.resolve()), "proof_cache_must_be_outside_dataset")
    config_digest = _digest(config)
    try:
        assets = _tokenizer_assets(cache_dir, expected_tokenizer_files)
    except Exception:
        raise ValueError("pinned_tokenizer_assets_unavailable") from None
    environment = {
        key: value
        for key, value in os.environ.items()
        if not re.search(r"(?:TOKEN|SECRET|PASSWORD|API_KEY|CREDIT_CODE)", key, re.IGNORECASE)
    }
    environment.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        HF_HOME=str(cache_dir),
        HF_DATASETS_CACHE=str(cache_dir / "datasets"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    with tempfile.TemporaryDirectory(prefix="alignment-proof-", dir=cache_dir) as temporary:
        request, output = Path(temporary) / "request.json", Path(temporary) / "proof.json"
        request.write_text(
            json.dumps(
                {
                    "dataset_path": str(dataset_path),
                    "expected_splits": expected_splits,
                    "config": config,
                    "assets": assets,
                }
            )
        )
        command = [
            sys.executable,
            "-m",
            "competition.ledgerpay.training_alignment",
            "--proof-input",
            str(request),
            "--proof-output",
            str(output),
        ]
        try:
            completed = subprocess.run(
                command, env=environment, capture_output=True, text=True, timeout=PROOF_TIMEOUT_SECONDS, check=False
            )
            result = json.loads(output.read_text()) if output.is_file() else {}
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            _proof_failure(
                cache_dir, {"error_type": type(exc).__name__, "reason": "alignment_cpu_proof_did_not_complete"}
            )
    if completed.returncode != 0 or not isinstance(result, dict) or result.get("passed") is not True:
        _proof_failure(cache_dir, result if isinstance(result, dict) else {})
    _require(
        result.get("supervision_contract") == SUPERVISION_CONTRACT
        and result.get("decision_rows") == sum(len(rows) for rows in expected_splits.values())
        and result.get("split_row_counts") == {name: len(rows) for name, rows in expected_splits.items()}
        and result.get("gpu_config_sha256") == config_digest
        and _digest(config) == config_digest
        and result.get("verifier_sha256") == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        and result.get("gpu_used") is False
        and result.get("weights_loaded") is False,
        "alignment_cpu_proof_contract_mismatch",
    )
    return result


def _check_label_batches(rows, collator, batch_size: int) -> dict:
    checked = actor = body = eos = history = padding = 0
    for offset in range(0, len(rows), batch_size):
        selected = rows[offset : offset + batch_size]
        batch = collator([dict(row["example"]) for row in selected])
        _require(
            all(batch[key].device.type == "cpu" for key in ("input_ids", "labels", "attention_mask")), "non_cpu_tensor"
        )
        _require(not (batch["labels"][batch["attention_mask"] == 0] != -100).any(), "padding_supervised")
        padding += int((batch["attention_mask"] == 0).sum())
        for index, row in enumerate(selected):
            real = batch["attention_mask"][index].bool()
            ids, labels = batch["input_ids"][index][real].tolist(), batch["labels"][index][real].tolist()
            _require(ids == row["example"]["input_ids"], "collator_changed_tokens")
            allowed = set(row["actor_positions"]) | set(row["body_positions"]) | set(row["eos_positions"])
            _require(
                all(
                    label == (ids[position] if position in allowed else -100) for position, label in enumerate(labels)
                ),
                "assistant_ownership_mismatch",
            )
            actor += len(row["actor_positions"])
            body += len(row["body_positions"])
            eos += len(row["eos_positions"])
            history += row["actor_positions"][0]
            checked += 1
    return {
        "passed": True,
        "batch_size": batch_size,
        "decision_rows": checked,
        "actor_marker_tokens_supervised": actor,
        "json_tokens_supervised": body,
        "terminators_supervised": eos,
        "history_tokens_masked": history,
        "padding_tokens_masked": padding,
        "ownership_mismatches": 0,
    }


def _runtime_alignment_cpu(request: dict) -> dict:
    import torch  # noqa: PLC0415 -- optional CPU proof backend, never loaded by ordinary dataset helpers
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415
    from trl import SFTConfig  # noqa: PLC0415

    from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: PLC0415
    from halo.configs.parser import HaloArgumentParser  # noqa: PLC0415
    from halo.configs.script_arguments import ModelArguments  # noqa: PLC0415
    from halo.configs.sft import SFTScriptArguments  # noqa: PLC0415
    from halo.data.chat_render import tokenize_training_conversation  # noqa: PLC0415
    from halo.data.collators.factory import select_data_collator  # noqa: PLC0415
    from halo.data.completion_spans import PADDED_SPAN_POLICY, resolve_completion_spans  # noqa: PLC0415
    from halo.data.pipeline.text_rows import text_render_kwargs  # noqa: PLC0415
    from halo.data.sources.loading import load_datasets  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415
    from halo.model_loading.tokenizer_setup import configure_run_tokenizer  # noqa: PLC0415

    config, assets = request["config"], request["assets"]
    _require(
        not torch.cuda.is_initialized() and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "cpu_isolation_required"
    )
    _require(PADDED_SPAN_POLICY["include_marker"] is True, "native_actor_marker_policy_changed")
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    values = deepcopy(config)
    values["use_cpu"] = True
    script, training, model, _ = parser.parse_dict(values)
    _require(training.bf16 is True and script.test_size is None, "gpu_recipe_changed")
    # Cache files can be symlinks into HF blobs. Stage only the four verified metadata assets locally.
    with tempfile.TemporaryDirectory(prefix="tokenizer-") as temporary:
        tokenizer_dir = Path(temporary)
        for name, source in assets.items():
            (tokenizer_dir / name).write_bytes(Path(source).read_bytes())
        original = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, use_fast=True)
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True, use_fast=True)
    _require(original.is_fast and tokenizer.is_fast, "fast_tokenizer_required")
    pristine = original.chat_template
    _require(Path(script.chat_template).read_text() == aligned_chat_template(pristine), "aligned_template_mismatch")
    tokenizer = configure_run_tokenizer(
        script, None, tokenizer, training.max_length, embeddings_sharded=lambda _: False
    )
    loaded = load_datasets(
        script.dataset, script.test_size, script.dataset_ratio, conversation_field=script.conversation_field
    )
    expected = request["expected_splits"]
    _require(
        set(loaded) == {"train", "test"} and all(list(loaded[name]) == rows for name, rows in expected.items()),
        "halo_split_rows_changed",
    )
    case_ids = {
        name: {json.loads(row["prompt"][1]["content"])["case"]["case_id"] for row in rows}
        for name, rows in expected.items()
    }
    _require(not case_ids["train"] & case_ids["test"], "case_split_overlap")
    configuration = json.loads(Path(assets["config.json"]).read_text())
    model_type = configuration.pop("model_type")
    model_config = AutoConfig.for_model(model_type, **configuration)
    model_config._attn_implementation = model.attn_implementation
    if hasattr(model_config, "text_config"):
        model_config.text_config._attn_implementation = model.attn_implementation
    generation = GenerationConfig.from_model_config(model_config)
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation)
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        packing=False,
        padding_free=False,
        assistant_message_template=script.assistant_message_template,
        train_on_last_assistant_only=True,
        model_config=model_config,
        generation_config=generation,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
    )
    rows = []
    marker_ids = tokenizer(ASSISTANT_PREFIX, add_special_tokens=False)["input_ids"]
    for dataset in loaded.values():
        for row in dataset:
            messages = row["prompt"]
            history = messages[:-1]
            body = messages[-1]["content"].strip()
            historical = original.apply_chat_template(
                history, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            production = original.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            _require(production == historical + ASSISTANT_PREFIX, "pristine_actor_prefix_changed")
            _require(
                tokenizer.apply_chat_template(
                    history, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
                == historical
                and tokenizer.apply_chat_template(
                    history, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                == production,
                "historical_turns_changed",
            )
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            _require(rendered == production + body + "<turn|>\n", "training_generation_prefix_mismatch")
            encoded = tokenize_training_conversation(tokenizer, messages, row, eos_ids, **text_render_kwargs(script))
            offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
            history_ids = tokenizer(historical, add_special_tokens=False)["input_ids"]
            prefix_ids = tokenizer(production, add_special_tokens=False)["input_ids"]
            _require(
                prefix_ids == history_ids + marker_ids
                and encoded["input_ids"][: len(prefix_ids)] == prefix_ids
                and encoded["input_ids"] == offsets["input_ids"],
                "token_prefix_mismatch",
            )
            _require(len(encoded["input_ids"]) <= training.max_length, "decision_exceeds_context_limit")
            start, stop = len(production), len(production) + len(body)
            body_positions = [
                index for index, (left, right) in enumerate(offsets["offset_mapping"]) if right > start and left < stop
            ]
            eos_positions = [
                index
                for index, token in enumerate(encoded["input_ids"])
                if index >= len(prefix_ids) and token in eos_ids
            ]
            _require(body_positions and eos_positions, "target_or_terminator_missing")
            rows.append(
                {
                    "example": {"input_ids": encoded["input_ids"], "attention_mask": [1] * len(encoded["input_ids"])},
                    "actor_positions": list(range(len(history_ids), len(prefix_ids))),
                    "body_positions": body_positions,
                    "eos_positions": eos_positions,
                }
            )
    production_batch = _check_label_batches(rows, collator, 1)
    padding_batch = _check_label_batches(rows, collator, 4)
    _require(not torch.cuda.is_initialized(), "proof_initialized_cuda")
    return {
        "schema": 1,
        "passed": True,
        "supervision_contract": SUPERVISION_CONTRACT,
        "decision_rows": len(rows),
        "split_row_counts": {name: len(dataset) for name, dataset in loaded.items()},
        "split_case_counts": {name: len(ids) for name, ids in case_ids.items()},
        "case_disjoint": True,
        "production_and_training_prefix_byte_and_token_equal": True,
        "historical_turns_unchanged": True,
        "actor_marker_token_ids": marker_ids,
        "actor_marker_token_count": len(marker_ids),
        "actor_marker_examples": [
            {
                "decision_index": index,
                "positions": row["actor_positions"],
                "token_ids": marker_ids,
                "labels": marker_ids,
                "decoded": [tokenizer.decode([token]) for token in marker_ids],
            }
            for index, row in enumerate(rows[:4])
        ],
        "production_batch": production_batch,
        "padding_batch": padding_batch,
        "maximum_sequence_tokens": max(len(row["example"]["input_ids"]) for row in rows),
        "cpu_proof_only_override": {"use_cpu": True},
        "original_gpu_bf16": True,
        "gpu_config_sha256": _digest(config),
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "stock_completion_policy_sha256": hashlib.sha256(
            Path(inspect.getsourcefile(resolve_completion_spans)).read_bytes()
        ).hexdigest(),
        "native_include_marker": True,
        "tokenizer_files": {
            name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in assets.items()
        },
        "packages": {name: importlib.metadata.version(name) for name in ("datasets", "transformers", "torch", "trl")},
        "scope": "all_rows_actual_stock_halo_cpu_alignment_and_native_actor_mask_proof",
        "gpu_used": False,
        "weights_loaded": False,
        "generation_or_scoring_api_calls": False,
        "model_quality_validated": False,
    }


def _proof_main() -> int:
    parser = argparse.ArgumentParser(description="Isolated internal CPU proof; no training or model execution")
    parser.add_argument("--proof-input", type=Path, required=True)
    parser.add_argument("--proof-output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = _runtime_alignment_cpu(json.loads(args.proof_input.read_text()))
    except Exception as exc:
        result = {"schema": 1, "passed": False, "error_type": type(exc).__name__}
        result["failure_frames"] = [
            {"filename": frame.filename[:256], "line": frame.lineno, "function": frame.name[:80]}
            for frame in traceback.extract_tb(exc.__traceback__)[-8:]
        ]
        if isinstance(exc, _AlignmentFailure):
            result["reason"] = exc.reason
    args.proof_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(_proof_main())
