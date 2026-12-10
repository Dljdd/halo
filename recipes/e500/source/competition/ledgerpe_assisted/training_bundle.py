"""Selected-row Arrow export and mechanical identities for the E curriculum."""

import hashlib
import importlib.metadata
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.training_alignment import PRISTINE_TEMPLATE_SHA256, aligned_chat_template
from competition.ledgerpe_curriculum import frontend

ORIGINAL_SOURCE_SHA256 = "8a676643b862db76e461ebe40d0921254eb49f175446605c14b1109da458ae92"
ASSISTED_SOURCE_SHA256 = "175193fc9b63e70360fc1996200d55ffa4e1bc79db0ab7af3187e76365a98559"
EFFECTIVE_CONFIG_SHA256 = "2a79948740a66a313d6e6942ca179f302b129e0413fdc7fefcf80bf4b5c7fa39"
FILE_CAP = 64 * 1024**2
TOTAL_CAP = 256 * 1024**2
SOURCE_ROW_HASH_CONTRACT = "sha256_canonical_ordered_selected_decision_rows_per_unique_case_all_variants"
INPUT_ALIAS = Path("/inputs")
INPUT_VOLUME_ROOT = Path("/__modal/volumes/vo-xtN2pto9uInbf2TH9bxp0W")
TOKENIZER_SHA256 = (
    ("tokenizer.json", "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"),
    ("tokenizer_config.json", "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633"),
    ("chat_template.jinja", PRISTINE_TEMPLATE_SHA256),
)
CONFIG_TYPES = (
    (
        bool,
        frozenset(
            {
                "bf16",
                "force_chat_template",
                "gradient_checkpointing",
                "packing",
                "push_to_hub",
                "remove_unused_columns",
                "save_only_model",
                "train_on_completions_only",
                "train_on_last_assistant_only",
                "trust_remote_code",
                "use_peft",
            }
        ),
    ),
    (
        int,
        frozenset(
            {
                "data_seed",
                "dataloader_num_workers",
                "eval_steps",
                "expert_parallel_size",
                "gradient_accumulation_steps",
                "logging_steps",
                "lora_alpha",
                "lora_r",
                "max_length",
                "max_steps",
                "per_device_eval_batch_size",
                "per_device_train_batch_size",
                "save_steps",
                "save_total_limit",
                "seed",
                "warmup_steps",
            }
        ),
    ),
    (
        str,
        frozenset(
            {
                "assistant_message_template",
                "attn_implementation",
                "chat_template",
                "conversation_field",
                "eval_strategy",
                "lr_scheduler_type",
                "model_name_or_path",
                "model_revision",
                "moe_balancing",
                "output_dir",
                "pad_token",
                "report_to",
                "save_strategy",
            }
        ),
    ),
    (list, frozenset({"dataset", "lora_target_modules"})),
    (float, frozenset({"learning_rate"})),
    (type(None), frozenset({"test_size"})),
)
CONFIG_KEYS = frozenset().union(*(names for _, names in CONFIG_TYPES))


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _json(raw: bytes):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            _need(name not in result, "Duplicate export JSON field")
            result[name] = value
        return result

    def nonfinite(_):
        raise ValueError("Nonfinite export JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def _regular(path: Path, cap: int = FILE_CAP) -> bytes:
    _need(
        path.is_file() and not path.is_symlink() and path.resolve() == path.absolute(),
        "Input must be a canonical regular file",
    )
    _need(path.stat().st_size <= cap, "Input exceeds its byte cap")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    _need(len(raw) <= cap, "Input grew beyond its byte cap")
    return raw


def verify_bound_pins() -> None:
    """Refuse exports or native execution until the actual E source and complete recipe are frozen."""
    _need(
        all(
            type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin)
            for pin in (ORIGINAL_SOURCE_SHA256, ASSISTED_SOURCE_SHA256, EFFECTIVE_CONFIG_SHA256)
        ),
        "E source and recipe pins are unbound",
    )


def verify_recipe(raw: bytes) -> dict:
    """Require every declared field, exact scalar types and the entire reviewed effective recipe pin."""
    _need(
        type(EFFECTIVE_CONFIG_SHA256) is str and re.fullmatch("[0-9a-f]{64}", EFFECTIVE_CONFIG_SHA256),
        "E effective recipe pin is unbound",
    )
    config = _json(raw)
    _need(isinstance(config, dict) and set(config) == CONFIG_KEYS, "Complete 44-key recipe required")
    _need(
        all(type(config[name]) is kind for kind, names in CONFIG_TYPES for name in names), "Recipe scalar types differ"
    )
    _need(
        all(all(type(item) is str for item in config[name]) for name in ("dataset", "lora_target_modules")),
        "Recipe list element types differ",
    )
    _need(
        config["bf16"] is True
        and config["model_name_or_path"] == MODEL
        and config["model_revision"] == REVISION
        and config["output_dir"] == "/tmp/ledgerpay-smoke/ledgerpe-evidence-e-500/checkpoints",
        "Pinned BF16 model configuration required",
    )
    _need(_sha(_canonical(config)) == EFFECTIVE_CONFIG_SHA256, "Complete effective recipe pin differs")
    return config


def selected_case_row_hashes(expected_splits: dict) -> dict:
    """Hash each case's ordered selected rows, retaining every history variant."""
    result = {}
    for split, rows in expected_splits.items():
        cases = defaultdict(list)
        for row in rows:
            case_id = _json(row["prompt"][1]["content"].encode())["case"]["case_id"]
            cases[case_id].append(row)
        result[split] = {case_id: _sha(_canonical(selected)) for case_id, selected in cases.items()}
    return result


def build_mechanical_manifest(manifest: dict, expected_splits: dict, template: str, tokenizer_files: dict) -> dict:
    """Bind selected rows to the unchanged generic native validator's per-case identity fields."""
    hashes = selected_case_row_hashes(expected_splits)
    _need(set(expected_splits) == set(manifest["splits"]) == {"train", "test"}, "Both E splits required")
    for name, rows in expected_splits.items():
        split = manifest["splits"][name]
        _need(
            type(split["row_count"]) is int
            and type(split["case_count"]) is int
            and len(rows) == split["row_count"]
            and set(hashes[name]) == set(split["case_ids"])
            and len(hashes[name]) == split["case_count"]
            and [_sha(_canonical(row)) for row in rows] == split["ordered_row_sha256"],
            "Selected mechanical row or case identity differs",
        )
    return {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "datasets_version": "5.0.1",
        "source_sha256": manifest["source_sha256"],
        "split_seed": frontend.SPLIT_SEED,
        "validation_cases": manifest["splits"]["test"]["case_count"],
        "template_sha256": _sha(template.encode()),
        "pristine_template_sha256": PRISTINE_TEMPLATE_SHA256,
        "tokenizer_files": tokenizer_files,
        "source_row_sha256_contract": SOURCE_ROW_HASH_CONTRACT,
        "splits": {
            name: {**summary, "source_row_sha256": hashes[name]} for name, summary in manifest["splits"].items()
        },
    }


def canonical_input_root(root: Path) -> Path:
    """Accept canonical local staging or only the explicitly pinned provider root alias.

    Descendants remain canonical regular files; this is not permission to follow
    links anywhere inside an input bundle or to relocate its lexical recipe paths.
    """
    canonical = root.resolve(strict=True)
    allowed_alias = (
        INPUT_VOLUME_ROOT is not None and root == INPUT_ALIAS and root.is_symlink() and canonical == INPUT_VOLUME_ROOT
    )
    _need(
        root.is_dir()
        and (allowed_alias or (not root.is_symlink() and canonical == root.absolute()))
        and canonical.is_dir()
        and not canonical.is_symlink()
        and canonical.resolve(strict=True) == canonical.absolute(),
        "Input root must be canonical or the pinned /inputs provider alias",
    )
    return canonical


def inventory(root: Path) -> dict:
    """Hash only the newly staged local export, refusing links, special files and oversized contents."""
    root = canonical_input_root(root)
    files, total = {}, 0
    for path in sorted(root.rglob("*")):
        _need(not path.is_symlink() and (path.is_file() or path.is_dir()), "Linked or special export entry")
        if path.is_file():
            raw = _regular(path)
            total += len(raw)
            _need(total <= TOTAL_CAP, "Export exceeds its total byte cap")
            files[path.relative_to(root).as_posix()] = {"bytes": len(raw), "sha256": _sha(raw)}
    return files


def export_training_bundle(
    source_path: Path, source_sha256: str, output: Path, tokenizer_paths: dict[str, Path], recipe_path: Path
) -> dict:
    """Write one fresh local bundle after full source, recipe and saved-Arrow reconstruction checks."""
    verify_bound_pins()
    _need(
        not output.exists() and not output.is_symlink() and output.resolve() == output.absolute(),
        "Export requires a fresh canonical output",
    )
    _need(output.parent.is_dir(), "Export parent must already exist")
    _need(source_sha256 == ORIGINAL_SOURCE_SHA256, "Use the pinned original teaching source")
    source = _regular(source_path)
    _need(_sha(source) == source_sha256, "Original teaching source pin differs")
    recipe_raw = _regular(recipe_path, 1024**2)
    config = verify_recipe(recipe_raw)
    expected_tokenizer = dict(TOKENIZER_SHA256)
    _need(set(tokenizer_paths) == set(expected_tokenizer), "All three original tokenizer assets required")
    assets = {name: _regular(path) for name, path in tokenizer_paths.items()}
    _need(
        all(_sha(assets[name]) == value for name, value in expected_tokenizer.items()),
        "Original tokenizer asset pin differs",
    )
    template = aligned_chat_template(assets["chat_template.jinja"].decode())
    assisted_manifest, expected_rows, audit, assisted_source = frontend.prepare_training(source, source_sha256)
    _need(_sha(assisted_source) == ASSISTED_SOURCE_SHA256, "Assisted source differs from the reviewed transformation")
    mechanical_manifest = build_mechanical_manifest(assisted_manifest, expected_rows, template, expected_tokenizer)
    _need(importlib.metadata.version("datasets") == "5.0.1", "Arrow export requires datasets5.0.1")
    from datasets import Dataset, DatasetDict, load_from_disk  # noqa: PLC0415 -- optional local Arrow backend.

    with tempfile.TemporaryDirectory(prefix=".assisted-export-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        (stage / "original-source-trajectories.jsonl").write_bytes(source)
        (stage / "source-trajectories.jsonl").write_bytes(assisted_source)
        (stage / "gemma-aligned.jinja").write_text(template)
        (stage / "gemma-smoke.yaml").write_bytes(recipe_raw)
        for name, value in (
            ("assisted-manifest.json", assisted_manifest),
            ("alignment-manifest.json", mechanical_manifest),
            ("rationale-audit.json", audit),
        ):
            (stage / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        DatasetDict({name: Dataset.from_list(rows) for name, rows in expected_rows.items()}).save_to_disk(
            str(stage / "aligned-dataset"), max_shard_size="8MB"
        )
        loaded = load_from_disk(str(stage / "aligned-dataset"))
        _need(isinstance(loaded, DatasetDict) and set(loaded) == set(expected_rows), "Saved Arrow splits differ")
        row_hashes = {}
        for name, expected in expected_rows.items():
            actual = loaded[name].to_list()
            _need(
                actual == expected and _canonical(actual) == _canonical(expected),
                "Saved Arrow row bytes or values differ",
            )
            row_hashes[name] = [_sha(_canonical(row)) for row in actual]
        _need(_regular(source_path) == source, "Original teaching source changed during export")
        _need(_regular(recipe_path, 1024**2) == recipe_raw, "Effective recipe changed during export")
        _need(
            all(_regular(tokenizer_paths[name]) == raw for name, raw in assets.items()),
            "Tokenizer assets changed during export",
        )
        files = inventory(stage)
        _need(not output.exists() and not output.is_symlink(), "Output appeared during export")
        stage.rename(output)
    return {
        "schema": 1,
        "purpose": "local_assisted_Arrow_export_not_native_or_model_validation",
        "original_source_sha256": source_sha256,
        "source_sha256": _sha(assisted_source),
        "effective_config_sha256": _sha(_canonical(config)),
        "files": files,
        "splits": {
            name: {"case_count": assisted_manifest["splits"][name]["case_count"], "row_count": len(rows)}
            for name, rows in expected_rows.items()
        },
        "ordered_Arrow_row_sha256": row_hashes,
        "saved_Arrow_all_rows_verified": True,
        "old_build_plan_or_strict_loader_invoked": False,
        "native_all_row_proof_executed": False,
        "model_or_GPU_used": False,
        "provider_calls": 0,
        "publication_performed": False,
    }
