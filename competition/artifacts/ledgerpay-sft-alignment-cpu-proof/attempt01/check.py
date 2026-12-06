"""Prove aligned TRAIN decision rendering, split preservation and actual Halo labels on CPU."""

import hashlib
import inspect
import json
from pathlib import Path

import torch
from datasets import Dataset, DatasetDict
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from trl import SFTConfig

from competition.ledgerpay.training_alignment import (
    ASSISTANT_PREFIX,
    aligned_chat_template,
    case_splits,
    decision_rows,
)
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.chat_render import tokenize_training_conversation
from halo.data.collators.factory import select_data_collator
from halo.data.pipeline.text_rows import text_render_kwargs
from halo.data.sources.loading import load_datasets
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.tokenizer_setup import configure_run_tokenizer

ROOT = Path("/proof")
OUTPUT = Path("/tmp/alignment-cpu-proof.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_id(row):
    return json.loads(row["prompt"][1]["content"])["case"]["case_id"]


def inspect_batches(rows, collator, batch_size):
    checked = 0
    padding = 0
    body_tokens = 0
    eos_tokens = 0
    masked_context = 0
    for offset in range(0, len(rows), batch_size):
        selected = rows[offset : offset + batch_size]
        batch = collator([dict(row["example"]) for row in selected])
        assert all(
            batch[key].device.type == "cpu"
            for key in ("input_ids", "labels", "attention_mask")
        )
        assert not torch.any(batch["labels"][batch["attention_mask"] == 0] != -100)
        padding += int((batch["attention_mask"] == 0).sum())
        for index, row in enumerate(selected):
            real = batch["attention_mask"][index].bool()
            ids = batch["input_ids"][index][real].tolist()
            labels = batch["labels"][index][real].tolist()
            assert ids == row["example"]["input_ids"]
            assert all(
                labels[position] == -100
                for position in range(row["prefix_token_count"])
            )
            assert all(
                labels[position] == ids[position] for position in row["body_positions"]
            )
            assert row["eos_positions"] and all(
                labels[position] == ids[position] for position in row["eos_positions"]
            )
            assert all(
                label == -100 or position >= row["prefix_token_count"]
                for position, label in enumerate(labels)
            )
            assert all(
                label == -100 or label == ids[position]
                for position, label in enumerate(labels)
            )
            body_tokens += len(row["body_positions"])
            eos_tokens += len(row["eos_positions"])
            masked_context += row["prefix_token_count"]
            checked += 1
    return {
        "passed": True,
        "batch_size": batch_size,
        "decision_rows": checked,
        "target_json_tokens_checked": body_tokens,
        "target_terminators_checked": eos_tokens,
        "history_and_prefix_tokens_masked": masked_context,
        "padding_tokens_masked": padding,
        "ownership_mismatches": 0,
    }


def main():
    recipe = ROOT / "gemma-sft-aligned.yaml"
    raw_recipe = recipe.read_bytes()
    values = json.loads(raw_recipe)
    assert "use_cpu" not in values and values["bf16"] is True
    assert (
        values["test_size"] is None and values["train_on_last_assistant_only"] is True
    )
    assert values["assistant_message_template"] == ASSISTANT_PREFIX
    argument_parser = HaloArgumentParser(
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    )
    parsed_values = argument_parser.load_values([str(recipe)])
    parsed_values["use_cpu"] = True
    script, config, model, parallel = argument_parser.parse_dict(parsed_values)
    assert (
        config.bf16 is True
        and script.test_size is None
        and parallel.expert_parallel_size == 1
    )
    original = AutoTokenizer.from_pretrained(
        str(ROOT / "tokenizer"), local_files_only=True, use_fast=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT / "tokenizer"), local_files_only=True, use_fast=True
    )
    pristine = tokenizer.chat_template
    aligned = aligned_chat_template(pristine)
    template_path = Path(script.chat_template)
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_text(aligned)
    tokenizer = configure_run_tokenizer(
        script, None, tokenizer, config.max_length, embeddings_sharded=lambda _: False
    )
    assert tokenizer.chat_template == aligned
    source = ROOT / "training-cases.jsonl"
    source_hash = sha(source)
    trajectories = [json.loads(line) for line in source.read_text().splitlines()]
    assert len(trajectories) == 12
    split = case_splits(trajectories, 3)
    expanded = {
        name: [
            decision for trajectory in rows for decision in decision_rows(trajectory)
        ]
        for name, rows in split.items()
    }
    dataset_path = Path(script.dataset[0])
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    DatasetDict(
        {name: Dataset.from_list(rows) for name, rows in expanded.items()}
    ).save_to_disk(str(dataset_path))
    loaded = load_datasets(
        script.dataset,
        script.test_size,
        script.dataset_ratio,
        conversation_field=script.conversation_field,
    )
    assert set(loaded) == {"train", "test"}
    assert {name: list(rows) for name, rows in loaded.items()} == expanded
    ids = {name: {case_id(row) for row in dataset} for name, dataset in loaded.items()}
    assert (
        len(ids["train"]) == 9
        and len(ids["test"]) == 3
        and not ids["train"] & ids["test"]
    )
    config_values = json.loads((ROOT / "config.json").read_text())
    model_type = config_values.pop("model_type")
    model_config = AutoConfig.for_model(model_type, **config_values)
    model_config._attn_implementation = model.attn_implementation
    if hasattr(model_config, "text_config"):
        model_config.text_config._attn_implementation = model.attn_implementation
    generation_config = GenerationConfig.from_model_config(model_config)
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        packing=False,
        padding_free=False,
        assistant_message_template=script.assistant_message_template,
        train_on_last_assistant_only=True,
        model_config=model_config,
        generation_config=generation_config,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
    )
    assert type(collator).__name__ == "DataCollatorForCompletionOnlyLM"
    settings = text_render_kwargs(script)
    rows = []
    for dataset in loaded.values():
        for row in dataset:
            messages = row["prompt"]
            history = messages[:-1]
            body = messages[-1]["content"].strip()
            production = original.apply_chat_template(
                history,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            historical = original.apply_chat_template(
                history,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            assert (
                tokenizer.apply_chat_template(
                    history,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                )
                == historical
            )
            assert (
                tokenizer.apply_chat_template(
                    history,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                == production
            )
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            assert rendered == production + body + "<turn|>\n"
            encoded = tokenize_training_conversation(
                tokenizer, messages, row, eos_ids, **settings
            )
            offsets = tokenizer(
                rendered, add_special_tokens=False, return_offsets_mapping=True
            )
            prefix_ids = tokenizer(production, add_special_tokens=False)["input_ids"]
            assert (
                encoded["input_ids"] == offsets["input_ids"]
                and encoded["input_ids"][: len(prefix_ids)] == prefix_ids
            )
            assert len(encoded["input_ids"]) <= config.max_length
            start, stop = len(production), len(production) + len(body)
            body_positions = [
                index
                for index, (left, right) in enumerate(offsets["offset_mapping"])
                if right > start and left < stop
            ]
            eos_positions = [
                index
                for index, token in enumerate(encoded["input_ids"])
                if index >= len(prefix_ids) and token in eos_ids
            ]
            assert body_positions and eos_positions
            rows.append(
                {
                    "example": {
                        "input_ids": encoded["input_ids"],
                        "attention_mask": [1] * len(encoded["input_ids"]),
                    },
                    "body_positions": body_positions,
                    "eos_positions": eos_positions,
                    "prefix_token_count": len(prefix_ids),
                }
            )
    assert (
        sha(source) == source_hash
        and recipe.read_bytes() == raw_recipe
        and not torch.cuda.is_initialized()
    )
    report = {
        "passed": True,
        "scope": "small_existing_TRAIN_subset_actual_stock_Halo_CPU_alignment_and_mask_proof",
        "source_cases": 12,
        "decision_rows": len(rows),
        "split_case_counts": {name: len(value) for name, value in ids.items()},
        "split_row_counts": {name: len(value) for name, value in loaded.items()},
        "case_split_preserved_after_binary_Arrow_and_Halo_load": True,
        "test_size": None,
        "production_and_training_prefix_byte_and_token_equal": True,
        "historical_turns_unchanged": True,
        "last_assistant_only": True,
        "max_sequence_tokens": max(len(row["example"]["input_ids"]) for row in rows),
        "production_batch": inspect_batches(
            rows, collator, config.per_device_train_batch_size
        ),
        "padding_batch": inspect_batches(rows, collator, 4),
        "cpu_proof_only_override": {"use_cpu": True},
        "original_recipe_bf16": True,
        "original_recipe_unchanged": True,
        "recipe_sha256": sha(recipe),
        "source_cases_sha256": source_hash,
        "original_template_sha256": hashlib.sha256(pristine.encode()).hexdigest(),
        "aligned_template_sha256": hashlib.sha256(aligned.encode()).hexdigest(),
        "script_sha256": sha(Path(__file__)),
        "collator_source_sha256": sha(Path(inspect.getsourcefile(type(collator)))),
        "weights_loaded": False,
        "gpu_used": False,
        "cuda_initialized": False,
        "generation_or_scoring_api_calls": False,
        "full_replacement_training_dataset_exported": False,
        "heldout_benchmark_input": False,
        "model_quality_validated": False,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps({"passed": True, "decision_rows": len(rows), "output": str(OUTPUT)})
    )


if __name__ == "__main__":
    main()
