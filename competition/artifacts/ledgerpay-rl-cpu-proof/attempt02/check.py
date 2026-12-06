"""Check actual Halo offline-GRPO data preparation on CPU, without a model."""

import argparse
import copy
import hashlib
import importlib.metadata
import inspect
import json
import math
import platform
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.conversation import template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
from halo.data.sources.loading import load_datasets
from halo.data.turn_markers import lacks_terminator, resolve_eos_token_ids
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from scripts.training.grpo.offline import render_offline_grpo_row

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(row):
    return hashlib.sha256(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def informative(row):
    return len(row["rewards"]) >= 2 and max(row["rewards"]) != min(row["rewards"])


def inspect_raw(row, tokenizer, eos_ids, config, template_kwargs):
    if (
        not isinstance(row["prompt"], list)
        or not row["prompt"]
        or row["prompt"][-1]["role"] != "user"
    ):
        raise ValueError("Prompt must end with the visible user observation")
    if len(row["completions"]) != 3 or len(row["rewards"]) != 3:
        raise ValueError("Every collected group must contain three aligned candidates")
    if not all(
        type(reward) in (int, float) and math.isfinite(reward)
        for reward in row["rewards"]
    ):
        raise ValueError("Stored rewards must be finite")
    for completion in row["completions"]:
        if len(completion) != 1 or set(completion[0]) != {"role", "content"}:
            raise ValueError("Completion must contain one text assistant message only")
        if completion[0]["role"] != "assistant" or not isinstance(
            completion[0]["content"], str
        ):
            raise ValueError("Completion cannot contain an environment observation")
        if not isinstance(json.loads(completion[0]["content"]), dict):
            raise ValueError("Assistant content must be a protocol action object")
    rendered = render_offline_grpo_row(copy.deepcopy(row), tokenizer, **template_kwargs)
    prompt = rendered["prompt"]
    expected_prompt = render_chat_template(tokenizer, row["prompt"])
    if prompt != expected_prompt:
        raise ValueError("Actual script altered the visible prompt rendering")
    for completion, text in zip(
        row["completions"], rendered["completions"], strict=True
    ):
        full = render_chat_template(tokenizer, row["prompt"] + completion)
        if full != prompt + text or not text.startswith("<|turn>model\n"):
            raise ValueError("Assistant suffix lost prompt-prefix ownership")
        body = completion[0]["content"].strip()
        # Exact suffix equality proves all observation text stays before the assistant boundary.
        # Do not try to match action words/numbers against observations: they can overlap legitimately.
        expected = "<|turn>model\n" + body + "<turn|>\n"
        if text != expected:
            raise ValueError(
                "Rendered suffix contains something beyond its one assistant turn"
            )
    common = dict(
        truncation_mode="keep_end", joint_boundary=False, eos_token_ids=eos_ids
    )
    prompt_ids, completions = tokenize_prompt_completions(
        prompt,
        rendered["completions"],
        tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        **common,
    )
    capped_prompt, capped_completions = tokenize_prompt_completions(
        prompt,
        rendered["completions"],
        tokenizer,
        max_prompt_length=config.max_prompt_length,
        max_completion_length=config.max_completion_length,
        **common,
    )
    if prompt_ids != capped_prompt or completions != capped_completions:
        raise ValueError("Configured caps truncate a prompt or completion")
    if not prompt_ids or prompt_ids[0] != tokenizer.bos_token_id:
        raise ValueError("Prompt must carry its configured BOS")
    prefix = tokenizer("<|turn>model\n", add_special_tokens=False)["input_ids"]
    closure_count = 0
    for ids, text in zip(completions, rendered["completions"], strict=True):
        if not ids or ids[: len(prefix)] != prefix or tokenizer.bos_token_id in ids:
            raise ValueError("Completion boundary/BOS invariant failed")
        if lacks_terminator(ids, tokenizer, eos_ids):
            raise ValueError("Assistant completion lacks a configured terminator")
        direct = tokenizer(text, add_special_tokens=False)["input_ids"]
        if ids != direct:
            if ids != direct + [tokenizer.eos_token_id]:
                raise ValueError("Unexpected token addition beyond EOS closure")
            closure_count += 1
    advantages = compute_group_advantages(
        row["rewards"], config.advantage_method, config.best_completion_emphasis
    )
    if not all(math.isfinite(value) for value in advantages):
        raise ValueError("Group advantage is not finite")
    if informative(row) and not (
        any(value > 0 for value in advantages)
        and any(value < 0 for value in advantages)
    ):
        raise ValueError("Informative group lacks positive and negative policy signal")
    if not informative(row) and any(value != 0 for value in advantages):
        raise ValueError("Flat reward group unexpectedly carries policy signal")
    return {
        "prompt_input_ids": prompt_ids,
        "completion_input_ids": completions,
        "advantages": advantages,
        "eos_appended": closure_count,
    }


def inspect_collator(rows, collator, batch_size):
    checked, padding, real_prompt, real_completion = 0, 0, 0, 0
    for start in range(0, len(rows), batch_size):
        current = rows[start : start + batch_size]
        batch = collator(current)
        joined_ids, joined_attention, completion_width = (
            OfflineGRPOTrainer._joined_rows(batch)
        )
        if completion_width != batch["completion_input_ids"].shape[1]:
            raise ValueError("Trainer selected a different supervision width")
        if not torch.equal(
            joined_ids[:, -completion_width:], batch["completion_input_ids"]
        ):
            raise ValueError("Trainer's scored suffix includes prompt tokens")
        if not torch.equal(
            joined_attention[:, -completion_width:], batch["completion_attention_mask"]
        ):
            raise ValueError(
                "Trainer's scored suffix mask differs from assistant ownership"
            )
        for field in (
            "prompt_input_ids",
            "prompt_attention_mask",
            "completion_input_ids",
            "completion_attention_mask",
        ):
            if batch[field].device.type != "cpu" or batch[field].ndim != 2:
                raise ValueError("Collator created unexpected device or tensor rank")
        if not torch.isfinite(batch["advantage"]).all():
            raise ValueError("Collated advantages are not finite")
        for offset, row in enumerate(current):
            for part in ("prompt", "completion"):
                ids, mask = (
                    batch[part + "_input_ids"][offset],
                    batch[part + "_attention_mask"][offset],
                )
                expected = row[part + "_input_ids"]
                if ids[mask.bool()].tolist() != expected or int(mask.sum()) != len(
                    expected
                ):
                    raise ValueError(
                        "Collator changed real token identity or mask ownership"
                    )
                padding += int((mask == 0).sum())
                if part == "prompt":
                    real_prompt += len(expected)
                    if mask.tolist() != [0] * (len(mask) - len(expected)) + [1] * len(
                        expected
                    ):
                        raise ValueError("Prompt is not left-padded")
                else:
                    real_completion += len(expected)
                    if mask.tolist() != [1] * len(expected) + [0] * (
                        len(mask) - len(expected)
                    ):
                        raise ValueError("Completion is not right-padded")
            if (
                int(batch["group_id"][offset]) != row["group_id"]
                or int(batch["group_size"][offset]) != row["group_size"]
            ):
                raise ValueError("Collator changed group metadata")
            if not math.isclose(
                float(batch["advantage"][offset]), row["advantage"], abs_tol=1e-6
            ):
                raise ValueError("Collator changed the stored-reward advantage")
            checked += 1
    return {
        "batch_size": batch_size,
        "candidate_rows": checked,
        "prompt_context_tokens": real_prompt,
        "supervised_completion_tokens": real_completion,
        "masked_padding_tokens": padding,
        "ownership_mismatches": 0,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "tokenizer", "model-config", "recipe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    initial_hash = sha(args.data)
    argument_parser = HaloArgumentParser(
        (
            OfflineGRPOScriptArguments,
            OfflineGRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    values = argument_parser.load_values([str(args.recipe)])
    original_recipe_sha256 = sha(args.recipe)
    original_bf16 = values.get("bf16")
    if "use_cpu" in values or original_bf16 is not True:
        raise ValueError(
            "Expected the unchanged bf16 GPU training recipe without a CPU override"
        )
    # This proof constructs no trainer or model: select CPU for HF argument validation only.
    values["use_cpu"] = True
    script, config, model, parallel = argument_parser.parse_dict(values)
    if config.bf16 is not original_bf16 or sha(args.recipe) != original_recipe_sha256:
        raise ValueError("CPU proof changed the original training recipe")
    if (
        model.model_name_or_path != MODEL
        or model.model_revision != REVISION
        or not config.drop_degenerate_groups
    ):
        raise ValueError("Recipe is not the pinned offline Gemma candidate")
    if (
        script.generate_eval_examples
        or config.kl_beta != 0.0
        or parallel.expert_parallel_size != 1
    ):
        raise ValueError(
            "Proof requires no generation callback, no reference model and EP1"
        )
    if script.dataset != [str(args.data)]:
        raise ValueError("Recipe dataset does not match the mounted scored file")
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer), local_files_only=True, use_fast=True
    )
    tokenizer.model_max_length = config.max_prompt_length + config.max_completion_length
    if tokenizer.truncation_side != "right":
        raise ValueError(
            "Completion truncation side differs from the training contract"
        )
    model_values = json.loads(args.model_config.read_text())
    model_type = model_values.pop("model_type")
    model_config = AutoConfig.for_model(model_type, **model_values)
    generation_config = GenerationConfig.from_model_config(model_config)
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    raw = [json.loads(line) for line in args.data.read_text().splitlines()]
    if len(raw) != 36 or sum(len(row["completions"]) for row in raw) != 108:
        raise ValueError("Collected group/candidate count changed")
    kwargs = template_column_kwargs(script)
    independent = {
        identity(row): inspect_raw(row, tokenizer, eos_ids, config, kwargs)
        for row in raw
    }
    if len(independent) != 36:
        raise ValueError("Collected groups are duplicated")
    splits = load_datasets(
        script.dataset,
        script.test_size,
        script.dataset_ratio,
        conversation_field="prompt",
        template_columns=kwargs,
    )
    before = {name: list(dataset) for name, dataset in splits.items()}
    if {name: len(rows) for name, rows in before.items()} != {"train": 32, "test": 4}:
        raise ValueError("Actual fixed-seed split differs from 32/4")
    kept = {
        name: sum(informative(row) for row in rows) for name, rows in before.items()
    }
    if kept != {"train": 11, "test": 1}:
        raise ValueError("Actual fixed-seed split differs from 11/1 informative groups")
    if set(identity(row) for row in before["train"]) & set(
        identity(row) for row in before["test"]
    ):
        raise ValueError("Train and validation groups overlap")
    rendered = coordinated_map(
        splits,
        lambda row: render_offline_grpo_row(row, tokenizer, **kwargs),
        num_proc=config.dataset_num_proc,
        desc="Rendering actual offline groups",
    )
    train, evaluation = tokenize_offline_splits(
        rendered["train"],
        rendered["test"],
        config,
        tokenizer,
        model_config,
        generation_config,
    )
    collator = OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)
    results = {}
    for name, dataset in (("train", train), ("test", evaluation)):
        rows = list(dataset)
        if (
            len(rows) != kept[name] * 3
            or len({row["group_id"] for row in rows}) != kept[name]
        ):
            raise ValueError(
                "Actual tokenization failed to drop exactly the flat groups"
            )
        for row in rows:
            source = before[name][row["group_id"]]
            proof = independent[identity(source)]
            group = [entry for entry in rows if entry["group_id"] == row["group_id"]]
            if len(group) != 3 or row["group_size"] != 3:
                raise ValueError("Expanded group cardinality changed")
            position = next(index for index, entry in enumerate(group) if entry is row)
            if (
                row["prompt_input_ids"] != proof["prompt_input_ids"]
                or row["completion_input_ids"]
                != proof["completion_input_ids"][position]
            ):
                raise ValueError(
                    "Actual map differs from uncapped source-owned tokenization"
                )
            if not math.isclose(
                row["advantage"], proof["advantages"][position], abs_tol=1e-12
            ):
                raise ValueError("Actual map detached advantage from its stored reward")
        results[name] = {
            "groups_before_drop": len(before[name]),
            "informative_groups_kept": kept[name],
            "flat_groups_dropped": len(before[name]) - kept[name],
            "candidate_rows": len(rows),
            "production": inspect_collator(
                rows, collator, config.per_device_train_batch_size
            ),
            "padding_stress": inspect_collator(rows, collator, 4),
        }
    if sha(args.data) != initial_hash or torch.cuda.is_initialized():
        raise ValueError("Proof changed data or initialized CUDA")
    objects = {
        "loading": load_datasets,
        "script_render": render_offline_grpo_row,
        "split_tokenizer": tokenize_offline_splits,
        "tokenizer": tokenize_prompt_completions,
        "collator": OfflineGRPODataCollatorWithPadding,
        "advantages": compute_group_advantages,
        "trainer_row_join": OfflineGRPOTrainer._joined_rows,
    }
    report = {
        "passed": True,
        "scope": "actual_stock_halo_cpu_rl_data_preparation_no_trainer_or_model",
        "cpu_proof_only_override": {"use_cpu": True},
        "original_training_recipe_sha256": original_recipe_sha256,
        "original_training_recipe_bf16": original_bf16,
        "parsed_config_bf16": config.bf16,
        "original_training_recipe_modified": False,
        "model": MODEL,
        "revision": REVISION,
        "groups": len(raw),
        "candidates": 108,
        "informative_groups": sum(informative(row) for row in raw),
        "split_seed": 42,
        "actual_halo_dataset_loader_executed": True,
        "split_results": results,
        "bounds": {
            "max_prompt_tokens": max(
                len(value["prompt_input_ids"]) for value in independent.values()
            ),
            "max_completion_tokens": max(
                len(ids)
                for value in independent.values()
                for ids in value["completion_input_ids"]
            ),
            "truncated_prompts": 0,
            "truncated_completions": 0,
            "appended_eos": sum(
                value["eos_appended"] for value in independent.values()
            ),
            "eos_token_ids": sorted(eos_ids),
            "assistant_ownership_mismatches": 0,
        },
        "assets": {
            "data_sha256": initial_hash,
            "recipe_sha256": sha(args.recipe),
            "model_config_sha256": sha(args.model_config),
            "tokenizer": {
                path.name: sha(path) for path in sorted(args.tokenizer.iterdir())
            },
        },
        "stock_sources": {
            name: {
                "path": inspect.getsourcefile(obj),
                "sha256": sha(Path(inspect.getsourcefile(obj))),
            }
            for name, obj in objects.items()
        },
        "reproduction": {
            "script_sha256": sha(Path(__file__)),
            "python": platform.python_version(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "datasets", "trl", "scipy")
            },
        },
        "gpu_used": False,
        "model_weights_loaded": False,
        "forward_or_backward_run": False,
        "generation_run": False,
        "scoring_api_called": False,
        "heldout_benchmark_input": False,
        "training_or_model_quality_verified": False,
        "cuda_initialized": torch.cuda.is_initialized(),
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "groups": 36,
                "candidates": 108,
                "kept_train_groups": 11,
                "kept_validation_groups": 1,
            }
        )
    )


if __name__ == "__main__":
    main()
