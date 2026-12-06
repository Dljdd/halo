"""Inspect actual Halo completion-only labels without loading weights or using a GPU."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
from collections import Counter
from pathlib import Path

import torch
import transformers
import yaml
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.chat_render import render_conversation, tokenize_rendered, tokenize_training_conversation
from halo.data.collators.factory import select_data_collator
from halo.data.turn_markers import resolve_eos_token_ids


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row_hash(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare_row(row, tokenizer, eos_ids, maximum):
    messages = row["prompt"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("SFT row must contain prompt messages")
    if any(set(message) != {"role", "content"} or not isinstance(message["content"], str) for message in messages):
        raise ValueError("This proof requires the stored string-message training contract")
    render_kwargs = {
        "conversation_field": "prompt", "system_prompt": None,
        "model_supports_system_role": True, "add_generation_prompt": False,
        "interleaved_thinking": False, "tools_field": None, "reasoning_effort_field": None,
    }
    rendered = render_conversation(tokenizer, messages, row, **render_kwargs)
    encoded = tokenize_training_conversation(tokenizer, messages, row, eos_ids, **render_kwargs)
    offset_encoded = tokenize_rendered(tokenizer, rendered, return_offsets_mapping=True, truncation=False, padding=False)
    if encoded["input_ids"][:len(offset_encoded["input_ids"])] != offset_encoded["input_ids"]:
        raise ValueError("Offset tokenizer and actual training tokenizer disagree")
    if len(encoded["input_ids"]) > maximum:
        raise ValueError("SFT row exceeds the configured max_length")
    if len(encoded["input_ids"]) - len(offset_encoded["input_ids"]) not in (0, 1):
        raise ValueError("Actual training tokenizer added an unexpected suffix")
    expected = [False] * len(encoded["input_ids"])
    spans = []
    if messages[0]["role"] not in ("system", "user"):
        raise ValueError("Stored demonstrations must start with a masked system or user message")
    prefix_before = ""
    offsets = list(offset_encoded["offset_mapping"])
    for index, message in enumerate(messages):
        prefix_after = render_conversation(tokenizer, messages[:index + 1], row, **render_kwargs)
        if not prefix_after.startswith(prefix_before) or not rendered.startswith(prefix_after):
            raise ValueError("Per-message renders do not preserve character ownership")
        start, stop = len(prefix_before), len(prefix_after)
        if message["role"] == "assistant":
            action = json.loads(message["content"])
            if not isinstance(action, dict) or action.get("action") not in ("lookup", "finish"):
                raise ValueError("Assistant demonstration is not a protocol action")
            segment = rendered[start:stop]
            body = message["content"].strip()
            body_offset = segment.find(body)
            if body_offset < 0:
                raise ValueError("Assistant action body was altered by rendering")
            body_start = start + body_offset
            body_stop = body_start + len(body)
            turn_stop = stop
            body_positions = []
            turn_positions = []
            for position, (left, right) in enumerate(offsets):
                if right > left and left >= start and right <= turn_stop:
                    expected[position] = True
                    turn_positions.append(position)
                if right > body_start and left < body_stop:
                    body_positions.append(position)
            if not body_positions or not turn_positions:
                raise ValueError("Assistant demonstration contains no body tokens")
            terminators = [position for position in turn_positions if encoded["input_ids"][position] in eos_ids]
            if not terminators:
                raise ValueError("Assistant demonstration has no configured turn terminator")
            spans.append({"body_positions": body_positions, "terminators": terminators, "kind": action["action"]})
        prefix_before = prefix_after
    appended_closer = len(encoded["input_ids"]) > len(offsets)
    if appended_closer:
        if messages[-1]["role"] != "assistant" or encoded["input_ids"][-1] not in eos_ids:
            raise ValueError("Unexpected final assistant-turn closure")
        expected[-1] = True
        spans[-1]["terminators"].append(len(encoded["input_ids"]) - 1)
    return {
        "example": {"input_ids": encoded["input_ids"], "attention_mask": [1] * len(encoded["input_ids"])},
        "expected": expected, "spans": spans, "row_sha256": row_hash(messages),
        "roles": Counter(message["role"] for message in messages), "appended_closer": appended_closer,
    }


def inspect_batches(rows, collator, batch_size):
    result = {"batch_size": batch_size, "row_count": 0, "assistant_action_count": 0,
              "action_kinds": Counter(), "role_message_counts": Counter(),
              "trainable_tokens": 0, "masked_real_tokens": 0, "padding_tokens_checked": 0,
              "assistant_eos_labels_checked": 0, "mismatched_label_count": 0,
              "minimum_action_trainable_tokens": None, "maximum_action_trainable_tokens": 0,
              "errors": []}
    for offset in range(0, len(rows), batch_size):
        current = rows[offset:offset + batch_size]
        batch = collator([dict(row["example"]) for row in current])
        ids, labels, attention = batch["input_ids"], batch["labels"], batch["attention_mask"]
        if ids.ndim != 2 or ids.shape != labels.shape or ids.shape != attention.shape:
            raise ValueError("Actual collator produced unexpected tensor shapes")
        padding = attention == 0
        result["padding_tokens_checked"] += int(padding.sum())
        bad_padding = int((labels[padding] != -100).sum())
        if bad_padding:
            result["errors"].append({"kind": "trainable_padding", "count": bad_padding})
        for index, row in enumerate(current):
            actual_ids = ids[index][attention[index].bool()].tolist()
            actual_labels = labels[index][attention[index].bool()].tolist()
            if actual_ids != row["example"]["input_ids"]:
                raise ValueError("Collator changed real-token identity or order")
            mismatches = sum(label != -100 and (not assistant_owned or label != token)
                             for token, label, assistant_owned in zip(actual_ids, actual_labels, row["expected"], strict=True))
            if mismatches:
                result["errors"].append({"kind": "label_ownership_mismatch", "row_sha256": row["row_sha256"], "count": mismatches})
            result["mismatched_label_count"] += mismatches
            result["trainable_tokens"] += sum(label != -100 for label in actual_labels)
            result["masked_real_tokens"] += sum(label == -100 for label in actual_labels)
            result["role_message_counts"].update(row["roles"])
            for span in row["spans"]:
                body_tokens = sum(actual_labels[position] != -100 for position in span["body_positions"])
                if body_tokens != len(span["body_positions"]) or not body_tokens:
                    result["errors"].append({"kind": "assistant_action_not_fully_supervised", "row_sha256": row["row_sha256"]})
                result["assistant_eos_labels_checked"] += len(span["terminators"])
                if any(actual_labels[position] != actual_ids[position] for position in span["terminators"]):
                    result["errors"].append({"kind": "assistant_eos_masked", "row_sha256": row["row_sha256"]})
                result["assistant_action_count"] += 1
                result["action_kinds"][span["kind"]] += 1
                minimum = result["minimum_action_trainable_tokens"]
                result["minimum_action_trainable_tokens"] = body_tokens if minimum is None else min(minimum, body_tokens)
                result["maximum_action_trainable_tokens"] = max(result["maximum_action_trainable_tokens"], body_tokens)
            result["row_count"] += 1
    result["passed"] = not result["errors"] and result["row_count"] == len(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--generation-config", type=Path)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=600)
    parser.add_argument("--padding-batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.padding_batch_size < 2:
        raise ValueError("Padding stress batch must have at least two rows")
    recipe = yaml.safe_load(args.recipe.read_text())
    if recipe["packing"] or not recipe["train_on_completions_only"]:
        raise ValueError("This proof targets the unpacked completion-only recipe")
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Independent character ownership requires actual fast-tokenizer offsets")
    if tokenizer.pad_token != recipe["pad_token"]:
        raise ValueError("Checkpoint pad token does not match the training recipe")
    configuration = json.loads(args.model_config.read_text())
    model_type = configuration.pop("model_type")
    model_config = AutoConfig.for_model(model_type, **configuration)
    model_config._attn_implementation = recipe["attn_implementation"]
    if hasattr(model_config, "text_config"):
        model_config.text_config._attn_implementation = recipe["attn_implementation"]
    generation_config = (GenerationConfig.from_dict(json.loads(args.generation_config.read_text()))
                         if args.generation_config else GenerationConfig.from_model_config(model_config))
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    collator = select_data_collator(
        tokenizer=tokenizer, train_on_completions_only=True,
        packing=False, padding_free=False,
        assistant_message_template=recipe["assistant_message_template"],
        use_context_parallel=False, train_on_last_assistant_only=False,
        model_config=model_config, generation_config=generation_config,
        per_device_train_batch_size=recipe["per_device_train_batch_size"],
        per_device_eval_batch_size=recipe["per_device_eval_batch_size"],
        emit_varlen_one_document=True,
    )
    if type(collator).__name__ != "DataCollatorForCompletionOnlyLM":
        raise ValueError("Factory selected a different collator route")
    raw = [json.loads(line) for line in args.train.read_text().splitlines()]
    if len(raw) != args.expected_rows:
        raise ValueError("SFT dataset row count differs from the expected count")
    rows = [prepare_row(row, tokenizer, eos_ids, recipe["max_length"]) for row in raw]
    production = inspect_batches(rows, collator, recipe["per_device_train_batch_size"])
    padded = inspect_batches(rows, collator, args.padding_batch_size)
    source_objects = {"factory": select_data_collator, "collator": type(collator),
                      "training_tokenizer": tokenize_training_conversation, "render_tokenizer": tokenize_rendered,
                      "turn_terminators": resolve_eos_token_ids}
    report = {
        "passed": production["passed"] and padded["passed"] and padded["padding_tokens_checked"] > 0,
        "scope": "actual_halo_collator_labels_for_all_stored_sft_rows_not_model_quality",
        "dataset": {"sha256": sha(args.train), "row_count": len(raw)},
        "recipe_sha256": sha(args.recipe),
        "tokenizer_assets": {name: sha(args.tokenizer / name) for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")},
        "model_config_sha256": sha(args.model_config),
        "generation_config_sha256": sha(args.generation_config) if args.generation_config else None,
        "generation_config_source": "supplied_local_file" if args.generation_config else "model_config_fallback",
        "collator_class": f"{type(collator).__module__}.{type(collator).__name__}",
        "resolved_eos_ids": sorted(eos_ids), "pad_token_id": tokenizer.pad_token_id,
        "assistant_message_template": recipe["assistant_message_template"],
        "production_shape": production, "padding_stress": padded,
        "independent_oracle": "Per-message template character ownership and fast-tokenizer offsets, never the collator span resolver",
        "label_contract": "All user/system/BOS/padding masked; assistant JSON action bodies and EOS supervised. Assistant-owned headers and trailing whitespace may be masked or supervised.",
        "added_final_assistant_closer_count": sum(row["appended_closer"] for row in rows),
        "sources": {name: {"path": inspect.getfile(value), "sha256": sha(Path(inspect.getfile(value)))}
                    for name, value in source_objects.items()},
        "versions": {"halo": importlib.metadata.version("halo"), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "script_sha256": sha(Path(__file__)),
        "model_weights_loaded": False, "model_forward_executed": False, "gpu_used": False,
        "cuda_initialized": torch.cuda.is_initialized(), "training_or_model_quality_verified": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"passed": report["passed"], "row_count": len(rows),
                      "assistant_actions": production["assistant_action_count"],
                      "production_label_mismatches": production["mismatched_label_count"],
                      "padding_tokens_checked": padded["padding_tokens_checked"],
                      "output": str(args.output)}, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
