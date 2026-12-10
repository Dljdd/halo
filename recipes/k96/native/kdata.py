"""Current K custody and decision-value masking; native imports occur only in actor jobs."""

import copy
import hashlib
import importlib.metadata
import inspect
import json
import marshal
import os
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
COUNTS = {"train": 768, "internal_ce": 384}
SPLITS = {"train": "train", "internal_ce": "test"}
DATASET_NAMES = {"dataset_dict.json"} | {
    split + "/" + leaf
    for split in ("train", "test")
    for leaf in ("data-00000-of-00001.arrow", "dataset_info.json", "state.json")
}


def physical_path(path, *, allow_missing=False):
    """Require current canonical local custody; no provider alias is inferred."""
    path = Path(path)
    require(path.is_absolute() and ".." not in path.parts, "Canonical absolute local path required")
    require(
        path.resolve(strict=not allow_missing) == path and not path.is_symlink(),
        "Use physical local inputs with no symlink ancestry",
    )
    return path


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pin(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def file_pin(path, cap=64 * 1024**3):
    path = physical_path(path)
    require(
        path.is_absolute() and path.resolve() == path and path.is_file() and not path.is_symlink(),
        "Physical absolute regular file required: " + str(path),
    )
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            size += len(chunk)
            require(size <= cap, "File exceeds explicit bound")
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    require(
        all(
            getattr(before, key) == getattr(after, key)
            for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ),
        "Input changed while read",
    )
    return {"bytes": size, "sha256": digest.hexdigest()}


def read(path, expected, cap=64 * 1024**2):
    path = physical_path(path)
    require(expected["bytes"] <= cap and file_pin(path, cap) == expected, "Input raw SHA/size differs")
    raw = Path(path).read_bytes()
    require(pin(raw) == expected, "Input changed after hash")
    return raw


def save(path, value):
    with physical_path(path, allow_missing=True).open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def inventory(root, names=None):
    result = {}
    for path in root.rglob("*"):
        require(not path.is_symlink() and (path.is_file() or path.is_dir()), "Special/linked dataset entry")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            require(names is None or name in names, "Unexpected dataset file")
            result[name] = file_pin(path)
    require(names is None or set(result) == set(names), "Exact seven-file DatasetDict required")
    return result


def stable_code_constant(value):
    """Typed immutable CodeType constants; no marshal interning/reference flags."""
    if value is None or value is Ellipsis:
        return {"type": "none" if value is None else "ellipsis"}
    if type(value) in (bool, int, str):
        return {"type": type(value).__name__, "value": value}
    if type(value) is float:
        return {"type": "float", "hex": value.hex()}
    if type(value) is complex:
        return {"type": "complex", "real": value.real.hex(), "imag": value.imag.hex()}
    if type(value) is bytes:
        return {"type": "bytes", "hex": value.hex()}
    if isinstance(value, types.CodeType):
        return stable_code_payload(value)
    if type(value) is tuple:
        return {"type": "tuple", "items": [stable_code_constant(item) for item in value]}
    if type(value) is frozenset:
        return {"type": "frozenset", "items": sorted([stable_code_constant(item) for item in value], key=canonical)}
    raise ValueError("Unsupported immutable code constant: " + type(value).__name__)


def stable_code_payload(code):
    """Same immutable live-code scope as the old guard, without marshal representation state."""
    return {
        "type": "code",
        "co_code": code.co_code.hex(),
        "co_consts": [stable_code_constant(item) for item in code.co_consts],
        **{
            name: getattr(code, name)
            for name in (
                "co_argcount",
                "co_posonlyargcount",
                "co_kwonlyargcount",
                "co_nlocals",
                "co_stacksize",
                "co_flags",
                "co_name",
                "co_qualname",
                "co_filename",
                "co_firstlineno",
            )
        },
        **{name: list(getattr(code, name)) for name in ("co_names", "co_varnames", "co_freevars", "co_cellvars")},
        "co_exceptiontable": code.co_exceptiontable.hex(),
        "co_linetable": code.co_linetable.hex(),
    }


def stable_live_code_sha256(call):
    code = getattr(getattr(call, "__func__", call), "__code__", None)
    return pin(canonical(stable_code_payload(code)))["sha256"] if code is not None else None


def callable_pin(call):
    path = Path(inspect.getsourcefile(call)).resolve()
    return {
        "path": str(path),
        **file_pin(path, 64 * 1024**2),
        "module": call.__module__,
        "qualname": call.__qualname__,
        "live_code_sha256": stable_live_code_sha256(call),
        "live_code_fingerprint_contract": "typed-immutable-CodeType-tree-v1-no-marshal-intern-flags",
        "callable_source_sha256": hashlib.sha256(inspect.getsource(call).encode()).hexdigest(),
    }


def runtime_identity(*, diagnostics=False):
    from datasets import load_from_disk  # noqa: PLC0415 - optional native backend
    from transformers import AutoTokenizer  # noqa: PLC0415 - optional native backend

    from halo.data.chat_render import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        render_chat_template,
        tokenize_rendered,
    )
    from halo.data.collators.factory import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        select_data_collator,
    )
    from halo.data.collators.padded import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        DataCollatorForCompletionOnlyLM,
    )
    from halo.data.completion_spans import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        resolve_completion_spans,
    )
    from halo.data.pipeline.text_rows import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        build_chat_row_processor,
        render_row_conversation,
        tokenize_training_row,
    )
    from halo.data.turn_markers import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        resolve_eos_token_ids,
    )
    from halo.model_loading.tokenizer_setup import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        configure_run_tokenizer,
    )

    calls = {
        "configure_run_tokenizer": configure_run_tokenizer,
        "build_chat_row_processor": build_chat_row_processor,
        "render_row_conversation": render_row_conversation,
        "tokenize_training_row": tokenize_training_row,
        "render_chat_template": render_chat_template,
        "tokenize_rendered": tokenize_rendered,
        "select_data_collator": select_data_collator,
        "padded_collator": DataCollatorForCompletionOnlyLM,
        "resolve_completion_spans": resolve_completion_spans,
        "resolve_eos_token_ids": resolve_eos_token_ids,
        "native_tokenizer_loader": AutoTokenizer.from_pretrained,
        "raw_dataset_loader": load_from_disk,
    }
    versions = {
        name: importlib.metadata.version(name)
        for name in ("halo", "torch", "transformers", "tokenizers", "trl", "datasets")
    }
    expected = json.loads((ROOT / "requirements.json").read_bytes())["runtime"]["versions"]
    # These are actual installed sources/live callables, not stale NativeB source claims.
    identity = {"versions": versions, "api_sources": {name: callable_pin(call) for name, call in calls.items()}}
    if diagnostics:
        return {
            "identity": identity,
            "expected_versions": expected,
            "expected_versions_match": versions == expected,
            "diagnostics": {
                "legacy_marshal_code_sha256": {
                    name: (
                        hashlib.sha256(
                            marshal.dumps(getattr(getattr(call, "__func__", call), "__code__", None))
                        ).hexdigest()
                        if getattr(getattr(call, "__func__", call), "__code__", None) is not None
                        else None
                    )
                    for name, call in calls.items()
                },
                "legacy_marshal_hashes_are_not_admission_or_equality_fields": True,
            },
        }
    require(versions == expected, "Exact actual training image package versions required")
    return identity


def source_inventory():
    roster = json.loads((ROOT / "source-inventory.json").read_bytes())
    actual = {path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*") if path.is_file()}
    require(
        actual == set(roster["files"]) | {"source-inventory.json"}, "Exact current local native source roster required"
    )
    require(not any(path.is_symlink() for path in ROOT.rglob("*")), "No linked local native sources allowed")
    for name, expected in roster["files"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Safe current source path required")
        require(file_pin(ROOT / name) == expected, "Current K source bytes differ: " + name)
    return file_pin(ROOT / "source-inventory.json")


def load_rows(spec):
    data = Path(spec["data_root"])
    require(
        {"train.jsonl", "internal_ce.jsonl", "row-metadata.jsonl"} <= set(spec["data_files"]),
        "Frozen K corpus and char-span metadata required",
    )
    # Only the explicitly declared small new K data files are read.
    for name, expected in spec["data_files"].items():
        require(Path(name).name == name and name.endswith((".json", ".jsonl")), "Direct K input files only")
        read(data / name, expected)
    rows = {}
    for split, count in COUNTS.items():
        raw = read(data / (split + ".jsonl"), spec["data_files"][split + ".jsonl"])
        lines = raw.splitlines()
        require(raw.endswith(b"\n") and len(lines) == count, "Exact K row count/newline required")
        rows[split] = []
        for line in lines:
            row = json.loads(line)
            require(canonical(row) == line and set(row) == {"prompt"}, "Canonical prompt-only K row required")
            require(
                [item["role"] for item in row["prompt"]] == ["system", "user", "assistant"],
                "Exact three turns required",
            )
            rows[split].append(row)
    metadata = [
        json.loads(line)
        for line in read(data / "row-metadata.jsonl", spec["data_files"]["row-metadata.jsonl"]).splitlines()
    ]
    require(len(metadata) == sum(COUNTS.values()), "All1152 row span metadata required")
    position = 0
    for split, count in COUNTS.items():
        for index in range(count):
            row, meta = rows[split][index], metadata[position]
            require(
                meta["split"] == split
                and meta["index"] == index
                and meta["row_sha256"] == pin(canonical(row))["sha256"]
                and meta["target_sha256"] == pin(row["prompt"][-1]["content"].encode())["sha256"],
                "Ordered K row/raw target custody differs",
            )
            value_spans(row, meta)
            position += 1
    return rows, metadata


def value_spans(row, meta):
    target = row["prompt"][-1]["content"]
    obj = json.loads(target)
    require(
        json.dumps(obj, separators=(",", ":"), allow_nan=False) == target and target.isascii(),
        "Exact compact ASCII target required; preserve original protocol field order",
    )
    spans = []
    for field in ("disposition", "next_action"):
        value = obj[field]
        require(
            type(value) is str and value and not any(c in value for c in ('"', "\\")), "Simple decision value required"
        )
        prefix = json.dumps(field) + ":" + json.dumps(value)
        require(target.count(prefix) == 1, "Unique exact decision field required")
        start = target.index(prefix) + len(json.dumps(field)) + 2
        spans.append({"field": field, "start": start, "end": start + len(value), "value": value})
    require(
        sorted(meta["decision_value_spans"], key=lambda s: s["field"]) == sorted(spans, key=lambda s: s["field"]),
        "Metadata spans must select exactly the two actual JSON string contents",
    )
    return target, spans


def setup(spec, *, hash_weights=False):
    from transformers import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        AutoConfig,
        AutoTokenizer,
        GenerationConfig,
    )

    from halo.data.collators.factory import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        select_data_collator,
    )
    from halo.data.pipeline.text_rows import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        build_chat_row_processor,
    )
    from halo.data.turn_markers import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        resolve_eos_token_ids,
    )
    from halo.model_loading.tokenizer_setup import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        configure_run_tokenizer,
    )

    requirements = json.loads((ROOT / "requirements.json").read_bytes())
    hub = physical_path(Path(spec["base_cache"]))
    assets = physical_path(
        hub / ("models--" + requirements["model"].replace("/", "--")) / "snapshots" / requirements["revision"]
    )
    logical_assets = assets
    spec["_base_file_bindings"] = {}
    for name, expected in requirements["base_files"].items():
        if hash_weights or name in {
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        }:
            physical = physical_path(assets / name)
            require(file_pin(physical) == expected, "Original BASE raw SHA differs")
            spec["_base_file_bindings"][name] = {
                "logical_snapshot_file": str(logical_assets / name),
                "physical_file": str(physical),
                "verified": expected,
            }
    os.environ["HF_HUB_CACHE"] = str(hub)
    # HF constants may have been imported already by the actor. Direct local
    # tokenizer paths are used below; model runtime starts with this env set.
    recipe_raw = read(ROOT / "fixed-recipe.json", requirements["recipe"])
    recipe = json.loads(recipe_raw)
    recipe["dataset"] = [str(Path(spec["run_root"]) / "bake/raw-dataset")]
    recipe["chat_template"] = str(ROOT / "assets/training.jinja")
    recipe["output_dir"] = str(Path(spec["run_root"]) / "training")
    read(ROOT / "assets/training.jinja", requirements["training_template"])
    defaults = {
        "padding_free": False,
        "model_supports_system_role": True,
        "interleaved_thinking": False,
        "tokenizer_backend": "hf",
        "system_prompt": None,
        "tools_field": None,
        "reasoning_effort_field": None,
        "added_special_tokens": None,
        "eos_token": None,
        "bos_token": None,
        "pad_to_multiple_of": None,
    }
    args = SimpleNamespace(**{**defaults, **recipe})
    tokenizer = AutoTokenizer.from_pretrained(str(assets), trust_remote_code=False, local_files_only=True)
    tokenizer.padding_side = "right"
    tokenizer = configure_run_tokenizer(args, None, tokenizer, 8192, embeddings_sharded=lambda _: False)
    require(
        pin(tokenizer.chat_template.encode()) == requirements["training_template"],
        "Exact derivative template required",
    )
    config = AutoConfig.from_pretrained(str(assets), trust_remote_code=False, local_files_only=True)
    config._attn_implementation = "sdpa"
    generation = GenerationConfig.from_pretrained(str(assets), local_files_only=True)
    eos = resolve_eos_token_ids(tokenizer, config, generation)
    processor = build_chat_row_processor(tokenizer, 8192, "prompt", eos_token_ids=eos)
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=True,
        train_on_last_assistant_only=True,
        assistant_message_template=recipe["assistant_message_template"],
        packing=False,
        padding_free=False,
        model_config=config,
        generation_config=generation,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        emit_varlen_one_document=True,
    )
    return recipe, tokenizer, processor, collator, eos


def check_row(row, meta, tokenizer, processor, collator, eos):
    from halo.data.chat_render import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        tokenize_rendered,
    )
    from halo.data.completion_spans import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        PADDED_SPAN_POLICY,
        resolve_completion_spans,
    )
    from halo.data.pipeline.rejected_rows import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        is_valid_example,
    )
    from halo.data.pipeline.text_rows import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        render_row_conversation,
        tokenize_training_row,
    )

    target, spans = value_spans(row, meta)
    text = render_row_conversation(row, tokenizer, conversation_field="prompt")
    require(text.count(target) == 1 and text.endswith(target + "<turn|>\n"), "Exact final assistant target required")
    start = text.index(target)
    baseline = tokenize_training_row(row, tokenizer, eos, conversation_field="prompt")
    encoded = processor(copy.deepcopy(row))
    require(is_valid_example(encoded) and encoded == baseline, "Native preprocessing changed/dropped a K row")
    ids = encoded["input_ids"]
    require(
        0 < len(ids) <= 8192 and encoded["attention_mask"] == [1] * len(ids),
        "Full untruncated8192 native row required",
    )
    # Direct real-tokenizer offsets refer to the actual full rendered stream.
    # Their IDs must equal both native tokenization paths, including BOS/EOS.
    offset_encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False, padding=False
    )
    native_encoded = tokenize_rendered(tokenizer, text, truncation=False, padding=False)
    require(
        offset_encoded["input_ids"] == native_encoded["input_ids"] == ids,
        "Actual offset tokenizer/native/preprocessed token IDs differ",
    )
    offsets = [list(pair) for pair in offset_encoded["offset_mapping"]]
    require(len(offsets) == len(ids), "Every actual token requires an offset")
    stock = collator([copy.deepcopy(encoded)])
    require(
        stock["input_ids"][0].tolist() == ids and stock["attention_mask"][0].tolist() == encoded["attention_mask"],
        "Stock collator changed IDs/masks",
    )
    stock_labels = stock["labels"][0].tolist()
    starts, ends = resolve_completion_spans(
        ids,
        collator.response_token_ids,
        eos,
        train_on_last_assistant_only=True,
        span_bounds=collator.span_bounds,
        **PADDED_SPAN_POLICY,
    )
    require(len(starts) == len(ends) == 1 and starts[0] <= ends[0], "Actual final assistant span required")
    content_tokens = [
        index for index, (left, right) in enumerate(offsets) if left < start + len(target) and right > start
    ]
    require(
        content_tokens and ids[ends[0]] in eos and ends[0] - content_tokens[0] + 1 <= 768,
        "Original full-target-plus-terminator output capacity required",
    )
    selected, coverage = [], {span["field"]: set() for span in spans}
    for index, (left, right) in enumerate(offsets):
        fields = []
        for span in spans:
            lower, upper = start + span["start"], start + span["end"]
            if left < upper and right > lower:
                fields.append(span["field"])
                coverage[span["field"]].update(range(max(left, lower), min(right, upper)))
        if fields:
            require(
                start <= left < right <= start + len(target)
                and starts[0] <= index <= ends[0]
                and stock_labels[index] == ids[index],
                "Critical token must be inside the actual assistant content/native loss span",
            )
            selected.append({"index": index, "id": ids[index], "start": left, "end": right, "fields": fields})
    for span in spans:
        require(
            coverage[span["field"]] == set(range(start + span["start"], start + span["end"])),
            "Every decision-value character must be covered by actual selected token offsets",
        )
    indices = [token["index"] for token in selected]
    require(indices, "Every row requires nonempty decision supervision")
    labels = [ids[i] if i in set(indices) else -100 for i in range(len(ids))]
    proof = {
        "split": meta["split"],
        "index": meta["index"],
        "row_sha256": meta["row_sha256"],
        "target_sha256": meta["target_sha256"],
        "full_tokens": len(ids),
        "full_render_sha256": pin(text.encode())["sha256"],
        "input_ids_sha256": pin(canonical(ids))["sha256"],
        "attention_mask_sha256": pin(canonical(encoded["attention_mask"]))["sha256"],
        "stock_labels_sha256": pin(canonical(stock_labels))["sha256"],
        "selected_labels_sha256": pin(canonical(labels))["sha256"],
        "assistant_content_span": [start, start + len(target)],
        "native_assistant_token_span": [starts[0], ends[0]],
        "assistant_target_with_terminator_tokens": ends[0] - content_tokens[0] + 1,
        "decision_value_spans": spans,
        "selected_tokens": selected,
        "selected_token_count": len(indices),
        "stock_supervised_token_count": sum(v != -100 for v in stock_labels),
    }
    return encoded, proof


class DecisionValueCollator:
    """Run the real stock collator unchanged, then restrict labels to verified value tokens."""

    def __init__(self, original, proofs):
        self.original = original
        self.by_ids = {}
        for row in proofs:
            key = row["input_ids_sha256"]
            if key in self.by_ids:
                require(self.by_ids[key]["selected_tokens"] == row["selected_tokens"], "Ambiguous token mask")
            self.by_ids[key] = row

    def __call__(self, features):
        batch = self.original(features)
        for index, feature in enumerate(features):
            ids = list(feature["input_ids"])
            proof = self.by_ids[pin(canonical(ids))["sha256"]]
            actual_ids = batch["input_ids"][index].tolist()
            attention = batch["attention_mask"][index].tolist()
            require(
                actual_ids[: len(ids)] == ids
                and attention[: len(ids)] == [1] * len(ids)
                and all(v == 0 for v in attention[len(ids) :]),
                "Original right-padded batch IDs/masks differ",
            )
            original = batch["labels"][index].tolist()
            require(
                pin(canonical(original[: len(ids)]))["sha256"] == proof["stock_labels_sha256"],
                "Actual stock batch labels differ from CPU mask proof",
            )
            chosen = {token["index"] for token in proof["selected_tokens"]}
            for offset in range(len(actual_ids)):
                if offset not in chosen:
                    batch["labels"][index, offset] = -100
                else:
                    require(original[offset] == ids[offset], "Value token falls outside native assistant supervision")
            require(
                pin(canonical(batch["labels"][index].tolist()[: len(ids)]))["sha256"]
                == proof["selected_labels_sha256"],
                "Actual critical-only batch labels differ",
            )
        return batch


def verify_loaded_rows(datasets, bindings, *, tokenized=False):
    """Same content/order checks as J, with current actual K CPU bindings."""
    for split, native in SPLITS.items():
        digest = hashlib.sha256()
        count = 0
        for row in datasets[native]:
            value = row["input_ids"] if tokenized else row
            if not tokenized:
                require(set(row) == {"prompt"}, "Native loader changed raw K schema")
            digest.update(canonical(value) + b"\n")
            count += 1
        expected = bindings["tokenized_rows"][split] if tokenized else bindings["corpus_files"][split + ".jsonl"]
        require(
            digest.hexdigest() == expected["ids_sha256" if tokenized else "sha256"] and count == COUNTS[split],
            "Native row content/order/count differs from actual K CPU proof",
        )


def training_mask_proofs(plan, tokenizer, collator, train_rows, ce_rows, eos):
    """Fresh native consumer rederives every span/mask before trainer construction."""
    from halo.data.pipeline.text_rows import (  # noqa: PLC0415 - optional native backend; source-only checks do not require it
        build_chat_row_processor,
    )

    rows, metadata = load_rows(plan["actor_spec"])
    expected = [json.loads(line) for line in read(Path(plan["row_proof_path"]), plan["row_proof"]).splitlines()]
    require(len(expected) == sum(COUNTS.values()), "Actual all-row CPU mask proof required")
    processor = build_chat_row_processor(tokenizer, 8192, "prompt", eos_token_ids=eos)
    native = {"train": train_rows, "internal_ce": ce_rows}
    done = []
    for meta in metadata:
        split, index = meta["split"], meta["index"]
        encoded, proof = check_row(rows[split][index], meta, tokenizer, processor, collator, eos)
        require(
            dict(native[split][index]) == encoded and proof == expected[len(done)],
            "Fresh native training row/mask differs from actual CPU proof",
        )
        done.append(proof)
    return done
