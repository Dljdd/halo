"""Read-only CPU tensor audit of a recorded Gemma attention merge; never load a model or fetch files."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import itertools
import json
import math
import re
import resource
import signal
import sys
import time
from pathlib import Path
from types import MappingProxyType

try:
    import torch
    from safetensors import safe_open
except ModuleNotFoundError:
    torch = None
    safe_open = None

try:
    from peft import LoraConfig
    from peft.tuners.lora.layer import Linear as LoraLinear
except ModuleNotFoundError:
    LoraConfig = None
    LoraLinear = None

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ADAPTER_KEY = re.compile(
    r"base_model\.model\.(model\.language_model\.layers\.\d+\.self_attn\.[qkvo]_proj)\.lora_([AB])\.weight"
)
DTYPE_BYTES = MappingProxyType(
    {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "I16": 2,
        "U16": 2,
        "F16": 2,
        "BF16": 2,
        "I32": 4,
        "U32": 4,
        "F32": 4,
        "I64": 8,
        "U64": 8,
        "F64": 8,
    }
)

SOURCE_PINS = MappingProxyType(
    {
        "halo/checkpoint/tools/adapter_stream_merge.py": "7aa610f17152d637cad846344ccb0d627eeb935cf7d136e40fa2ff49c9f3b6a7",
        "halo/models/peft_adapters.py": "d4e043ace77cbcec0d166365ae2bfb9a1a7525d6afbdba3d32379085ee13b3d8",
        "peft/tuners/lora/layer.py": "330c4c3ca13f25421097fb8f1d2f5cb73c1c92ca497a52c9399461f162e8ed1a",
        "peft/utils/other.py": "ef3a46f386961443cad22ebf9bf767e5574ff710bcdf0c8408a3141f13528762",
    }
)
SOURCE_VERSIONS = MappingProxyType({"halo": "1.3.0", "peft": "0.22.0"})


def source_identity():
    """Fail closed if the installed fold source differs from the prospectively reviewed chain."""
    for name, expected in SOURCE_VERSIONS.items():
        if importlib.metadata.version(name) != expected:
            raise ValueError("Installed package differs from the reviewed fold version: " + name)
    if LoraLinear is None:
        raise RuntimeError("The reviewed PEFT Linear implementation must be installed")
    halo_spec = importlib.util.find_spec("halo")
    other_spec = importlib.util.find_spec("peft.utils.other")
    if halo_spec is None or halo_spec.origin is None or other_spec is None or other_spec.origin is None:
        raise ValueError("Installed fold source is unavailable")
    halo_root = Path(halo_spec.origin).parent
    locations = {
        "halo/checkpoint/tools/adapter_stream_merge.py": halo_root / "checkpoint/tools/adapter_stream_merge.py",
        "halo/models/peft_adapters.py": halo_root / "models/peft_adapters.py",
        "peft/tuners/lora/layer.py": Path(inspect.getfile(LoraLinear)),
        "peft/utils/other.py": Path(other_spec.origin),
    }
    files = {}
    for name, path in locations.items():
        actual = sha(path)
        if actual != SOURCE_PINS[name]:
            raise ValueError("Installed fold source differs from the reviewed SHA256: " + name)
        files[name] = {"bytes": path.stat().st_size, "sha256": actual}
    return {"verified": True, "versions": dict(SOURCE_VERSIONS), "files": files}


def verify_snapshot(provenance, checkpoint_step):
    if (
        provenance.get("status") != "structural_snapshot"
        or provenance.get("purpose") != "pre_arithmetic_structural_snapshot"
        or provenance.get("arithmetic_verified") is not False
        or provenance["plan"].get("arithmetic_audit", {}).get("required") is not True
        or provenance["plan"]["model"] != MODEL
        or provenance["plan"]["revision"] != REVISION
        or provenance["source_checkpoint"].get("passed") is not True
        or provenance["source_checkpoint"]["global_step"] != checkpoint_step
        or provenance["merged"].get("structural_verified") is not True
    ):
        raise ValueError("Expected the explicit non-servable structural snapshot of the declared checkpoint")


def tensor_sha(value):
    return hashlib.sha256(memoryview(value.contiguous().view(torch.uint8).numpy())).hexdigest()


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_inventory(root, files):
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe recorded file name")
        path = root / name
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            raise ValueError("Input file differs from the recorded experiment: " + name)


def index(root):
    weights = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if not weights or any(not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name) for name in weights.values()):
        raise ValueError("Expected regular indexed model safetensors shards")
    if {path.name for path in root.glob("*.safetensors")} != set(weights.values()):
        raise ValueError("Shard files differ from the weight index")
    observed = set()
    for name in sorted(set(weights.values())):
        with safe_open(str(root / name), framework="pt", device="cpu") as reader:
            for key in reader.keys():  # noqa: SIM118 - safetensors safe_open exposes keys(), not iteration.
                if key in observed or weights.get(key) != name:
                    raise ValueError("Duplicate tensor or inconsistent index")
                observed.add(key)
    if observed != set(weights):
        raise ValueError("Tensor coverage is incomplete")
    return weights


def adapter_pairs(adapter, config):
    if (
        config.get("peft_type") != "LORA"
        or config.get("r") != 16
        or config.get("lora_alpha") != 32
        or config.get("base_model_name_or_path") != MODEL
        or config.get("revision") != REVISION
        or config.get("bias") != "none"
        or config.get("fan_in_fan_out")
        or set(config.get("target_modules", [])) != {"q_proj", "k_proj", "v_proj", "o_proj"}
        or any(
            config.get(key)
            for key in (
                "use_dora",
                "use_rslora",
                "lora_bias",
                "modules_to_save",
                "rank_pattern",
                "alpha_pattern",
                "target_parameters",
                "trainable_token_indices",
                "alora_invocation_tokens",
                "use_qalora",
                "use_bdlora",
                "velora_config",
                "arrow_config",
                "layer_replication",
                "ensure_weight_tying",
            )
        )
    ):
        raise ValueError("This audit only supports the recorded plain rank16 alpha32 attention adapter")
    pairs = {}
    with safe_open(str(adapter), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        if len(keys) != 230:
            raise ValueError("Expected all 230 adapter tensors")
        for key in sorted(keys):
            match = ADAPTER_KEY.fullmatch(key)
            if match is None:
                raise ValueError("Unsupported adapter tensor: " + key)
            pairs.setdefault(match[1], {})[match[2]] = key
    if len(pairs) != 115 or any(set(halves) != {"A", "B"} for halves in pairs.values()):
        raise ValueError("Expected exactly 115 complete A/B pairs")
    return pairs


def verify_alias_scope(config, weights, pairs):
    text = config["text_config"]
    layers = text["layer_types"]
    if text.get("num_kv_shared_layers") != 0 or text.get("attention_k_eq_v") is not True or len(layers) != 30:
        raise ValueError("This audit requires the recorded Gemma4 attention geometry")
    shared = []
    for number, kind in enumerate(layers):
        prefix = f"model.language_model.layers.{number}.self_attn"
        if kind == "full_attention":
            shared.append(number)
            if (
                prefix + ".k_proj.weight" not in weights
                or prefix + ".v_proj.weight" in weights
                or prefix + ".v_proj" in pairs
            ):
                raise ValueError("Unexpected separate V storage in a K-equals-V full-attention layer")
        elif kind != "sliding_attention":
            raise ValueError("Unexpected attention layer type")
        elif prefix + ".v_proj.weight" not in weights or prefix + ".v_proj" not in pairs:
            raise ValueError("Sliding-attention V projection is missing")
    if shared != [5, 11, 17, 23, 29]:
        raise ValueError("Recorded full-attention layer allocation changed")
    return {
        "num_kv_shared_layers": 0,
        "attention_k_eq_v": True,
        "full_attention_k_used_as_v_layers": shared,
        "inference_alias_execution_verified": False,
    }


def raw_digest(reader, key, chunk_bytes):
    """Hash bounded contiguous blocks in stored row-major order, splitting wide rows as needed."""
    view = reader.get_slice(key)
    shape = tuple(view.get_shape())
    digest = hashlib.sha256()
    if view.get_dtype() not in DTYPE_BYTES:
        raise ValueError("Unsupported stored dtype in bounded byte audit: " + key)
    item_bytes = DTYPE_BYTES[view.get_dtype()]
    if type(chunk_bytes) is not int or chunk_bytes < item_bytes:
        raise ValueError("Chunk budget must fit at least one stored element")
    if not shape:
        value = reader.get_tensor(key)
        digest.update(memoryview(value.reshape(1).view(torch.uint8).numpy()))
        return digest.hexdigest(), 1
    elements = math.prod(shape)
    if elements == 0:
        return digest.hexdigest(), 0
    axis = 0
    suffix_bytes = math.prod(shape[1:]) * item_bytes
    while suffix_bytes > chunk_bytes:
        axis += 1
        suffix_bytes //= shape[axis]
    block_rows = chunk_bytes // suffix_bytes
    trailing = (slice(None),) * (len(shape) - axis - 1)
    for prefix in itertools.product(*(range(size) for size in shape[:axis])):
        leading = tuple(slice(index, index + 1) for index in prefix)
        for start in range(0, shape[axis], block_rows):
            selection = leading + (slice(start, min(start + block_rows, shape[axis])),) + trailing
            value = view[selection]
            digest.update(memoryview(value.contiguous().view(torch.uint8).numpy()))
            del value
    return digest.hexdigest(), elements


def available_ram():
    lines = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(line for line in lines if line.startswith("MemAvailable:")).split()[1]) * 1024
    root = Path("/sys/fs/cgroup")
    for limit_name, used_name in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        limit = root / limit_name
        if limit.is_file() and limit.read_text().strip() != "max":
            available = min(
                available,
                max(0, int(limit.read_text()) - int((root / used_name).read_text())),
            )
    return available


def peft_fold(weight, a, b):
    if LoraConfig is None or LoraLinear is None:
        raise RuntimeError("The optional stock PEFT reference requires PEFT in the pinned CPU image")
    base = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    base.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
    config = LoraConfig(r=16, lora_alpha=32, use_rslora=False, use_dora=False, lora_bias=False)
    layer = LoraLinear(base, "default", config=config, r=16, lora_alpha=32)
    layer.lora_A["default"].weight.data = a
    layer.lora_B["default"].weight.data = b
    layer.merge(safe_merge=True)
    return layer.get_base_layer().weight.detach().clone()


def versions():
    result = {}
    for name in ("torch", "safetensors", "peft", "transformers"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def audit(args):
    if torch is None or safe_open is None:
        raise RuntimeError("Run this local-file-only audit in the pinned Halo CPU image with torch and safetensors")
    if not 1 <= args.threads <= 4 or not 1 <= args.chunk_mib <= 64 or not 1 <= args.deadline_seconds <= 900:
        raise ValueError("CPU audit bounds exceed the reviewed limits")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_default_device("cpu")
    if available_ram() < 8 * 1024**3:
        raise ValueError("The audit requires at least 8 GiB of available host/cgroup RAM")
    source_proof = source_identity()
    base, adapter, merged = args.base_dir, args.adapter_dir, args.merged_dir
    public_audit = json.loads(args.base_hf_integrity.read_text())
    if (
        public_audit["model"] != MODEL
        or public_audit["revision"] != REVISION
        or public_audit.get("all_served_inventory_files_independently_matched") is not True
    ):
        raise ValueError("Expected the independently checked pinned public base receipt")
    base_files = {
        name: {"bytes": record["recorded_bytes"], "sha256": record["recorded_sha256"]}
        for name, record in public_audit["checks"].items()
    }
    provenance_path = args.merge_provenance
    provenance = json.loads(provenance_path.read_text())
    verify_snapshot(provenance, args.expected_checkpoint_step)
    verify_inventory(base, base_files)
    verify_inventory(merged, provenance["merged"]["files"])
    checkpoint_files = provenance["plan"]["checkpoint_inventory"]["files"]
    verify_inventory(
        adapter,
        {name: checkpoint_files[name] for name in ("adapter_config.json", "adapter_model.safetensors")},
    )
    config = json.loads((adapter / "adapter_config.json").read_text())
    pairs = adapter_pairs(adapter / "adapter_model.safetensors", config)
    base_weights, merged_weights = index(base), index(merged)
    if set(base_weights) != set(merged_weights) or len(base_weights) != 1013:
        raise ValueError("Expected matching complete 1013-tensor base and merged layouts")
    targets = {module + ".weight": halves for module, halves in pairs.items()}
    if not set(targets) <= set(base_weights):
        raise ValueError("An adapter target has no independent exact stored-key mapping")
    alias = verify_alias_scope(json.loads((base / "config.json").read_text()), base_weights, pairs)
    rows = []
    consumed = set()
    with (
        torch.no_grad(),
        safe_open(str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as adapter_reader,
    ):
        for key in sorted(base_weights):
            with (
                safe_open(str(base / base_weights[key]), framework="pt", device="cpu") as left,
                safe_open(str(merged / merged_weights[key]), framework="pt", device="cpu") as right,
            ):
                left_view, right_view = left.get_slice(key), right.get_slice(key)
                shape = tuple(left_view.get_shape())
                if shape != tuple(right_view.get_shape()) or left_view.get_dtype() != right_view.get_dtype():
                    raise ValueError("Stored tensor shape or dtype changed: " + key)
                row = {"key": key, "shape": list(shape), "dtype": left_view.get_dtype()}
                if key not in targets:
                    old_digest, count = raw_digest(left, key, args.chunk_mib * 1024**2)
                    new_digest, _ = raw_digest(right, key, args.chunk_mib * 1024**2)
                    row.update(
                        kind="unadapted",
                        elements=count,
                        base_sha256=old_digest,
                        merged_sha256=new_digest,
                        bitwise_equal=old_digest == new_digest,
                    )
                else:
                    if len(shape) != 2 or math.prod(shape) * 4 > 128 * 1024**2:
                        raise ValueError("Adapted matrix exceeds the bounded 128MiB fp32 delta budget")
                    halves = targets[key]
                    a = adapter_reader.get_tensor(halves["A"]).float()
                    b = adapter_reader.get_tensor(halves["B"]).float()
                    if tuple(a.shape) != (16, shape[1]) or tuple(b.shape) != (
                        shape[0],
                        16,
                    ):
                        raise ValueError("Adapter rank or target orientation mismatch")
                    weight, actual = left.get_tensor(key), right.get_tensor(key)
                    if weight.dtype != torch.bfloat16:
                        raise ValueError("Recorded adapted base weights must be bf16")
                    delta = (b @ a) * 2.0
                    expected = (weight.float() + delta).to(weight.dtype)
                    finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
                    equal = finite and torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
                    error = float((expected.float() - actual.float()).abs().max()) if finite else None
                    peft_equal = None
                    if args.check_peft and finite:
                        reference = peft_fold(weight, a, b)
                        peft_equal = torch.equal(reference.view(torch.uint8), actual.view(torch.uint8))
                        del reference
                    row.update(
                        kind="adapted",
                        adapter_keys=halves,
                        scaling=2.0,
                        finite=finite,
                        bitwise_equal=equal,
                        base_sha256=tensor_sha(weight),
                        merged_sha256=tensor_sha(actual),
                        expected_sha256=tensor_sha(expected),
                        analytic_bitwise_equal=equal,
                        stock_peft_bitwise_equal=peft_equal,
                        max_abs_stored_dtype_error=error,
                        stored_update_nonzero_elements=int(torch.count_nonzero(expected != weight))
                        if finite
                        else None,
                        float32_delta_nonzero_elements=int(torch.count_nonzero(delta)) if finite else None,
                        float32_delta_absmax=float(delta.abs().max()) if finite else None,
                    )
                    consumed.update(halves.values())
                    del a, b, weight, actual, delta, expected
                rows.append(row)
    if len(consumed) != 230:
        raise ValueError("Some saved adapter tensor was not audited")
    passed = all(row["bitwise_equal"] for row in rows)
    return {
        "schema": 1,
        "purpose": "merge_tensor_arithmetic_audit",
        "arithmetic_verified": passed,
        "source_identity": source_proof,
        "status": "tensor_arithmetic_verified" if passed else "tensor_mismatch",
        "complete": True,
        "adapter_tensors_consumed": len(consumed),
        "adapted_projection_count": len(targets),
        "unadapted_tensor_count": len(rows) - len(targets),
        "tensor_count": len(rows),
        "model": MODEL,
        "revision": REVISION,
        "checkpoint_step": args.expected_checkpoint_step,
        "base_integrity_receipt_sha256": sha(args.base_hf_integrity),
        "stock_peft_reference_requested": args.check_peft,
        "merge_provenance_sha256": sha(provenance_path),
        "alias_scope": alias,
        "arithmetic": "cast_bf16(base.float32 + 2.0 * (B.float32 @ A.float32)); no PEFT/Halo fold helper reused",
        "rows": rows,
        "threads": args.threads,
        "chunk_mib": args.chunk_mib,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "versions": versions(),
        "numerical_forward_equivalence_established": False,
        "limitations": [
            "No model forward was run. Exact weight arithmetic does not establish adapter-versus-merged logits or cross-engine equality.",
            "A mismatch can reflect fp32 GEMM/rounding order; retain its exact errors and investigate rather than relaxing the pass criterion.",
            "All files must already exist locally. This script never downloads weights or calls a remote service.",
            "Optional PEFT safe_merge rounds delta to bf16 before adding, unlike the reviewed Halo linear fold; it is diagnostic and never gates analytic success.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "base-dir",
        "adapter-dir",
        "merged-dir",
        "base-hf-integrity",
        "merge-provenance",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=name == "output")
    parser.add_argument("--expected-checkpoint-step", type=int)
    parser.add_argument("--source-preflight", action="store_true")
    parser.add_argument("--check-peft", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--deadline-seconds", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.deadline_seconds <= 900:
        parser.error("Use a deadline between one and 900 seconds")
    if args.source_preflight:
        args.output = args.output.resolve()
        if args.output.exists() or not args.output.parent.is_dir():
            parser.error("Source preflight needs a new output file in an existing directory")
        result = {
            "schema": 1,
            "purpose": "merge_arithmetic_source_preflight",
            "status": "source_identity_verified",
            "arithmetic_verified": False,
            "numerical_forward_equivalence_established": False,
        }
        try:
            result["source_identity"] = source_identity()
        except Exception as exc:
            result.update(status="failed", error_type=type(exc).__name__, message=str(exc))
            save(args.output, result)
            raise
        save(args.output, result)
        return
    if args.expected_checkpoint_step is None or args.expected_checkpoint_step < 1:
        parser.error("Use a positive checkpoint step")
    for name in ("base_dir", "adapter_dir", "merged_dir", "base_hf_integrity", "merge_provenance"):
        if getattr(args, name) is None:
            parser.error("Full arithmetic audit requires --" + name.replace("_", "-"))
    args.base_dir, args.adapter_dir, args.merged_dir = (
        path.resolve(strict=True) for path in (args.base_dir, args.adapter_dir, args.merged_dir)
    )
    args.output = args.output.resolve()
    inputs = (args.base_dir, args.adapter_dir, args.merged_dir)
    if len(set(inputs)) != 3 or not all(path.is_dir() for path in inputs):
        raise ValueError("Inputs must be three distinct existing directories")
    if (
        args.output.exists()
        or not args.output.parent.is_dir()
        or any(args.output.is_relative_to(path) for path in inputs)
    ):
        raise ValueError("Use a new output file in an existing directory outside all read-only inputs")
    started = time.monotonic()

    def expired(signum, frame):
        raise RuntimeError("Bounded CPU arithmetic audit deadline reached")

    signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.deadline_seconds)
    try:
        result = audit(args)
    except Exception as exc:
        save(
            args.output,
            {
                "schema": 1,
                "purpose": "merge_tensor_arithmetic_audit",
                "status": "failed",
                "complete": False,
                "arithmetic_verified": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "numerical_forward_equivalence_established": False,
            },
        )
        raise
    finally:
        signal.alarm(0)
    result["elapsed_seconds"] = time.monotonic() - started
    save(args.output, result)
    sys.stdout.write(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "adapter_tensors_consumed",
                    "adapted_projection_count",
                    "unadapted_tensor_count",
                    "numerical_forward_equivalence_established",
                )
            }
        )
        + "\n"
    )
    if result["status"] != "tensor_arithmetic_verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
