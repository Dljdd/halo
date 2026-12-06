"""Read-only hardware and local artifact checks for the candidate Gemma training workflow."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
GIB = 1024**3
CUDA_PROBE = """
import importlib.metadata, json
try:
    import torch
    result = {"halo_version": importlib.metadata.version("halo"), "cuda": torch.cuda.is_available()}
    if result["cuda"]:
        free, total = torch.cuda.mem_get_info(0)
        result.update(name=torch.cuda.get_device_name(0), free_bytes=free, total_bytes=total)
    print(json.dumps(result))
except Exception as exc:
    print(json.dumps({"cuda": False, "error_type": type(exc).__name__}))
"""


class _SameHostRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https" or urlsplit(newurl).netloc != "huggingface.co":
            raise ValueError("Model config redirected away from huggingface.co")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def model_access() -> dict:
    """Check the pinned public config without sending a credential or downloading weights."""
    request = Request(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/config.json")
    try:
        with build_opener(_SameHostRedirects()).open(request, timeout=30) as response:
            body = response.read(1024 * 1024 + 1)
            if len(body) > 1024 * 1024:
                raise ValueError("Model config exceeds size limit")
            config = json.loads(body)
            return {
                "passed": isinstance(config, dict) and config.get("model_type") == "gemma4",
                "status": response.status,
            }
    except HTTPError as exc:
        return {"passed": False, "status": exc.code, "error": "public_config_unavailable"}
    except (OSError, ValueError, URLError, HTTPException):
        return {"passed": False, "error": "config_request_failed"}


def _messages(value: object) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(message, dict)
            and message.get("role") in ("system", "user", "assistant")
            and isinstance(message.get("content"), str)
            and bool(message["content"])
            for message in value
        )
    )


def aligned_dataset_inputs(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    """Load actual Arrow rows and reconstruct their exact ordered decisions from disjoint source cases."""
    try:
        from datasets import DatasetDict, load_from_disk  # noqa: PLC0415 — optional aligned-dataset backend.
    except ImportError:
        raise ValueError("Aligned semantic validation requires optional datasets==5.0.1") from None

    from competition.ledgerpay.training_alignment import (  # noqa: PLC0415 — aligned-only input module.
        PRISTINE_TEMPLATE_SHA256,
        case_splits,
        decision_rows,
        trajectory_case_id,
    )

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
    if (
        not isinstance(manifest, dict)
        or set(manifest) != keys
        or type(manifest["schema"]) is not int
        or manifest["schema"] != 1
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
    trajectories = [json.loads(line) for line in source.read_text().splitlines()]
    splits = case_splits(trajectories, manifest["validation_cases"], manifest["split_seed"])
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


def verify_aligned_runtime(path: Path, config: dict, cache_dir: Path) -> dict:
    """Execute the stock all-row render and label proof; never substitute a manifest receipt."""
    from competition.ledgerpay import training_alignment  # noqa: PLC0415

    manifest, expected = aligned_dataset_inputs(path)
    return training_alignment.verify_runtime_alignment(path, expected, config, cache_dir, manifest["tokenizer_files"])


def check_dataset(path: Path, method: str) -> dict:
    if method == "sft-aligned":
        manifest, splits = aligned_dataset_inputs(path)
        return {
            "passed": True,
            "row_count": sum(map(len, splits.values())),
            "split_row_counts": {name: len(rows) for name, rows in splits.items()},
            "split_case_counts": {name: info["case_count"] for name, info in manifest["splits"].items()},
            "semantic_arrow_rows_checked": True,
            "case_group_split_verified": True,
            "token_lengths_checked": False,
            "runtime_mask_proof_executed": False,
        }
    rows = 0
    informative = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict) or not _messages(row.get("prompt")):
                raise ValueError("Dataset requires nonempty prompt message lists")
            if method == "sft":
                if row["prompt"][-1]["role"] != "assistant":
                    raise ValueError("SFT rows must end with an assistant demonstration")
            else:
                completions, rewards = row.get("completions"), row.get("rewards")
                if (
                    not isinstance(completions, list)
                    or not all(
                        _messages(completion) and len(completion) == 1 and completion[0]["role"] == "assistant"
                        for completion in completions
                    )
                    or not isinstance(rewards, list)
                    or len(rewards) != len(completions)
                    or not all(type(reward) in (int, float) and math.isfinite(reward) for reward in rewards)
                ):
                    raise ValueError("Offline GRPO needs single-assistant completions with finite rewards per group")
                informative += len(completions) >= 2 and len(set(rewards)) > 1
            rows += 1
    usable = rows if method == "sft" else informative
    if usable < 10:
        raise ValueError("Candidate test_size=0.1 requires at least ten rows before token filtering")
    result = {"passed": True, "row_count": rows, "usable_row_count": usable, "token_lengths_checked": False}
    if method == "offline-grpo":
        result.update(informative_group_count=informative, degenerate_group_count=rows - informative)
    return result


def _file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _safetensors(path: Path) -> int:
    """Check BF16/FP16/FP32 tensor headers and byte coverage, without loading or trusting tensor values."""
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Adapter has no safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= 16 * 1024 * 1024:
            raise ValueError("Adapter safetensors header size is invalid")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError("Adapter safetensors header must be an object")
    offsets = []
    pairs = {}
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(tensor, dict) or tensor.get("dtype") not in ("BF16", "F16", "F32"):
            raise ValueError("Adapter tensor has unsupported dtype")
        shape, span = tensor.get("shape"), tensor.get("data_offsets")
        if (
            not isinstance(shape, list)
            or not shape
            or not all(type(size) is int and size > 0 for size in shape)
            or not isinstance(span, list)
            or len(span) != 2
            or not all(type(offset) is int and offset >= 0 for offset in span)
        ):
            raise ValueError("Adapter tensor dimensions or offsets are invalid")
        if span[1] - span[0] != math.prod(shape) * (4 if tensor["dtype"] == "F32" else 2):
            raise ValueError("Adapter tensor byte size differs from its shape")
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", name)
        if not match or len(shape) != 2 or shape[0 if match[2] == "A" else 1] != 16:
            raise ValueError("Candidate adapter needs paired rank-16 LoRA A/B matrices")
        pairs.setdefault(match[1], set()).add(match[2])
        offsets.append(span)
    end = 0
    for start, stop in sorted(offsets):
        if start != end:
            raise ValueError("Adapter tensor byte ranges overlap or have gaps")
        end = stop
    if not offsets or any(pair != {"A", "B"} for pair in pairs.values()) or end != path.stat().st_size - 8 - length:
        raise ValueError("Adapter tensor data is missing or truncated")
    return len(offsets)


def check_checkpoint(path: Path, resume: bool = False) -> dict:
    config = json.loads((path / "adapter_config.json").read_text())
    if (
        not isinstance(config, dict)
        or config.get("base_model_name_or_path") != MODEL
        or config.get("revision") != REVISION
    ):
        raise ValueError("Adapter must name the pinned Gemma base and revision")
    if config.get("peft_type") != "LORA" or config.get("r") != 16:
        raise ValueError("Adapter must use the candidate LoRA rank 16")
    count = _safetensors(path / "adapter_model.safetensors")
    state = json.loads((path / "trainer_state.json").read_text())
    if not isinstance(state, dict) or type(state.get("global_step")) is not int or state["global_step"] < 1:
        raise ValueError("Checkpoint must contain a completed positive training step")
    if resume and not all(_file(path / name) for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth")):
        raise ValueError("Single-process exact resume needs optimizer.pt, scheduler.pt and rng_state.pth")
    return {"passed": True, "global_step": state["global_step"], "tensor_count": count, "weights_loaded": False}


def _evaluation(path: Path, model: str) -> dict:
    report = json.loads(path.read_text())
    if (
        not isinstance(report, dict)
        or report.get("policy") != "model"
        or report.get("model") != model
        or report.get("split") != "eval"
        or type(report.get("seed")) is not int
        or not isinstance(report.get("request_parameters"), dict)
        or report["request_parameters"].get("seed") != report["seed"]
        or report["request_parameters"].get("model") != model
        or type(report["request_parameters"].get("max_tokens")) is not int
        or report["request_parameters"]["max_tokens"] < 1
        or type(report["request_parameters"].get("temperature")) not in (int, float)
        or not math.isfinite(report["request_parameters"]["temperature"])
    ):
        raise ValueError("Evaluation must identify the requested model, held-out split, seed and request parameters")
    contract = report.get("evaluation_contract")
    hashes = {"scenarios_sha256", "evaluation_sha256", "protocol_sha256", "domain_sha256", "investigation_sha256"}
    if (
        not isinstance(contract, dict)
        or set(contract) != hashes | {"protocol_version"}
        or type(contract.get("protocol_version")) is not int
        or contract["protocol_version"] != 2
        or not all(isinstance(contract[key], str) and re.fullmatch(r"[0-9a-f]{64}", contract[key]) for key in hashes)
    ):
        raise ValueError("Evaluation must identify protocol 2 and the complete data/scorer source hashes")
    rows, aggregate = report.get("cases"), report.get("aggregate")
    if not isinstance(rows, list) or not rows or not isinstance(aggregate, dict):
        raise ValueError("Evaluation must contain cases and aggregate metrics")
    if not all(
        isinstance(row, dict)
        and isinstance(row.get("case_id"), str)
        and bool(row["case_id"])
        and type(row.get("completed")) is bool
        and type(row.get("task_success")) is bool
        and (row["completed"] or not row["task_success"])
        for row in rows
    ):
        raise ValueError("Evaluation contains malformed case outcomes")
    ids = [row["case_id"] for row in rows]
    success = sum(row["task_success"] for row in rows) / len(rows)
    score = aggregate.get("task_success_rate")
    if (
        len(set(ids)) != len(ids)
        or any(
            type(count) is not int
            for count in (
                report.get("case_count"),
                aggregate.get("case_count"),
                aggregate.get("completed_case_count"),
                aggregate.get("failure_count"),
            )
        )
        or report.get("case_count") != len(rows)
        or aggregate.get("case_count") != len(rows)
        or aggregate.get("completed_case_count") != sum(row["completed"] for row in rows)
        or aggregate.get("failure_count") != sum(not row["completed"] for row in rows)
        or type(score) not in (int, float)
        or not math.isfinite(score)
        or not math.isclose(score, success, abs_tol=1e-12)
    ):
        raise ValueError("Evaluation denominator or headline score differs from its case outcomes")
    return report


def check_comparison(base_paths: list[Path], trained_paths: list[Path], base_model: str, trained_model: str) -> dict:
    if (
        not trained_model
        or trained_model == base_model
        or len(base_paths) != len(trained_paths)
        or len(base_paths) < 3
    ):
        raise ValueError("Provide matched base and distinct trained model reports for at least three seeds")
    seeds = set()
    for base_path, trained_path in zip(base_paths, trained_paths, strict=True):
        base, trained = _evaluation(base_path, base_model), _evaluation(trained_path, trained_model)
        if base["seed"] != trained["seed"] or base["seed"] in seeds:
            raise ValueError("Each base/trained pair must use one different matching seed")
        if [row["case_id"] for row in base["cases"]] != [row["case_id"] for row in trained["cases"]]:
            raise ValueError("Base/trained reports must score identical ordered case IDs")
        if base["evaluation_contract"] != trained["evaluation_contract"]:
            raise ValueError("Base/trained evaluation data or scorer contracts differ")
        if {key: value for key, value in base["request_parameters"].items() if key != "model"} != {
            key: value for key, value in trained["request_parameters"].items() if key != "model"
        }:
            raise ValueError("Base/trained generation parameters differ")
        seeds.add(base["seed"])
    return {"passed": True, "seeds": sorted(seeds), "provenance_verified": False}


def _check(operation, *args) -> dict:
    try:
        return operation(*args)
    except (OSError, ValueError, TypeError, OverflowError):
        return {"passed": False, "error": "missing_or_invalid_artifact"}


def _available_ram(meminfo: Path, cgroup: Path) -> int:
    memory = next(line for line in meminfo.read_text().splitlines() if line.startswith("MemAvailable:"))
    available = int(memory.split()[1]) * 1024
    for limit_name, usage_name in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        limit = cgroup / limit_name
        if limit.is_file() and limit.read_text().strip() != "max":
            available = min(available, max(0, int(limit.read_text()) - int((cgroup / usage_name).read_text())))
    return available


def machine_report(data: Path, scratch: Path, method: str, online: bool) -> dict:
    checks = {"dataset": _check(check_dataset, data, method)}
    try:
        process = subprocess.run(
            [sys.executable, "-c", CUDA_PROBE], capture_output=True, text=True, timeout=60, check=True
        )
        gpu = json.loads(process.stdout)
        checks["cuda"] = {
            "passed": gpu.get("cuda") is True
            and gpu.get("halo_version") == "1.3.0"
            and gpu.get("free_bytes", 0) >= 72 * GIB,
            "observed": gpu,
            "planning_minimum_free_gib": 72,
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        checks["cuda"] = {"passed": False, "error": "cuda_probe_failed"}
    try:
        free_ram = _available_ram(Path("/proc/meminfo"), Path("/sys/fs/cgroup"))
        if not scratch.is_dir():
            raise ValueError("Scratch must be an existing directory")
        free_disk = shutil.disk_usage(scratch.resolve(strict=True)).free
        checks["capacity"] = {
            "passed": free_ram >= 96 * GIB and free_disk >= 180 * GIB,
            "available_ram_gib": round(free_ram / GIB, 2),
            "free_scratch_gib": round(free_disk / GIB, 2),
            "planning_minimum_ram_gib": 96,
            "planning_minimum_disk_gib": 180,
        }
    except (OSError, ValueError, StopIteration):
        checks["capacity"] = {"passed": False, "error": "capacity_probe_failed"}
    checks["model_access"] = model_access() if online else {"passed": False, "error": "not_checked"}
    return checks


def check_publication_references(writeup_url: str, model_repo: str, dataset_repo: str) -> dict:
    writeup = urlsplit(writeup_url)
    host = writeup.netloc
    valid_writeup = (
        writeup.scheme == "https"
        and not writeup.query
        and not writeup.fragment
        and (
            (host == "huggingface.co" and re.fullmatch(r"/spaces/[\w.-]+/[\w.-]+/?", writeup.path, flags=re.ASCII))
            or (host.endswith(".hf.space") and host != ".hf.space")
            or (host == "lovable.dev" and bool(writeup.path.strip("/")))
            or (host.endswith(".lovable.app") and host != ".lovable.app")
        )
    )
    return {
        "passed": bool(valid_writeup)
        and all(re.fullmatch(r"[\w.-]+/[\w.-]+", repo, flags=re.ASCII) for repo in (model_repo, dataset_repo)),
        "public_access_checked": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    machine = commands.add_parser(
        "machine", help="Inspect the single-GPU candidate environment without loading weights"
    )
    machine.add_argument("--data", type=Path, required=True)
    machine.add_argument("--scratch", type=Path, required=True)
    machine.add_argument("--method", choices=("sft", "offline-grpo", "sft-aligned"), default="sft")
    machine.add_argument(
        "--check-model-access", action="store_true", help="GET the pinned public HF config without a token"
    )
    resume = commands.add_parser(
        "resume", help="Inspect single-process exact-resume artifacts without deserializing pickle"
    )
    resume.add_argument("--checkpoint", type=Path, required=True)
    release = commands.add_parser(
        "release", help="Check local artifacts and references; does not certify a submission"
    )
    release.add_argument("--checkpoint", type=Path, required=True)
    release.add_argument("--baseline", type=Path, nargs="+", default=[])
    release.add_argument("--trained", type=Path, nargs="+", default=[])
    release.add_argument("--base-model", default=MODEL)
    release.add_argument("--trained-model", default="")
    release.add_argument("--writeup-url", default="")
    release.add_argument("--model-repo", default="")
    release.add_argument("--dataset-repo", default="")
    args = parser.parse_args(argv)
    if args.command == "machine":
        checks = machine_report(args.data, args.scratch, args.method, args.check_model_access)
    else:
        checks = {"checkpoint": _check(check_checkpoint, args.checkpoint, args.command == "resume")}
        if args.command == "release":
            checks["comparison"] = _check(
                check_comparison, args.baseline, args.trained, args.base_model, args.trained_model
            )
            checks["publication_references"] = _check(
                check_publication_references, args.writeup_url, args.model_repo, args.dataset_repo
            )
    result = {
        "scope": args.command,
        "checks_passed": all(check["passed"] for check in checks.values()),
        "checks": checks,
        "model": MODEL,
        "revision": REVISION,
        "training_or_serving_verified": False,
        "submission_ready": False,
    }
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0 if result["checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
