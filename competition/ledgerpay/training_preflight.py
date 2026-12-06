"""Read-only hardware and local artifact checks for the candidate Gemma training workflow."""

import argparse
import hashlib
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

from competition.ledgerpay.model_reference import MODEL as MODEL
from competition.ledgerpay.model_reference import REVISION as REVISION

TRAINING_STEPS = (2, 20)
ALIGNED_TRAINING_STEPS = (2, 20, 100, 500)
ALIGNED_EXPORT_STEPS = (100, 500)


def training_timeouts(steps: int, *, method: str = "sft") -> dict[str, int]:
    """Validate the bounded training choice and return its nested execution deadlines."""
    if method not in ("sft", "offline-grpo", "sft-aligned"):
        raise ValueError("Training method must be sft or offline-grpo; aligned training uses sft-aligned")
    allowed = ALIGNED_TRAINING_STEPS if method == "sft-aligned" else TRAINING_STEPS
    if type(steps) is not int or steps not in allowed:
        raise ValueError("Training steps must be 2 or 20; only sft-aligned also permits 100 or 500")
    return {
        "training_timeout_seconds": 4800 if steps == 500 else 1200,
        "subprocess_timeout_seconds": 5100 if steps == 500 else 1500,
        "worker_timeout_seconds": 5400 if steps == 500 else 1800,
        "startup_timeout_seconds": 600,
    }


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


def verify_aligned_runtime(path: Path, config: dict, cache_dir: Path) -> dict:
    """Execute the stock all-row render and label proof; never substitute a manifest receipt."""
    from competition.ledgerpay import training_alignment  # noqa: PLC0415 -- legacy stdlib bundles exclude alignment.

    manifest, expected = training_alignment.aligned_dataset_inputs(path)
    return training_alignment.verify_runtime_alignment(path, expected, config, cache_dir, manifest["tokenizer_files"])


def check_dataset(path: Path, method: str) -> dict:
    if method == "sft-aligned":
        from competition.ledgerpay import training_alignment  # noqa: PLC0415 -- legacy bundles exclude alignment.

        manifest, splits = training_alignment.aligned_dataset_inputs(path)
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


def build_checkpoint_inventory_reader():
    """Return a serializable reader for regular, bounded stock PEFT checkpoint files."""

    def inspect(path: Path) -> dict:
        allowed = {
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
        if path.is_symlink() or path.resolve() != path or not path.is_dir():
            raise ValueError("Recovery checkpoint must be a regular canonical directory")
        files = {}
        for item in sorted(path.iterdir()):
            if (
                item.is_symlink()
                or not item.is_file()
                or item.name not in allowed
                or item.stat().st_size > 2 * 1024**3
            ):
                raise ValueError("Recovery checkpoint contains an unsupported file")
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    digest.update(chunk)
            files[item.name] = {"bytes": item.stat().st_size, "sha256": digest.hexdigest()}
        if (
            not {
                "adapter_config.json",
                "adapter_model.safetensors",
                "trainer_state.json",
                "optimizer.pt",
                "scheduler.pt",
                "rng_state.pth",
            }
            <= files.keys()
        ):
            raise ValueError("Recovery checkpoint lacks exact-resume state")
        if sum(value["bytes"] for value in files.values()) > 2 * 1024**3:
            raise ValueError("Recovery checkpoint exceeds the durable allowance")
        return files

    return inspect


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
