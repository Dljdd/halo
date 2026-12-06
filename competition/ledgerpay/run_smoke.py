"""Plan bounded stock Halo training and replay its final step from the preceding save."""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

try:
    from huggingface_hub import HfApi
except ImportError:
    HfApi = None

from competition.ledgerpay.training_preflight import (
    MODEL,
    REVISION,
    build_checkpoint_inventory_reader,
    check_checkpoint,
    check_dataset,
    machine_report,
    verify_aligned_runtime,
)

CONFIG_KEYS = frozenset(
    {
        "model_name_or_path",
        "model_revision",
        "moe_balancing",
        "dataset",
        "conversation_field",
        "train_on_completions_only",
        "test_size",
        "expert_parallel_size",
        "attn_implementation",
        "packing",
        "max_length",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "max_steps",
        "learning_rate",
        "seed",
        "data_seed",
        "bf16",
        "gradient_checkpointing",
        "lr_scheduler_type",
        "warmup_steps",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "save_strategy",
        "save_steps",
        "save_total_limit",
        "save_only_model",
        "eval_strategy",
        "eval_steps",
        "output_dir",
        "logging_steps",
        "report_to",
        "remove_unused_columns",
        "dataloader_num_workers",
        "assistant_message_template",
        "pad_token",
    }
)
OFFLINE_CONFIG_KEYS = (
    CONFIG_KEYS
    - {
        "conversation_field",
        "train_on_completions_only",
        "packing",
        "max_length",
        "assistant_message_template",
        "pad_token",
    }
) | {
    "loss_type",
    "advantage_method",
    "drop_degenerate_groups",
    "initial_min_log_prob",
    "max_prompt_length",
    "max_completion_length",
    "use_chunked_grpo_logprobs",
    "kl_beta",
}
ROOT_FILES = frozenset(
    {
        "train.jsonl",
        "offline-grpo.jsonl",
        "gemma-smoke.yaml",
        "dataset_manifest.json",
        "bundle_manifest.json",
        ".gitattributes",
        "README.md",
    }
)
PACKAGE_FILES = frozenset({"__init__.py", "run_smoke.py", "training_preflight.py", "model_reference.py"})
TRAINING_STEPS = (2, 20)
ALIGNED_TRAINING_STEPS = (2, 20, 100)
TRAINING_METHODS = ("sft", "offline-grpo", "sft-aligned")
ALIGNED_CONFIG_KEYS = CONFIG_KEYS | {"chat_template", "force_chat_template", "train_on_last_assistant_only"}
ALIGNED_ROOT_FILES = frozenset(
    {"gemma-smoke.yaml", "gemma-aligned.jinja", "alignment-manifest.json", "source-trajectories.jsonl"}
)
ALIGNED_PACKAGE_FILES = PACKAGE_FILES | {"training_alignment.py", "domain.py", "protocol.py"}


def bundle_inventory(bundle: Path, method: str = "sft") -> dict:
    """Hash an allowlisted, regular-file-only input bundle; refuse core overrides and secret-file paths."""
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError("Input bundle must be an existing regular directory")
    files = {}
    for path in sorted(bundle.rglob("*")):
        relative = path.relative_to(bundle)
        if path.is_symlink() or (
            str(relative) != ".gitattributes"
            and any(part.startswith(".") or part in ("halo", "__pycache__") for part in relative.parts)
        ):
            raise ValueError("Bundle contains a symlink, hidden path, cache or Halo override")
        if (
            method == "sft-aligned"
            and path.is_dir()
            and str(relative)
            not in (
                "aligned-dataset",
                "aligned-dataset/train",
                "aligned-dataset/test",
                "competition",
                "competition/ledgerpay",
            )
        ):
            raise ValueError("Aligned bundle contains an unsupported directory")
        if path.is_dir():
            continue
        roots = ALIGNED_ROOT_FILES if method == "sft-aligned" else ROOT_FILES
        packages = ALIGNED_PACKAGE_FILES if method == "sft-aligned" else PACKAGE_FILES
        allowed = str(relative) in roots or (
            relative.parts[:2] == ("competition", "ledgerpay") and len(relative.parts) == 3 and path.name in packages
        )
        if method == "sft-aligned":
            allowed |= str(relative) == "aligned-dataset/dataset_dict.json" or bool(
                re.fullmatch(
                    r"aligned-dataset/(train|test)/(state\.json|dataset_info\.json|data-\d{5}-of-\d{5}\.arrow)",
                    str(relative),
                )
            )
        if not path.is_file() or not allowed or path.stat().st_size > 10_000_000:
            raise ValueError("Bundle contains an unsupported path or a file over 10 MB")
        files[str(relative)] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if not files or sum(value["bytes"] for value in files.values()) > 100_000_000:
        raise ValueError("Bundle must contain files totaling at most 100 MB")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"files": files, "sha256": digest}


def build_plan(
    bundle: Path,
    scratch: Path,
    run_name: str,
    halo_root: Path,
    expected_hash: str | None = None,
    *,
    steps: int = 2,
    method: str = "sft",
) -> dict:
    if method not in TRAINING_METHODS:
        raise ValueError("Training method must be sft or offline-grpo; aligned training uses sft-aligned")
    if type(steps) is not int or steps not in (ALIGNED_TRAINING_STEPS if method == "sft-aligned" else TRAINING_STEPS):
        raise ValueError("Training steps must be 2 or 20; only sft-aligned also permits 100")
    inventory = bundle_inventory(bundle, method)
    data_name = {"sft": "train.jsonl", "offline-grpo": "offline-grpo.jsonl", "sft-aligned": "aligned-dataset"}[method]
    required_files = {
        data_name,
        "gemma-smoke.yaml",
        "competition/ledgerpay/run_smoke.py",
        "competition/ledgerpay/training_preflight.py",
        "competition/ledgerpay/model_reference.py",
    }
    if method == "sft-aligned":
        required_files.remove(data_name)
        required_files |= ALIGNED_ROOT_FILES | {f"competition/ledgerpay/{name}" for name in ALIGNED_PACKAGE_FILES}
    if not required_files <= set(inventory["files"]):
        raise ValueError("Input bundle is missing the runner, preflight, data or config")
    if method != "sft-aligned" and set(inventory["files"]) & {"train.jsonl", "offline-grpo.jsonl"} != {data_name}:
        raise ValueError("Input bundle must contain only the selected method's dataset")
    if expected_hash is not None and expected_hash != inventory["sha256"]:
        raise ValueError("Input bundle SHA256 differs from the reviewed plan")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", run_name):
        raise ValueError("Run name must be lowercase letters, digits and hyphens, at most 48 characters")
    bundle, scratch, halo_root = bundle.resolve(strict=True), scratch.resolve(strict=True), halo_root.resolve()
    if not scratch.is_dir() or scratch.is_relative_to(bundle):
        raise ValueError("Scratch must be an existing directory outside the input bundle")
    data, config_path = bundle / data_name, bundle / "gemma-smoke.yaml"
    check_dataset(data, method)
    config = json.loads(config_path.read_text())
    keys = {"sft": CONFIG_KEYS, "offline-grpo": OFFLINE_CONFIG_KEYS, "sft-aligned": ALIGNED_CONFIG_KEYS}[method]
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError("Smoke config must be the complete candidate recipe serialized as JSON in a .yaml file")
    required = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "expert_parallel_size": 1,
        "use_peft": True,
        "bf16": True,
        "lora_r": 16,
        "attn_implementation": "sdpa",
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }
    required.update(
        {
            "packing": False,
            "max_length": 4096,
            "assistant_message_template": "<|turn>model\n",
            "train_on_completions_only": True,
        }
        if method in ("sft", "sft-aligned")
        else {
            "loss_type": "dapo",
            "advantage_method": "quantile_norm",
            "drop_degenerate_groups": True,
            "initial_min_log_prob": -0.5,
            "max_prompt_length": 4096,
            "max_completion_length": 4096,
            "use_chunked_grpo_logprobs": True,
            "kl_beta": 0.0,
        }
    )
    if method == "sft-aligned":
        required.update(
            test_size=None,
            dataset=["/inputs/aligned-dataset"],
            conversation_field="prompt",
            chat_template="/inputs/gemma-aligned.jinja",
            force_chat_template=True,
            train_on_last_assistant_only=True,
            assistant_message_template="<|turn>model\n<|channel>thought\n<channel|>",
        )
    if any(config.get(key) != value or type(config.get(key)) is not type(value) for key, value in required.items()):
        raise ValueError("Smoke config differs from the pinned single-GPU Gemma attention-LoRA candidate")
    output = scratch / run_name
    if output.exists():
        raise ValueError("Run directory already exists; select a fresh run name")
    generated = output / "smoke.yaml"
    config.update(
        dataset=[str(data)],
        output_dir=str(output / "checkpoints"),
        max_steps=steps,
        save_strategy="steps",
        save_steps=1,
        save_total_limit=2,
        save_only_model=False,
        eval_strategy="steps",
        eval_steps=1 if steps == 2 else 10,
        report_to="none",
        push_to_hub=False,
        trust_remote_code=False,
    )
    if method == "sft-aligned":
        config["chat_template"] = str(bundle / "gemma-aligned.jinja")
    if method == "offline-grpo":
        config["generate_eval_examples"] = False
    launch = (
        ["halo", "launch", "sft", str(generated), "-n", "1"]
        if method in ("sft", "sft-aligned")
        else [sys.executable, "scripts/training/grpo/offline.py", str(generated)]
    )
    return {
        "bundle": str(bundle),
        "inventory": inventory,
        "scratch": str(scratch),
        "output": str(output),
        "halo_root": str(halo_root),
        "config": config,
        "method": method,
        "commands": [launch, [*launch, f"--resume_from_checkpoint={output / f'checkpoints/checkpoint-{steps - 1}'}"]],
        "environment": {
            "HF_HOME": str(output / "cache/hf"),
            "HF_DATASETS_CACHE": str(output / "cache/datasets"),
            "TMPDIR": str(output / "tmp"),
            "HALO_DATA_ROOT": str(output),
            "PYTHONPATH": os.pathsep.join((str(bundle), str(halo_root))),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        "runtime_preflight_performed": False,
        "training_verified": False,
    }


def verify_local_scratch(scratch: Path, mountinfo: Path = Path("/proc/self/mountinfo")) -> str:
    mounts = []
    for line in mountinfo.read_text().splitlines():
        fields, details = line.split(" - ", 1)
        mount = Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields.split()[4]))
        if scratch.resolve().is_relative_to(mount):
            mounts.append((len(mount.parts), details.split()[0]))
    if not mounts:
        raise ValueError("Cannot identify scratch filesystem")
    filesystem = max(mounts)[1]
    if filesystem.startswith(("fuse", "nfs")) or filesystem in ("tmpfs", "cifs", "9p", "ceph", "squashfs", "autofs"):
        raise ValueError("Training scratch must be a local disk filesystem")
    return filesystem


def _save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _private_bucket_api(bucket: str):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", bucket, flags=re.ASCII) or HfApi is None:
        raise ValueError("Bucket sync requires an existing owner/bucket name and the image's Hugging Face SDK")
    api = HfApi()
    if not hasattr(api, "sync_bucket") or api.bucket_info(bucket_id=bucket).private is not True:
        raise ValueError("Destination bucket must be private and SDK bucket sync must be available")
    return api


def sync_completed(release: Path, bucket: str, run_name: str) -> None:
    """Upload a completed artifact directory only to an existing private bucket; create no account resources."""
    api = _private_bucket_api(bucket)
    api.sync_bucket(source=str(release), dest=f"hf://buckets/{bucket}/{run_name}", delete=False)


def _run_phase(command: list[str], root: Path, environment: dict, log: Path, remaining: float) -> None:
    with log.open("w") as stream:
        process = subprocess.Popen(
            command, cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5)
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)


def _alignment_failure(exception: ValueError) -> dict | None:
    diagnostics = getattr(exception, "diagnostics", None)
    if not isinstance(diagnostics, dict) or set(diagnostics) not in (
        {"schema", "passed", "error_type", "failure_frames"},
        {"schema", "passed", "error_type", "failure_frames", "reason"},
    ):
        return None
    if (
        type(diagnostics["schema"]) is not int
        or diagnostics["schema"] != 1
        or diagnostics["passed"] is not False
        or not isinstance(diagnostics["error_type"], str)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", diagnostics["error_type"])
        or (
            "reason" in diagnostics
            and (
                not isinstance(diagnostics["reason"], str) or not re.fullmatch(r"[a-z_]{1,80}", diagnostics["reason"])
            )
        )
        or not isinstance(diagnostics["failure_frames"], list)
        or len(diagnostics["failure_frames"]) > 8
    ):
        return None
    for frame in diagnostics["failure_frames"]:
        if (
            not isinstance(frame, dict)
            or set(frame) != {"filename", "function", "line"}
            or type(frame["line"]) is not int
            or not 1 <= frame["line"] <= 99_999_999
            or any(
                not isinstance(frame[key], str)
                or not 1 <= len(frame[key]) <= limit
                or any(ord(character) < 32 or ord(character) == 127 for character in frame[key])
                for key, limit in (("filename", 256), ("function", 80))
            )
        ):
            return None
    return diagnostics if len(json.dumps(diagnostics).encode()) <= 8192 else None


def _prepare_resume_recovery(plan: dict, metadata: dict, verified: dict[int, dict]) -> None:
    """Keep an unchanged initial save after failed replay, separately from completed artifacts."""
    output, steps = Path(plan["output"]), plan["config"]["max_steps"]
    initial = output / f"initial-checkpoint-{steps}"
    if not initial.exists():
        initial = output / f"checkpoints/checkpoint-{steps}"
    reader = build_checkpoint_inventory_reader()
    if reader(initial) != verified[steps] or check_checkpoint(initial, resume=True)["global_step"] != steps:
        raise ValueError("Initial checkpoint changed before recovery")
    checkpoints = {f"checkpoint-{steps}": initial}
    preceding = output / f"checkpoints/checkpoint-{steps - 1}"
    try:
        if (
            steps - 1 in verified
            and reader(preceding) == verified[steps - 1]
            and check_checkpoint(preceding, resume=True)["global_step"] == steps - 1
        ):
            checkpoints[f"checkpoint-{steps - 1}"] = preceding
    except (OSError, ValueError):
        pass
    allowance = 2 * 1024**3 - 32 * 1024**2
    if sum(details["bytes"] for details in verified[steps].values()) > allowance:
        raise ValueError("Initial recovery checkpoint exceeds the reviewed storage allowance")
    if (
        sum(details["bytes"] for name in checkpoints for details in verified[int(name.split("-")[-1])].values())
        > allowance
    ):
        checkpoints.pop(f"checkpoint-{steps - 1}", None)
    release = output / "recovery-artifacts"
    release.mkdir()
    try:
        inventory = {}
        for name, source in checkpoints.items():
            shutil.copytree(source, release / name)
            copied = reader(release / name)
            if copied != verified[int(name.split("-")[-1])]:
                raise ValueError("Recovery checkpoint copy differs from its verified initial save")
            for filename, details in copied.items():
                inventory[f"{name}/{filename}"] = details
        for name, source in {
            "smoke.yaml": output / "smoke.yaml",
            "alignment-proof.json": output / "alignment-proof.json",
            "alignment-manifest.json": Path(plan["bundle"]) / "alignment-manifest.json",
        }.items():
            if source.is_symlink() or not source.is_file() or source.stat().st_size > 4 * 1024**2:
                raise ValueError("Recovery evidence must be a bounded regular file")
            shutil.copy2(source, release / name)
        recovery = {
            **metadata,
            "status": "resume_failed",
            "training_verified": False,
            "initial_training_verified": True,
            "resume_verified": False,
            "recovery_checkpoint_steps": sorted(int(name.split("-")[-1]) for name in checkpoints),
        }
        _save_json(release / "metadata.json", recovery)
        for name in ("metadata.json", "smoke.yaml", "alignment-proof.json", "alignment-manifest.json"):
            path = release / name
            inventory[name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        _save_json(release / "recovery-inventory.json", {"schema": 1, "files": inventory})
        if sum(path.stat().st_size for path in release.rglob("*") if path.is_file()) > 2 * 1024**3 - 1024**2:
            raise ValueError("Recovery artifacts exceed the reviewed storage allowance")
        metadata["recovery_prepared"] = True
    except Exception:
        shutil.rmtree(release)
        raise


def run_smoke(plan: dict, *, bucket: str | None = None, timeout_seconds: int = 1200) -> dict:
    if timeout_seconds < 1 or timeout_seconds > 1200:
        raise ValueError("Smoke subprocess budget must be 1 to 1200 seconds total")
    steps = plan["config"]["max_steps"]
    method = plan["method"]
    if method not in TRAINING_METHODS:
        raise ValueError("Training method must be sft or offline-grpo; aligned training uses sft-aligned")
    if type(steps) is not int or steps not in (ALIGNED_TRAINING_STEPS if method == "sft-aligned" else TRAINING_STEPS):
        raise ValueError("Training steps must be 2 or 20; only sft-aligned also permits 100")
    token = os.environ.get("HF_TOKEN", "")
    if token and (
        not token.isascii()
        or any(character.isspace() or ord(character) < 33 or ord(character) == 127 for character in token)
    ):
        raise ValueError("HF_TOKEN contains invalid header characters")
    root, output = Path(plan["halo_root"]), Path(plan["output"])
    script = "scripts/training/sft.py" if method in ("sft", "sft-aligned") else "scripts/training/grpo/offline.py"
    if not (root / script).is_file() or root.is_relative_to(Path(plan["bundle"])):
        raise ValueError("Halo root must be the image's stock checkout outside the input bundle")
    filesystem = verify_local_scratch(Path(plan["scratch"]))
    output.mkdir()
    environment = {**os.environ, **plan["environment"]}
    for name in ("HF_HOME", "HF_DATASETS_CACHE", "TMPDIR"):
        Path(plan["environment"][name]).mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "preflight",
        "started_at": datetime.now(UTC).isoformat(),
        "source": plan["inventory"],
        "commands": plan["commands"],
        "steps": steps,
        "method": method,
        "filesystem": filesystem,
        "training_verified": False,
        "served_or_merged_verified": False,
        "publication_performed": False,
    }
    _save_json(output / "metadata.json", metadata)
    _save_json(output / "smoke.yaml", plan["config"])
    began = time.monotonic()
    verified = {}
    try:
        metadata["preflight"] = machine_report(Path(plan["config"]["dataset"][0]), Path(plan["scratch"]), method, True)
        if not all(check["passed"] for check in metadata["preflight"].values()):
            raise ValueError("Runtime preflight failed")
        if method == "sft-aligned":
            try:
                proof = verify_aligned_runtime(Path(plan["config"]["dataset"][0]), plan["config"], output / "cache/hf")
            except ValueError as exc:
                if (diagnostics := _alignment_failure(exc)) is not None:
                    _save_json(output / "alignment-proof.json", diagnostics)
                    metadata["alignment_runtime_proof"] = diagnostics
                raise
            if (
                proof.get("passed") is not True
                or proof.get("supervision_contract") != "native_final_assistant_marker_json_terminator"
                or proof.get("decision_rows") != metadata["preflight"]["dataset"]["row_count"]
                or proof.get("split_row_counts") != metadata["preflight"]["dataset"]["split_row_counts"]
            ):
                raise ValueError("Actual aligned runtime mask and prefix proof failed")
            _save_json(output / "alignment-proof.json", proof)
            metadata["alignment_runtime_proof"] = proof
        if bucket is not None:
            _private_bucket_api(bucket)
        for command, name in zip(plan["commands"], ("train", "resume"), strict=True):
            metadata["status"] = name
            _save_json(output / "metadata.json", metadata)
            remaining = timeout_seconds - (time.monotonic() - began)
            if remaining <= 0:
                raise TimeoutError("Smoke subprocess budget exhausted")
            if name == "resume":
                (output / f"checkpoints/checkpoint-{steps}").rename(output / f"initial-checkpoint-{steps}")
            _run_phase(command, root, environment, output / f"{name}.log", remaining)
            recovery_phase = name == "train" and method == "sft-aligned" and steps == 100
            for step in (steps, steps - 1) if recovery_phase else (steps - 1, steps):
                if check_checkpoint(output / f"checkpoints/checkpoint-{step}", resume=True)["global_step"] != step:
                    raise ValueError("Completed checkpoint step differs from the requested smoke step")
                if recovery_phase:
                    verified[step] = build_checkpoint_inventory_reader()(output / f"checkpoints/checkpoint-{step}")
        metadata.update(status="complete", training_verified=True, finished_at=datetime.now(UTC).isoformat())
        release = output / "complete-artifacts"
        release.mkdir()
        checkpoint = output / f"checkpoints/checkpoint-{steps}"
        shutil.copytree(checkpoint, release / checkpoint.name)
        for name in ("smoke.yaml", "train.log", "resume.log"):
            shutil.copy2(output / name, release / name)
        if method == "sft-aligned":
            shutil.copy2(output / "alignment-proof.json", release / "alignment-proof.json")
            shutil.copy2(Path(plan["bundle"]) / "alignment-manifest.json", release / "alignment-manifest.json")
        _save_json(output / "metadata.json", metadata)
        _save_json(release / "metadata.json", metadata)
        if bucket is not None:
            sync_completed(release, bucket, output.name)
            metadata["private_bucket_sync_completed"] = True
    except Exception as exc:
        failed_phase = metadata["status"]
        metadata.update(status="failed", error_type=type(exc).__name__)
        if verified and metadata.get("training_verified") is False:
            metadata.update(
                status="resume_failed",
                initial_training_verified=True,
                resume_verified=False,
                failed_phase=failed_phase,
            )
            try:
                _prepare_resume_recovery(plan, metadata, verified)
            except Exception as recovery_error:
                metadata["recovery_error_type"] = type(recovery_error).__name__
        _save_json(output / "metadata.json", metadata)
        raise
    _save_json(output / "metadata.json", metadata)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/"))
    parser.add_argument("--halo-root", type=Path, default=Path("/workspace"))
    parser.add_argument("--run-name", default="ledgerpay-gemma-smoke")
    parser.add_argument("--steps", type=int, choices=ALIGNED_TRAINING_STEPS, default=2)
    parser.add_argument("--method", choices=TRAINING_METHODS, default="sft")
    parser.add_argument("--expected-bundle-sha256")
    parser.add_argument("--private-output-bucket")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.dry_run and not args.expected_bundle_sha256:
            raise ValueError("A real run requires the reviewed bundle SHA256")
        plan = build_plan(
            args.bundle,
            args.scratch,
            args.run_name,
            args.halo_root,
            args.expected_bundle_sha256,
            steps=args.steps,
            method=args.method,
        )
        if args.dry_run:
            result = {"dry_run": True, "plan": plan, "private_output_bucket": args.private_output_bucket}
        else:
            result = run_smoke(plan, bucket=args.private_output_bucket)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Smoke run failed: {type(exc).__name__}; inspect local metadata and logs\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
