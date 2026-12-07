"""Plan or submit a private CPU-only stock Halo streaming checkpoint merge."""

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path

from competition.ledgerpay.merge_report import validate_arithmetic_report
from competition.ledgerpay.modal_billing import SCOPE as MIXED_BILLING_SCOPE
from competition.ledgerpay.modal_smoke import IMAGE, billing_evidence, build_failure_writer
from competition.ledgerpay.run_smoke import bundle_inventory
from competition.ledgerpay.serve_evaluate import build_aligned_training_validator
from competition.ledgerpay.training_preflight import ALIGNED_EXPORT_STEPS, MODEL, REVISION
from competition.ledgerpay.training_review_v2 import CONTRACT as V2_TRAINING_CONTRACT
from competition.ledgerpay.training_review_v2 import build_training_validator

RESOURCE_PARAMETERS = (
    ("cpu", (8.0, 8.0)),
    ("memory", (131072, 131072)),
    ("ephemeral_disk", 524288),
    ("timeout", 1800),
    ("startup_timeout", 600),
    ("retries", 0),
    ("max_containers", 1),
    ("min_containers", 0),
    ("buffer_containers", 0),
    ("scaledown_window", 2),
    ("single_use_containers", True),
    ("include_source", False),
    ("serialized", True),
)
HELPERS = frozenset(
    f"competition/ledgerpay/{name}"
    for name in ("__init__.py", "run_smoke.py", "training_preflight.py", "model_reference.py")
)
SOURCE_CHECKPOINT = "/ledgerpay-gemma-sft-20/checkpoint-20"
ARITHMETIC_FILES = (
    ("checker", "arithmetic-audit.py"),
    ("base_integrity_review", "base-integrity-review.json"),
    ("validator", "competition/ledgerpay/merge_report.py"),
)


def arithmetic_inputs(checker: Path, base_integrity_review: Path) -> dict:
    """Hash the explicitly reviewed small checker and prior public-base integrity receipt."""
    records = {}
    for name, path in (("checker", checker), ("base_integrity_review", base_integrity_review)):
        if path.is_symlink() or path.resolve() != path or not path.is_file() or not 0 < path.stat().st_size <= 131072:
            raise ValueError("Arithmetic inputs must be small, regular files without symlink parents")
        raw = path.read_bytes()
        records[name] = {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    validator = Path(__file__).with_name("merge_report.py").resolve(strict=True)
    raw = validator.read_bytes()
    records["validator"] = {"path": str(validator), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    ast.parse(checker.read_bytes())
    if (
        records["checker"]["sha256"]
        != hashlib.sha256(Path(__file__).with_name("merge_arithmetic.py").read_bytes()).hexdigest()
    ):
        raise ValueError("Arithmetic checker differs from the reviewed arithmetic checker module")
    receipt = json.loads(base_integrity_review.read_text())
    if not isinstance(receipt, dict):
        raise ValueError("Public-base integrity receipt must contain a JSON object")
    checks = receipt.get("checks", {})
    required = {
        "config.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    allowed = required | {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
    if (
        receipt.get("model") != MODEL
        or receipt.get("revision") != REVISION
        or receipt.get("all_served_inventory_files_independently_matched") is not True
        or not isinstance(checks, dict)
        or not required <= checks.keys() <= allowed
    ):
        raise ValueError("Arithmetic audit requires the reviewed pinned public-base integrity receipt")
    for record in checks.values():
        if (
            not isinstance(record, dict)
            or type(record.get("recorded_bytes")) is not int
            or not 0 < record["recorded_bytes"] <= 64 * 1024**3
            or not isinstance(record.get("recorded_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["recorded_sha256"])
            or record.get("sha256_matches") is not True
            or record.get("size_matches") is not True
        ):
            raise ValueError("Public-base receipt has an incomplete file verification")
    return {
        "required": True,
        "inputs": records,
        "base_integrity_receipt": receipt,
        "shared_merge_audit_seconds": 1500,
        "maximum_audit_seconds": 900,
        "source_preflight_maximum_seconds": 120,
        "cpu_threads": 2,
        "chunk_mib": 16,
        "numerical_forward_equivalence_established": False,
    }


def build_bounded_command_runner():
    """Run an owned CPU subprocess and always terminate its complete process group."""

    def run(command: list[str], *, environment: dict, log, timeout: float) -> None:
        if not 0 < timeout <= 1500:
            raise ValueError("Merge and audit subprocesses require the bounded shared time budget")
        process = subprocess.Popen(
            command,
            cwd="/workspace",
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
        if code:
            raise subprocess.CalledProcessError(code, command)

    return run


def build_arithmetic_failure_writer():
    """Preserve bounded complete arithmetic JSON evidence after ordinary diagnostics exist."""
    names = ("arithmetic-source-preflight.json", "pre-arithmetic-provenance.json", "arithmetic-audit.json")

    def persist(run: Path, destination: Path, volume) -> None:
        failure = destination.with_name(destination.name + "-failure-artifacts")
        if failure.is_symlink() or not failure.is_dir():
            raise ValueError("Arithmetic failure evidence requires an owned regular diagnostics directory")
        inventory = {"status": "failed", "arithmetic_verified": False, "files": {}, "unavailable": {}}
        for name in names:
            source, target = run / name, failure / name
            if not source.exists() and not source.is_symlink():
                inventory["unavailable"][name] = "not_written"
                continue
            if source.is_symlink() or not source.is_file() or target.exists() or target.is_symlink():
                raise ValueError("Arithmetic failure reports must be new regular files")
            if source.stat().st_size > 8 * 1024**2:
                inventory["unavailable"][name] = "exceeds_8MiB_cap_not_truncated"
                continue
            raw = source.read_bytes()
            target.write_bytes(raw)
            if target.read_bytes() != raw:
                raise ValueError("Arithmetic failure report copy differs from its source")
            inventory["files"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        (failure / "arithmetic-failure-inventory.json").write_text(
            json.dumps(inventory, indent=2, sort_keys=True) + "\n"
        )
        volume.commit()

    return persist


def build_checkpoint_reader():
    """Return a by-value reader for small, regular-file-only PEFT checkpoint inventories."""

    def inspect(path: Path, trusted_mount: Path | None = None) -> dict:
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
        if trusted_mount is not None:
            if (
                not path.is_absolute()
                or not trusted_mount.is_absolute()
                or ".." in path.parts
                or ".." in trusted_mount.parts
            ):
                raise ValueError("Checkpoint must be a lexical descendant of the trusted mount")
            relative = path.relative_to(trusted_mount)
            if not relative.parts:
                raise ValueError("Checkpoint cannot be the trusted mount itself")
            current = trusted_mount
            for component in relative.parts:
                current = current / component
                if current.is_symlink():
                    raise ValueError("Checkpoint contains a symlink below the trusted mount")
            canonical_mount, canonical = trusted_mount.resolve(strict=True), path.resolve(strict=True)
            if canonical == canonical_mount or not canonical.is_relative_to(canonical_mount):
                raise ValueError("Checkpoint escapes the trusted mount")
            path = canonical
        if path.is_symlink() or path.resolve() != path or not path.is_dir():
            raise ValueError("Source checkpoint must be a regular directory")
        files = {}
        for item in sorted(path.iterdir()):
            if (
                item.is_symlink()
                or not item.is_file()
                or item.name not in allowed
                or item.stat().st_size > 2 * 1024**3
            ):
                raise ValueError("Unsupported checkpoint file or symlink")
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    digest.update(chunk)
            files[item.name] = {"bytes": item.stat().st_size, "sha256": digest.hexdigest()}
        if not {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"} <= files.keys():
            raise ValueError("Source checkpoint is incomplete")
        return {"files": files, "sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}

    return inspect


def build_training_reader(validator=None):
    """Bind an aligned checkpoint to reviewed completion, recipe and native-mask evidence."""
    validate = build_aligned_training_validator() if validator is None else validator

    def inspect(root: Path, source_run: str, trusted_mount: Path | None = None) -> dict:
        if trusted_mount is not None:
            relative = root.relative_to(trusted_mount)
            if not root.is_absolute() or not relative.parts or ".." in root.parts:
                raise ValueError("Training evidence must descend from the trusted mount")
            current = trusted_mount
            for component in relative.parts:
                current = current / component
                if current.is_symlink():
                    raise ValueError("Training evidence contains a below-mount symlink")
            canonical_mount, root = trusted_mount.resolve(strict=True), root.resolve(strict=True)
            if root == canonical_mount or not root.is_relative_to(canonical_mount):
                raise ValueError("Training evidence escapes the trusted mount")
        if root.is_symlink() or root.resolve() != root or not root.is_dir():
            raise ValueError("Training evidence must be a regular directory")
        names = ("metadata.json", "smoke.yaml", "alignment-proof.json", "alignment-manifest.json")
        files, documents = {}, {}
        for name in names:
            path = root / name
            if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 4 * 1024**2:
                raise ValueError("Missing or unsafe aligned training evidence")
            raw = path.read_bytes()
            files[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            documents[name] = json.loads(raw)
            if not isinstance(documents[name], dict):
                raise ValueError("Aligned training evidence must contain JSON objects")
        reviewed = {
            "files": files,
            "metadata": documents["metadata.json"],
            "recipe": documents["smoke.yaml"],
            "alignment_proof": documents["alignment-proof.json"],
            "alignment_manifest": documents["alignment-manifest.json"],
        }
        return validate(reviewed, source_run)

    return inspect


def build_merged_reader():
    """Check complete shard coverage against the pinned base index without loading tensor values."""

    def inspect(root: Path, base_index: Path) -> dict:
        if root.is_symlink() or root.resolve() != root or not root.is_dir():
            raise ValueError("Merged model must be a regular local directory")
        config = json.loads((root / "config.json").read_text())
        if config.get("model_type") != "gemma4" or config.get("architectures") != ["Gemma4ForConditionalGeneration"]:
            raise ValueError("Merged model config is not the pinned Gemma architecture")
        index = json.loads((root / "model.safetensors.index.json").read_text())
        weights = index["weight_map"]
        if not weights or set(weights) != set(json.loads(base_index.read_text())["weight_map"]):
            raise ValueError("Merged tensor names differ from the pinned base")
        shards = set(weights.values())
        if any(not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name) for name in shards):
            raise ValueError("Unsafe merged shard path")
        if {item.name for item in root.glob("*.safetensors")} != shards:
            raise ValueError("Merged shard files differ from the index")
        files, seen, total = {}, set(), 0
        for item in sorted(root.rglob("*")):
            if item.is_symlink() or not (item.is_file() or item.is_dir()):
                raise ValueError("Merged output contains a symlink or special file")
            relative = str(item.relative_to(root))
            if (
                (relative != ".gitattributes" and any(part.startswith(".") for part in item.relative_to(root).parts))
                or (relative == ".gitattributes" and not item.is_file())
                or "cache" in item.parts
                or item.suffix in (".pt", ".pth", ".bin")
            ):
                raise ValueError("Merged output contains unsupported training state or cache")
            if item.is_dir():
                continue
            if item.name in shards:
                with item.open("rb") as stream:
                    header_size = struct.unpack("<Q", stream.read(8))[0]
                    if not 2 <= header_size <= 16 * 1024**2:
                        raise ValueError("Invalid merged safetensors header")
                    header = json.loads(stream.read(header_size))
                offset = 0
                tensors = [(name, entry) for name, entry in header.items() if name != "__metadata__"]
                for name, tensor in sorted(tensors, key=lambda pair: pair[1]["data_offsets"][0]):
                    shape, span, dtype = tensor["shape"], tensor["data_offsets"], tensor["dtype"]
                    if (
                        name in seen
                        or weights.get(name) != item.name
                        or dtype not in ("BF16", "F16", "F32")
                        or not isinstance(shape, list)
                        or not all(type(size) is int and size > 0 for size in shape)
                        or not isinstance(span, list)
                        or len(span) != 2
                        or not all(type(value) is int and value >= 0 for value in span)
                        or span != [offset, offset + math.prod(shape) * (4 if dtype == "F32" else 2)]
                    ):
                        raise ValueError("Merged tensor header or index coverage is invalid")
                    seen.add(name)
                    offset = span[1]
                if item.stat().st_size != 8 + header_size + offset:
                    raise ValueError("Merged shard is truncated")
                total += offset
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    digest.update(chunk)
            files[relative] = {"bytes": item.stat().st_size, "sha256": digest.hexdigest()}
        if seen != set(weights) or index.get("metadata", {}).get("total_size") != total:
            raise ValueError("Merged tensor coverage or byte count is incomplete")
        return {"files": files, "tensor_count": len(seen), "structural_verified": True, "serving_verified": False}

    return inspect


def export_plan(
    bundle: Path,
    run_name: str,
    source_volume: str,
    output_volume: str,
    billing_file: Path | None = None,
    workspace: str | None = None,
    checkpoint_review: Path | None = None,
    method: str = "sft",
    source_run: str | None = None,
    training_review: Path | None = None,
    arithmetic_audit_checker: Path | None = None,
    base_integrity_review: Path | None = None,
    training_contract: str = "schema1",
) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", run_name):
        raise ValueError("Invalid export run name")
    if source_volume == output_volume or any(
        not re.fullmatch(r"[\w.-]{1,64}", name, re.ASCII) for name in (source_volume, output_volume)
    ):
        raise ValueError("Use distinct named private source and output Volumes")
    if method not in ("sft", "sft-aligned"):
        raise ValueError("Export method must be sft or sft-aligned")
    if training_contract not in ("schema1", V2_TRAINING_CONTRACT) or (
        training_contract != "schema1" and method != "sft-aligned"
    ):
        raise ValueError("Select an explicit supported aligned training review contract")
    if method == "sft" and (source_run is not None or training_review is not None):
        raise ValueError("Legacy SFT20 export does not accept aligned training options")
    arithmetic = None
    if arithmetic_audit_checker is not None or base_integrity_review is not None:
        if method != "sft-aligned" or arithmetic_audit_checker is None or base_integrity_review is None:
            raise ValueError(
                "Explicit arithmetic audit requires an aligned SFT100 or SFT500 candidate and both reviewed audit inputs"
            )
        arithmetic = arithmetic_inputs(arithmetic_audit_checker, base_integrity_review)
    if training_contract == V2_TRAINING_CONTRACT and arithmetic is None:
        raise ValueError("Schema2 export requires the unchanged complete arithmetic audit")
    training = None
    source_checkpoint = f"/source{SOURCE_CHECKPOINT}"
    if method == "sft-aligned":
        if (
            not isinstance(source_run, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", source_run)
            or training_review is None
        ):
            raise ValueError("Aligned export requires a reviewed source run and training evidence directory")
        validator = build_training_validator() if training_contract == V2_TRAINING_CONTRACT else None
        training = build_training_reader(validator)(training_review, source_run)
        expected_step = training["recipe"]["max_steps"]
        if type(expected_step) is not int or expected_step not in ALIGNED_EXPORT_STEPS:
            raise ValueError("Aligned export requires a reviewed 100-step or 500-step training recipe")
        source_checkpoint = f"/source/{source_run}/checkpoint-{expected_step}"
    inventory = bundle_inventory(bundle)
    if set(inventory["files"]) != HELPERS:
        raise ValueError("Export bundle must contain exactly the four reviewed helper files")
    record = billing_evidence(billing_file, workspace) if billing_file is not None else None
    if record is not None and record["free_volume_storage_headroom_gib"] < 64:
        raise ValueError("Export requires 64 GiB of verified free Volume storage headroom")
    review = json.loads(checkpoint_review.read_text()) if checkpoint_review is not None else None
    if review is not None:
        if (
            not isinstance(review, dict)
            or set(review) != {"files", "sha256"}
            or not isinstance(review["files"], dict)
            or not {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"} <= review["files"].keys()
            or review["sha256"] != hashlib.sha256(json.dumps(review["files"], sort_keys=True).encode()).hexdigest()
        ):
            raise ValueError("Invalid checkpoint review inventory")
        for entry in review["files"].values():
            if (
                not isinstance(entry, dict)
                or set(entry) != {"bytes", "sha256"}
                or type(entry["bytes"]) is not int
                or not 0 < entry["bytes"] <= 2 * 1024**3
                or not isinstance(entry["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            ):
                raise ValueError("Invalid reviewed checkpoint file hash or size")
    plan = {
        "bundle": str(bundle.resolve(strict=True)),
        "bundle_inventory": inventory,
        "backend_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "common_source_sha256": hashlib.sha256(Path(__file__).with_name("modal_smoke.py").read_bytes()).hexdigest(),
        "image": IMAGE,
        "resources": dict(RESOURCE_PARAMETERS),
        "image_builder_version": "2025.06",
        "run_name": run_name,
        "source_volume": source_volume,
        "output_volume": output_volume,
        "source_checkpoint": source_checkpoint,
        "artifact_path": f"/artifacts/{run_name}",
        "billing_evidence_file": str(billing_file.resolve(strict=True)) if billing_file else None,
        "billing_evidence": record,
        "workspace": workspace,
        "checkpoint_review_file": str(checkpoint_review.resolve(strict=True)) if checkpoint_review else None,
        "checkpoint_inventory": review,
        "credits_only_ready": record is not None,
        "export_ready": record is not None and review is not None,
        "max_durable_artifact_bytes": 64 * 1024**3,
        "minimum_free_local_disk_gib": 180,
        "minimum_free_ram_gib": 96,
        "model": MODEL,
        "revision": REVISION,
        "command": [
            "halo",
            "run",
            "merge-peft-adapters",
            "--adapter_dir",
            source_checkpoint,
            "--output_dir",
            f"/tmp/ledgerpay-export/{run_name}/merged",
            "--streaming",
            "--base_revision",
            REVISION,
            "--no-trust_remote_code",
        ],
        "environment": {"PYTHONPATH": "/inputs:/workspace", "HALO_IN_CONTAINER": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        "estimated_30_minute_compute_usd": 0.700128,
        "cost_excludes": "startup, image build, storage and network charges",
        "billing_verification_scope": MIXED_BILLING_SCOPE
        if record and record["schema"] == 2
        else "manual evidence; provider billing not API-verified",
        "structural_verified": False,
        "serving_verified": False,
    }
    if training is not None:
        plan.update(
            method=method,
            source_run=source_run,
            expected_step=expected_step,
            training_review=str(training_review.resolve(strict=True)),
            training_provenance=training,
            aligned_validator_source_sha256=hashlib.sha256(
                Path(__file__).with_name("serve_evaluate.py").read_bytes()
            ).hexdigest(),
        )
    if record and record["schema"] == 2:
        plan["billing_provenance_source_sha256"] = hashlib.sha256(
            Path(__file__).with_name("modal_billing.py").read_bytes()
        ).hexdigest()
    if training_contract == V2_TRAINING_CONTRACT:
        plan["training_review_contract"] = training_contract
        plan["training_review_source_sha256"] = hashlib.sha256(
            Path(__file__).with_name("training_review_v2.py").read_bytes()
        ).hexdigest()
    if arithmetic is not None:
        plan["arithmetic_audit"] = arithmetic
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return plan


def make_export_worker(volume, arithmetic: bool = False, training_contract: str = "schema1"):
    if type(arithmetic) is not bool:
        raise ValueError("Worker arithmetic mode must be an explicit boolean")
    arithmetic_mode = arithmetic
    if training_contract not in ("schema1", V2_TRAINING_CONTRACT) or (
        training_contract == V2_TRAINING_CONTRACT and not arithmetic
    ):
        raise ValueError("Schema2 workers require the explicit contract and arithmetic audit")
    training_mode = training_contract
    training_source = hashlib.sha256(Path(__file__).with_name("training_review_v2.py").read_bytes()).hexdigest()
    inspect_checkpoint, inspect_merged = build_checkpoint_reader(), build_merged_reader()
    validator = build_training_validator() if training_contract == V2_TRAINING_CONTRACT else None
    inspect_training = build_training_reader(validator)
    validate_arithmetic = validate_arithmetic_report if arithmetic else None
    run_bounded = build_bounded_command_runner()
    persist_failure = build_failure_writer()
    persist_audit_failure = build_failure_writer(("train.log", "resume.log", "arithmetic-audit.log"))
    persist_audit_reports = build_arithmetic_failure_writer()

    def worker(plan: dict) -> dict:
        if bool(plan.get("arithmetic_audit")) != arithmetic_mode:
            raise ValueError("Worker arithmetic mode differs from the reviewed plan")
        if plan.get("training_review_contract", "schema1") != training_mode or (
            training_mode != "schema1" and plan.get("training_review_source_sha256") != training_source
        ):
            raise ValueError("Worker training review contract or source differs from the reviewed plan")
        record = plan["billing_evidence"]
        if not plan["export_ready"] or not record:
            raise ValueError("Export requires reviewed checkpoint and credits-only billing evidence")
        now = datetime.now(UTC)
        expiry = record["applicable_compute_credit_expires_at_utc"]
        if not timedelta(0) <= now - datetime.fromisoformat(record["verified_at_utc"]) <= timedelta(hours=1) or (
            expiry is not None and datetime.fromisoformat(expiry) <= now + timedelta(seconds=1800)
        ):
            raise ValueError("Export billing evidence became stale")
        run = Path("/tmp/ledgerpay-export") / plan["run_name"]
        destination = Path(plan["artifact_path"])
        if (
            run.exists()
            or run.is_symlink()
            or destination.exists()
            or destination.is_symlink()
            or destination.with_name(destination.name + "-failure-artifacts").exists()
        ):
            raise ValueError("Export run or destination already exists")
        run.mkdir(parents=True)
        created = False
        try:
            (run / "metadata.json").write_text(json.dumps({"status": "source_checkpoint", "training_verified": False}))
            checkpoint = Path(plan["source_checkpoint"])
            if inspect_checkpoint(checkpoint, trusted_mount=Path("/source")) != plan["checkpoint_inventory"]:
                raise ValueError("Source checkpoint differs from the reviewed inventory")
            expected_step = 20
            if plan.get("method") == "sft-aligned":
                training = inspect_training(checkpoint.parent, plan["source_run"], trusted_mount=Path("/source"))
                expected_step = training["recipe"]["max_steps"]
                if (
                    type(expected_step) is not int
                    or expected_step not in ALIGNED_EXPORT_STEPS
                    or type(plan.get("expected_step")) is not int
                    or plan["expected_step"] != expected_step
                    or plan["source_checkpoint"] != f"/source/{plan['source_run']}/checkpoint-{expected_step}"
                    or training != plan["training_provenance"]
                ):
                    raise ValueError("Source checkpoint or training evidence differs from the reviewed recipe")
            arithmetic = plan.get("arithmetic_audit")
            if arithmetic:
                if (
                    plan.get("method") != "sft-aligned"
                    or expected_step not in ALIGNED_EXPORT_STEPS
                    or arithmetic.get("required") is not True
                ):
                    raise ValueError(
                        "Required arithmetic auditing is supported only for an aligned SFT100 or SFT500 candidate"
                    )
                for name, filename in ARITHMETIC_FILES:
                    record = arithmetic["inputs"][name]
                    source = Path("/inputs") / filename
                    if (
                        source.is_symlink()
                        or not source.is_file()
                        or source.stat().st_size != record["bytes"]
                        or hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]
                    ):
                        raise ValueError("Runtime arithmetic input differs from its reviewed hash")
            environment = {**os.environ, **plan["environment"]}
            for key, folder in {
                "HF_HOME": "cache/hf",
                "HF_HUB_CACHE": "cache/hf/hub",
                "HF_DATASETS_CACHE": "cache/datasets",
                "TMPDIR": "tmp",
                "HALO_DATA_ROOT": "data",
            }.items():
                environment[key] = str(run / folder)
                (run / folder).mkdir(parents=True, exist_ok=True)
            probe = (
                "import json,sys,shutil; from pathlib import Path; "
                "from competition.ledgerpay.run_smoke import verify_local_scratch; "
                "from competition.ledgerpay.training_preflight import check_checkpoint,_available_ram; "
                "p=Path(sys.argv[2]); c=check_checkpoint(Path(sys.argv[1])); verify_local_scratch(p)\n"
                "if c['global_step']!=int(sys.argv[3]): raise ValueError('Export checkpoint step differs from the reviewed recipe')\n"
                "if shutil.disk_usage(p).free<180*1024**3: raise ValueError('Insufficient local disk')\n"
                "if _available_ram(Path('/proc/meminfo'),Path('/sys/fs/cgroup'))<96*1024**3: raise ValueError('Insufficient RAM')\n"
                "print(json.dumps(c))"
            )
            (run / "metadata.json").write_text(json.dumps({"status": "preflight", "training_verified": False}))
            checked = subprocess.run(
                ["python", "-c", probe, str(checkpoint), str(run), str(expected_step)],
                cwd="/workspace",
                env=environment,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if checked.returncode:
                tails = []
                for label, text in (("stdout", checked.stdout), ("stderr", checked.stderr)):
                    data = text.encode(errors="replace")
                    if len(data) > 192 * 1024:
                        data = data[-192 * 1024 :]
                        data = data.split(b"\n", 1)[1] if b"\n" in data else b""
                    tails.append(label.encode() + b":\n" + data + b"\n")
                (run / "train.log").write_bytes(b"".join(tails))
                raise subprocess.CalledProcessError(checked.returncode, checked.args)
            checkpoint_metadata = json.loads(checked.stdout)
            if (
                type(checkpoint_metadata.get("global_step")) is not int
                or checkpoint_metadata["global_step"] != expected_step
            ):
                raise ValueError("Export checkpoint step differs from the reviewed recipe")
            sidecars = {}
            shared_started = time.monotonic()
            if arithmetic:
                audit_environment = {
                    **environment,
                    "HF_HUB_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                }
                (run / "metadata.json").write_text(
                    json.dumps({"status": "arithmetic_source_preflight", "arithmetic_verified": False})
                )
                with (run / "arithmetic-audit.log").open("wb") as log:
                    run_bounded(
                        [
                            "python",
                            "/inputs/arithmetic-audit.py",
                            "--source-preflight",
                            "--output",
                            str(run / "arithmetic-source-preflight.json"),
                        ],
                        environment=audit_environment,
                        log=log,
                        timeout=120,
                    )
                proof = run / "arithmetic-source-preflight.json"
                if proof.is_symlink() or not proof.is_file() or not 0 < proof.stat().st_size <= 131072:
                    raise ValueError("Source preflight must produce a bounded regular implementation receipt")
                sidecars[proof.name] = proof.read_bytes()
                source_proof = json.loads(sidecars[proof.name])
                if (
                    type(source_proof.get("schema")) is not int
                    or source_proof["schema"] != 1
                    or source_proof.get("purpose") != "merge_arithmetic_source_preflight"
                    or source_proof.get("status") != "source_identity_verified"
                    or source_proof.get("arithmetic_verified") is not False
                    or source_proof.get("numerical_forward_equivalence_established") is not False
                    or source_proof.get("source_identity", {}).get("verified") is not True
                ):
                    raise ValueError("Reviewed implementation source preflight did not verify the installed fold")
            (run / "metadata.json").write_text(json.dumps({"status": "merge", "training_verified": False}))
            with (run / "train.log").open("wb") as log:
                if arithmetic:
                    run_bounded(
                        plan["command"],
                        environment=environment,
                        log=log,
                        timeout=min(1320, 1500 - (time.monotonic() - shared_started)),
                    )
                else:
                    subprocess.run(
                        plan["command"],
                        cwd="/workspace",
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=1320,
                        check=True,
                    )
            merged = run / "merged"
            base_index = (
                run
                / "cache/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots"
                / plan["revision"]
                / "model.safetensors.index.json"
            )
            result = inspect_merged(merged, base_index)
            provenance = {
                "status": "complete",
                "plan": plan,
                "source_checkpoint": checkpoint_metadata,
                "merged": result,
            }
            if arithmetic:
                if result["tensor_count"] != 1013:
                    raise ValueError("Required arithmetic verification needs the complete pinned 1013-tensor layout")
                snapshot = {
                    **provenance,
                    "status": "structural_snapshot",
                    "purpose": "pre_arithmetic_structural_snapshot",
                    "arithmetic_verified": False,
                }
                snapshot_path = run / "pre-arithmetic-provenance.json"
                sidecars[snapshot_path.name] = (json.dumps(snapshot, indent=2, sort_keys=True) + "\n").encode()
                snapshot_path.write_bytes(sidecars[snapshot_path.name])
                timeout = min(900, math.floor(1500 - (time.monotonic() - shared_started)))
                if timeout < 1:
                    raise TimeoutError("The shared merge and arithmetic budget was exhausted")
                (run / "metadata.json").write_text(
                    json.dumps({"status": "arithmetic_audit", "arithmetic_verified": False})
                )
                report_path = run / "arithmetic-audit.json"
                command = [
                    "python",
                    "/inputs/arithmetic-audit.py",
                    "--base-dir",
                    str(base_index.parent),
                    "--adapter-dir",
                    str(checkpoint),
                    "--merged-dir",
                    str(merged),
                    "--base-hf-integrity",
                    "/inputs/base-integrity-review.json",
                    "--merge-provenance",
                    str(snapshot_path),
                    "--expected-checkpoint-step",
                    str(expected_step),
                    "--output",
                    str(report_path),
                    "--threads",
                    "2",
                    "--chunk-mib",
                    "16",
                    "--deadline-seconds",
                    str(timeout),
                ]
                with (run / "arithmetic-audit.log").open("ab") as log:
                    run_bounded(command, environment=audit_environment, log=log, timeout=timeout)
                if (
                    report_path.is_symlink()
                    or not report_path.is_file()
                    or not 0 < report_path.stat().st_size <= 8 * 1024**2
                ):
                    raise ValueError("Arithmetic audit must produce a bounded regular report")
                sidecars[report_path.name] = report_path.read_bytes()
                report = json.loads(sidecars[report_path.name])
                if report.get("source_identity") != source_proof["source_identity"]:
                    raise ValueError(
                        "Fold implementation identity changed between source preflight and arithmetic audit"
                    )
                validate_arithmetic(
                    report,
                    model=plan["model"],
                    revision=plan["revision"],
                    checkpoint_step=expected_step,
                    base_receipt_sha256=arithmetic["inputs"]["base_integrity_review"]["sha256"],
                    structural_snapshot_sha256=hashlib.sha256(sidecars[snapshot_path.name]).hexdigest(),
                )
                provenance.update(
                    arithmetic_verified=True,
                    arithmetic_audit={
                        "passed": True,
                        "report_file": report_path.name,
                        "report_sha256": hashlib.sha256(sidecars[report_path.name]).hexdigest(),
                        "structural_snapshot_file": snapshot_path.name,
                        "structural_snapshot_sha256": hashlib.sha256(sidecars[snapshot_path.name]).hexdigest(),
                        "source_preflight_file": "arithmetic-source-preflight.json",
                        "source_preflight_sha256": hashlib.sha256(
                            sidecars["arithmetic-source-preflight.json"]
                        ).hexdigest(),
                        "report": report,
                    },
                )
            provenance_json = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
            state = (checkpoint / "trainer_state.json").read_bytes()
            size = (
                sum(value["bytes"] for value in result["files"].values())
                + len(provenance_json.encode())
                + len(state)
                + sum(map(len, sidecars.values()))
            )
            if size > plan["max_durable_artifact_bytes"]:
                raise ValueError("Merged artifacts exceed the 64 GiB storage budget")
            destination.mkdir(parents=True)
            created = True
            shutil.copytree(merged, destination / "merged")
            (destination / "checkpoint-metadata.json").write_bytes(state)
            for name, raw in sidecars.items():
                (destination / name).write_bytes(raw)
            (destination / "provenance.json").write_text(provenance_json)
            volume.commit()
            response = {
                "structural_verified": True,
                "serving_verified": False,
                "volume": plan["output_volume"],
                "path": f"/{plan['run_name']}",
            }
            if arithmetic:
                response.update(arithmetic_verified=True, numerical_forward_equivalence_established=False)
            return response
        except Exception as exc:
            try:
                if created:
                    shutil.rmtree(destination)
                if plan.get("arithmetic_audit"):
                    persist_audit_failure(run, destination, volume, exc)
                    persist_audit_reports(run, destination, volume)
                else:
                    persist_failure(run, destination, volume, exc)
            except Exception as diagnostic_error:
                sys.stderr.write(f"Export failure diagnostics unavailable: {type(diagnostic_error).__name__}\n")
            raise RuntimeError("Export failed; inspect sanitized diagnostics") from None

    return worker


def submit(plan: dict, expected_plan_sha256: str) -> dict:
    actual = export_plan(
        Path(plan["bundle"]),
        plan["run_name"],
        plan["source_volume"],
        plan["output_volume"],
        Path(plan["billing_evidence_file"]) if plan["billing_evidence_file"] else None,
        plan["workspace"],
        Path(plan["checkpoint_review_file"]) if plan["checkpoint_review_file"] else None,
        plan.get("method", "sft"),
        plan.get("source_run"),
        Path(plan["training_review"]) if plan.get("training_review") else None,
        Path(plan["arithmetic_audit"]["inputs"]["checker"]["path"]) if plan.get("arithmetic_audit") else None,
        Path(plan["arithmetic_audit"]["inputs"]["base_integrity_review"]["path"])
        if plan.get("arithmetic_audit")
        else None,
        plan.get("training_review_contract", "schema1"),
    )
    if actual != plan or actual["sha256"] != expected_plan_sha256 or not actual["export_ready"]:
        raise ValueError("Export requires the complete unchanged reviewed plan")
    plan = actual
    if not all(os.environ.get(name) for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")):
        raise ValueError("Modal authentication is required through secure environment settings")
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = plan["image_builder_version"]
    import modal  # noqa: PLC0415 — optional remote submission dependency.

    with tempfile.TemporaryDirectory(prefix="ledgerpay-export-inputs-") as temporary:
        staged = Path(temporary) / "inputs"
        for relative in plan["bundle_inventory"]["files"]:
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(plan["bundle"]) / relative, target)
        if bundle_inventory(staged) != plan["bundle_inventory"]:
            raise ValueError("Export helper files changed during staging")
        if plan.get("arithmetic_audit"):
            for name, target in ARITHMETIC_FILES:
                record = plan["arithmetic_audit"]["inputs"][name]
                raw = Path(record["path"]).read_bytes()
                if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
                    raise ValueError("Reviewed arithmetic input changed during staging")
                (staged / target).write_bytes(raw)
        app = modal.App(f"ledgerpay-export-{plan['run_name']}")
        image = (
            modal.Image.from_registry(IMAGE, platform="linux/amd64")
            .entrypoint([])
            .env(plan["environment"])
            .add_local_dir(staged, "/inputs", copy=False)
        )
        source = modal.Volume.from_name(plan["source_volume"], create_if_missing=False, version=2)
        output = modal.Volume.from_name(plan["output_volume"], create_if_missing=True, version=2)
        function = app.function(
            image=image,
            volumes={"/source": source.with_mount_options(read_only=True), "/artifacts": output},
            **dict(RESOURCE_PARAMETERS),
        )(
            make_export_worker(
                output,
                arithmetic=bool(plan.get("arithmetic_audit")),
                training_contract=plan.get("training_review_contract", "schema1"),
            )
        )
        if billing_evidence(Path(plan["billing_evidence_file"]), plan["workspace"]) != plan["billing_evidence"]:
            raise ValueError("Export billing record changed before submission")
        with app.run():
            return function.remote(plan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--source-volume", required=True)
    parser.add_argument("--output-volume", required=True)
    parser.add_argument("--billing-evidence", type=Path)
    parser.add_argument("--workspace")
    parser.add_argument("--checkpoint-review", type=Path)
    parser.add_argument("--method", choices=("sft", "sft-aligned"), default="sft")
    parser.add_argument("--source-run")
    parser.add_argument("--training-review", type=Path)
    parser.add_argument("--arithmetic-audit-checker", type=Path)
    parser.add_argument("--base-integrity-review", type=Path)
    parser.add_argument("--training-contract", choices=("schema1", V2_TRAINING_CONTRACT), default="schema1")
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        plan = export_plan(
            args.bundle,
            args.run_name,
            args.source_volume,
            args.output_volume,
            args.billing_evidence,
            args.workspace,
            args.checkpoint_review,
            args.method,
            args.source_run,
            args.training_review,
            args.arithmetic_audit_checker,
            args.base_integrity_review,
            args.training_contract,
        )
        if args.dry_run:
            result = {"dry_run": True, "plan": plan}
        else:
            if not args.expected_plan_sha256:
                raise ValueError("Execution requires the reviewed export plan hash")
            result = submit(plan, args.expected_plan_sha256)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Modal export failed: {type(exc).__name__}; inspect the plan and sanitized diagnostics\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
