"""Bounded assisted SFT500 training with an independently checked499 resume."""

import errno
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path

from competition.ledgerpay import (
    arithmetic_features,
    arithmetic_prompt,
    contrastive_curriculum,
    run_smoke,
    training_alignment,
    training_preflight,
)
from competition.ledgerpe_assisted import admission, alignment, training, training_bundle
from competition.ledgerpe_curriculum import composition, curriculum, frontend

ROOT_FILES = frozenset(
    {
        "original-source-trajectories.jsonl",
        "source-trajectories.jsonl",
        "rationale-audit.json",
        "assisted-manifest.json",
        "alignment-manifest.json",
        "gemma-aligned.jinja",
        "gemma-smoke.yaml",
    }
)
RUN_NAME = admission.RUN_NAME
EXECUTION_TIMEOUTS = (
    ("training_timeout_seconds", 3800),
    ("subprocess_timeout_seconds", 4000),
    ("worker_timeout_seconds", 4200),
    ("startup_timeout_seconds", 600),
)


def _record(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": admission.sha(path.read_bytes())}


def _save(path: Path, value: dict) -> None:
    path.write_bytes(admission.canonical(value) + b"\n")


def bundle_inventory(bundle: Path) -> dict:
    """Hash the exact seven root inputs and bounded Arrow files, rejecting links and unscoped entries."""
    inventory = training_bundle.inventory(bundle)
    files = inventory
    for name in files:
        admission.require(
            name in ROOT_FILES
            or name == "aligned-dataset/dataset_dict.json"
            or re.fullmatch(
                r"aligned-dataset/(train|test)/(state\.json|dataset_info\.json|data-\d{5}-of-\d{5}\.arrow)", name
            ),
            "Unscoped assisted bundle file",
        )
    admission.require(
        set(files) >= ROOT_FILES
        and "aligned-dataset/dataset_dict.json" in files
        and all(
            any(re.fullmatch(rf"aligned-dataset/{split}/data-\d{{5}}-of-\d{{5}}\.arrow", name) for name in files)
            for split in ("train", "test")
        ),
        "Incomplete assisted Arrow bundle",
    )
    canonical = training_bundle.canonical_input_root(bundle)
    for path in canonical.rglob("*"):
        if path.is_dir():
            admission.require(
                str(path.relative_to(canonical))
                in ("aligned-dataset", "aligned-dataset/train", "aligned-dataset/test"),
                "Unscoped assisted bundle directory",
            )
    return {"files": files, "sha256": admission.sha(admission.canonical(files))}


def source_inventory(bundle_files: dict) -> dict:
    files = dict(bundle_files)
    for module in (
        run_smoke,
        training_preflight,
        training_alignment,
        arithmetic_features,
        arithmetic_prompt,
        training,
        training_bundle,
        alignment,
        admission,
        contrastive_curriculum,
        composition,
        curriculum,
        frontend,
    ):
        path = Path(module.__file__)
        files["competition/" + path.parent.name + "/" + path.name] = _record(path)
    files["competition/ledgerpe_assisted/runner.py"] = _record(Path(__file__))
    return {"files": files, "sha256": admission.sha(admission.canonical(files))}


def build_plan(bundle: Path, scratch: Path, halo_root: Path, *, helper_paths: bool = False) -> dict:
    """Reconstruct selected E targets and freeze their complete effective recipe/source plan."""
    admission.require(type(helper_paths) is bool, "Explicit helper mode required")
    inventory = bundle_inventory(bundle)
    canonical_bundle = training_bundle.canonical_input_root(bundle)
    bundle = bundle if bundle == training_bundle.INPUT_ALIAS else canonical_bundle
    scratch, halo_root = scratch.resolve(strict=True), halo_root.resolve(strict=True)
    output = scratch / RUN_NAME
    admission.require(
        not output.exists()
        and scratch.is_dir()
        and not scratch.is_relative_to(canonical_bundle)
        and not halo_root.is_relative_to(canonical_bundle),
        "Fresh scratch and stock Halo outside bundle required",
    )
    recipe = training_bundle.verify_recipe((bundle / "gemma-smoke.yaml").read_bytes())
    paths = {
        "dataset": str(bundle / "aligned-dataset"),
        "chat_template": str(bundle / "gemma-aligned.jinja"),
        "output_dir": str(output / "checkpoints"),
    }
    if helper_paths:
        recipe = {**recipe, **paths, "dataset": [paths["dataset"]]}
    else:
        admission.require(
            recipe["dataset"] == [paths["dataset"]]
            and recipe["chat_template"] == paths["chat_template"]
            and recipe["output_dir"] == paths["output_dir"],
            "Actual E paths must match the frozen complete recipe",
        )
    admission.validate_recipe(recipe, paths=paths if helper_paths else None)
    assisted_manifest = admission.read_json((bundle / "assisted-manifest.json").read_bytes())
    native_manifest = admission.read_json((bundle / "alignment-manifest.json").read_bytes())
    original, assisted = (
        (bundle / name).read_bytes() for name in ("original-source-trajectories.jsonl", "source-trajectories.jsonl")
    )
    admission.require(
        admission.sha(original) == training_bundle.ORIGINAL_SOURCE_SHA256
        and admission.sha(assisted) == training_bundle.ASSISTED_SOURCE_SHA256,
        "Pinned original/assisted teaching source differs",
    )
    rebuilt_manifest, expected_rows, expected_audit, rebuilt_source = frontend.prepare_training(
        original, training_bundle.ORIGINAL_SOURCE_SHA256
    )
    admission.require(
        admission.canonical(rebuilt_manifest) == admission.canonical(assisted_manifest) and rebuilt_source == assisted,
        "Selected curriculum source or manifest differs from reconstruction",
    )
    admission.require(
        admission.canonical(admission.read_json((bundle / "rationale-audit.json").read_bytes()))
        == admission.canonical(expected_audit),
        "Rationale audit differs from actual transformation",
    )
    request, binding = alignment.build_alignment_request(
        original,
        training_bundle.ORIGINAL_SOURCE_SHA256,
        assisted,
        assisted_manifest,
        bundle / "aligned-dataset",
        recipe,
        dict(training_bundle.TOKENIZER_SHA256),
    )
    expected_native = training_bundle.build_mechanical_manifest(
        assisted_manifest,
        expected_rows,
        (bundle / "gemma-aligned.jinja").read_text(),
        dict(training_bundle.TOKENIZER_SHA256),
    )
    admission.require(
        admission.canonical(native_manifest) == admission.canonical(expected_native),
        "Mechanical native manifest differs from actual assisted inputs",
    )
    source = source_inventory(inventory["files"])
    launch = ["halo", "launch", "sft", str(output / "smoke.yaml"), "-n", "1"]
    plan = {
        "schema": 1,
        "contract": admission.CONTRACT,
        "bundle": str(bundle),
        "scratch": str(scratch),
        "halo_root": str(halo_root),
        "output": str(output),
        "inventory": inventory,
        "source": source,
        "config": recipe,
        "binding": binding,
        "assisted_manifest": assisted_manifest,
        "native_manifest": native_manifest,
        "split_row_counts": {k: len(v) for k, v in request["expected_splits"].items()},
        "commands": [launch, [*launch, f"--resume_from_checkpoint={output}/checkpoints/checkpoint-499"]],
        "timeouts": dict(EXECUTION_TIMEOUTS),
        "helper_paths": helper_paths,
        "actual_job_admissible": not helper_paths,
        "retries": 0,
    }
    plan["sha256"] = admission.sha(admission.canonical(plan))
    return plan


class PreflightFailure(ValueError):
    """A fixed, public reason code; arbitrary subprocess/exception text is never retained."""


def verify_input_readonly(bundle: Path, *, record=None) -> dict:
    """Verify the pinned alias and two denied write capabilities, writing zero input bytes.

    statvfs is observational: Modal's configured read-only 9p mount does not set
    ST_RDONLY. Only EROFS/EACCES/EPERM are accepted, with no retries or fallback.
    """
    observations = {"bytes_written": 0, "kernel_readonly_claimed": False}

    def update(step, **values):
        observations.update(values)
        if record is not None:
            record(step, observations)

    def require(condition, reason):
        if not condition:
            raise PreflightFailure(reason)

    update("input_identity")
    canonical = training_bundle.canonical_input_root(bundle)
    update("input_identity", lexical_root=str(bundle), canonical_root=str(canonical))
    require(
        bundle == training_bundle.INPUT_ALIAS
        and bundle.is_symlink()
        and canonical == training_bundle.INPUT_VOLUME_ROOT,
        "pinned_input_volume_alias_required",
    )
    before = bundle_inventory(bundle)
    flags = os.statvfs(bundle).f_flag
    update(
        "input_create_denial",
        inventory_before=before,
        statvfs_flags=flags,
        statvfs_st_rdonly_observed=bool(flags & os.ST_RDONLY),
    )
    denied = (errno.EROFS, errno.EACCES, errno.EPERM)
    probe = bundle / (".ledgerpe-ro-probe-" + uuid.uuid4().hex)
    try:
        descriptor = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        update("input_create_denial", create_errno=exc.errno, create_denied=exc.errno in denied)
        require(exc.errno in denied, "input_create_denial_unverified")
    else:
        # A writable backend is quarantined. Conditional unlink cannot atomically
        # prove ownership against concurrent replacement, so never delete any path.
        os.close(descriptor)
        update(
            "input_create_denial",
            create_denied=False,
            unexpected_created_probe=probe.name,
            automatic_cleanup_performed=False,
            input_namespace_quarantined=True,
        )
        raise PreflightFailure("input_create_unexpectedly_allowed")
    protected = canonical / "gemma-smoke.yaml"
    # Inventory already verified this exact regular file; no truncation, append or write call is made.
    update("input_existing_write_denial", protected_file="gemma-smoke.yaml")
    require(protected.is_file() and not protected.is_symlink(), "protected_input_file_missing")
    try:
        descriptor = os.open(protected, os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        update("input_existing_write_denial", existing_errno=exc.errno, existing_write_denied=exc.errno in denied)
        require(exc.errno in denied, "input_existing_write_denial_unverified")
    else:
        os.close(descriptor)
        update("input_existing_write_denial", existing_write_denied=False)
        raise PreflightFailure("input_existing_write_unexpectedly_allowed")
    after = bundle_inventory(bundle)
    update("input_inventory_after", inventory_after=after)
    require(admission.canonical(before) == admission.canonical(after), "input_inventory_changed_during_probe")
    update("input_readonly_verified", passed=True)
    return observations


def verify_runtime(plan: dict, *, report_path: Path | None = None) -> dict:
    """Persist each preflight observation before its guard, without loading model weights."""
    report = {
        "schema": 1,
        "phase": "resource_preflight",
        "status": "running",
        "passed": False,
        "step": "initializing",
        "observations": {},
    }
    if report_path is not None:
        admission.require(
            not report_path.is_symlink()
            and report_path.resolve() == report_path.absolute()
            and not report_path.resolve().is_relative_to(Path(plan["bundle"]).resolve()),
            "Preflight metadata output must be canonical and outside inputs",
        )

    def update(step, **observations):
        report["step"] = step
        report["observations"].update(observations)
        if report_path is not None:
            _save(report_path, report)

    def require(condition, reason):
        if not condition:
            raise PreflightFailure(reason)

    try:
        update("local_scratch")
        scratch = Path(plan["scratch"])
        filesystem = run_smoke.verify_local_scratch(scratch)
        update("local_scratch", filesystem=filesystem)

        def input_record(step, values):
            update(step, input_readonly=dict(values))

        readonly = verify_input_readonly(Path(plan["bundle"]), record=input_record)
        update("free_disk")
        free_disk = shutil.disk_usage(scratch).free
        update("free_disk", free_disk_bytes=free_disk)
        require(free_disk >= 180 * 1024**3, "insufficient_local_disk")
        update("available_ram")
        available = training_preflight._available_ram(Path("/proc/meminfo"), Path("/sys/fs/cgroup"))
        update("available_ram", available_ram_bytes=available)
        require(available >= 96 * 1024**3, "insufficient_available_ram")
        update("pinned_runtime_gpu")
        probe = """import importlib.metadata,json,torch
r={'halo':importlib.metadata.version('halo'),'modal':importlib.metadata.version('modal'),
   'torch':torch.__version__,'cuda':torch.cuda.is_available(),'device_count':torch.cuda.device_count()}
if r['cuda'] and r['device_count']==1:
 r.update(name=torch.cuda.get_device_name(0),free_bytes=torch.cuda.mem_get_info(0)[0])
print(json.dumps(r))"""
        result = subprocess.run([sys.executable, "-c", probe], check=False, capture_output=True, text=True, timeout=60)
        update(
            "pinned_runtime_gpu",
            runtime_probe_returncode=result.returncode,
            runtime_probe_stdout={
                "bytes": len(result.stdout.encode()),
                "sha256": admission.sha(result.stdout.encode()),
            },
            runtime_probe_stderr={
                "bytes": len(result.stderr.encode()),
                "sha256": admission.sha(result.stderr.encode()),
            },
        )
        require(type(result.returncode) is int and result.returncode == 0, "runtime_probe_failed")
        gpu = admission.read_json(result.stdout.encode())
        require(isinstance(gpu, dict), "runtime_probe_invalid_json")
        # Retain only public, expected runtime fields; never arbitrary subprocess output.
        gpu = {
            key: gpu[key]
            for key in ("halo", "modal", "torch", "cuda", "device_count", "name", "free_bytes")
            if key in gpu
        }
        update("pinned_runtime_gpu", runtime=gpu)
        require(
            gpu.get("halo") == "1.3.0"
            and gpu.get("modal") == "1.7.0"
            and gpu.get("cuda") is True
            and type(gpu.get("device_count")) is int
            and gpu["device_count"] == 1
            and type(gpu.get("name")) is str
            and "H200" in gpu["name"]
            and type(gpu.get("free_bytes")) is int
            and gpu["free_bytes"] >= 110 * 1024**3,
            "pinned_runtime_or_free_h200_required",
        )
        update("stock_halo_entrypoint")
        entrypoint = (Path(plan["halo_root"]) / "scripts/training/sft.py").is_file()
        update("stock_halo_entrypoint", stock_halo_entrypoint_present=entrypoint)
        require(entrypoint, "stock_halo_entrypoint_missing")
        report.update(status="passed", passed=True)
        report.update(
            filesystem=filesystem,
            free_disk_bytes=free_disk,
            available_ram_bytes=available,
            runtime=gpu,
            input_readonly=readonly,
            native_proof_runs_in_same_worker_before_training=True,
        )
        update("complete")
        return report
    except BaseException as exc:
        report.update(
            status="failed",
            passed=False,
            error_type=type(exc).__name__,
            reason=str(exc) if isinstance(exc, PreflightFailure) else "preflight_operation_failed",
        )
        # Names/lines only from this owned module: no exception messages, locals, paths or arbitrary traceback text.
        report["frames"] = [
            {"file": "runner.py", "function": frame.name, "line": frame.lineno}
            for frame in traceback.extract_tb(exc.__traceback__)
            if frame.filename == __file__
        ][-6:]
        if report_path is not None:
            _save(report_path, report)
        exc.preflight_report = report
        raise


def checkpoint_evidence(path: Path, step: int) -> dict:
    """Inspect bytes and finite trainer history without loading weights or unpickling optimizer state."""
    check = training_preflight.check_checkpoint(path, resume=True)
    admission.require(
        check.get("passed") is True
        and type(check.get("global_step")) is int
        and check["global_step"] == step
        and type(check.get("tensor_count")) is int
        and check["tensor_count"] == 230,
        "Exact checkpoint step/230-tensor geometry required",
    )
    inventory = training_preflight.build_checkpoint_inventory_reader()(path)
    state = admission.read_json((path / "trainer_state.json").read_bytes())
    losses, evaluations = [], []
    history = state.get("log_history")
    admission.require(isinstance(history, list) and history, "Finite full training history required")
    for row in history:
        admission.require(
            isinstance(row, dict) and type(row.get("step")) is int and 0 <= row["step"] <= step,
            "Invalid trainer metric step",
        )
        for key in ("loss", "eval_loss", "train_loss", "grad_norm", "learning_rate"):
            if key in row:
                admission.require(
                    type(row[key]) in (int, float) and math.isfinite(row[key]), "Nonfinite trainer metric"
                )
        if "loss" in row:
            losses.append(row["step"])
        if "eval_loss" in row:
            evaluations.append(row["step"])
    admission.require(
        losses == list(range(1, step + 1)) and evaluations == list(range(100, step + 1, 100)),
        "Missing/duplicated training or evaluation loss history",
    )
    return {
        "check": check,
        "inventory": inventory,
        "metrics": {"passed": True, "loss_count": len(losses), "eval_count": len(evaluations)},
    }


def _retain_proof_evidence(output: Path, destination: Path, children: dict) -> dict:
    retained = {}
    for child, receipt in children.items():
        if not isinstance(receipt, dict):
            continue
        admission.require(child in ("length_audit", "native_alignment", "failed_child"), "Unscoped proof child")
        sources = {name + ".log": value for name, value in receipt.get("logs", {}).items()}
        if receipt.get("proof_output", {}).get("exists"):
            sources["proof.json"] = receipt["proof_output"]
        if receipt.get("receipt_path"):
            sources["child-run.json"] = {"path": receipt["receipt_path"]}
        for name, value in sources.items():
            admission.require(
                name in ("stdout.log", "stderr.log", "proof.json", "child-run.json"), "Unscoped proof evidence name"
            )
            path = Path(value["path"])
            admission.require(
                path.resolve().is_relative_to((output / "cache/hf").resolve())
                and path.resolve() == path.absolute()
                and not path.is_symlink()
                and path.is_file()
                and path.stat().st_size <= 8 * 1024**2,
                "Proof evidence outside bounded local cache",
            )
            actual = _record(path)
            if "sha256" in value:
                admission.require(
                    actual == {key: value[key] for key in ("bytes", "sha256")}, "Native proof evidence bytes changed"
                )
            target = destination / "native-proof-evidence" / child / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            admission.require(_record(target) == actual, "Native proof evidence copy changed")
            retained[str(target.relative_to(destination))] = actual
    return retained


def run_training(plan: dict) -> dict:
    """Execute one fresh500-step training and one499-resume, retaining every failure without retry."""
    rebuilt = build_plan(
        Path(plan["bundle"]), Path(plan["scratch"]), Path(plan["halo_root"]), helper_paths=plan["helper_paths"]
    )
    admission.require(admission.canonical(rebuilt) == admission.canonical(plan), "Reviewed training plan drifted")
    admission.require(plan["actual_job_admissible"] is True, "Helper relocation is not an actual job admission")
    output, bundle, root = (Path(plan[key]) for key in ("output", "bundle", "halo_root"))
    output.mkdir()
    metadata = {
        "status": "preflight",
        "started_at": datetime.now(UTC).isoformat(),
        "training_verified": False,
        "method": "sft-aligned",
        "steps": 500,
        "commands": plan["commands"],
        "source": plan["source"],
        "assisted_contract": admission.CONTRACT,
        "assisted_binding": plan["binding"],
        "plan_sha256": plan["sha256"],
        "checkpoint_evidence": {},
        "served_or_merged_verified": False,
        "publication_performed": False,
        "retries": 0,
    }
    _save(output / "metadata.json", metadata)
    _save(output / "smoke.yaml", plan["config"])
    for name in ("alignment-manifest.json", "assisted-manifest.json"):
        shutil.copyfile(bundle / name, output / name)
    began = time.monotonic()
    environment = dict(os.environ)
    environment.update(
        HF_HOME=str(output / "cache/hf"),
        HF_DATASETS_CACHE=str(output / "cache/datasets"),
        TMPDIR=str(output / "tmp"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    for name in ("HF_HOME", "HF_DATASETS_CACHE", "TMPDIR"):
        Path(environment[name]).mkdir(parents=True, exist_ok=True)
    proof = {}
    try:
        runtime = verify_runtime(plan, report_path=output / "preflight-report.json")
        metadata["preflight"] = {
            "runtime": runtime,
            "dataset": {
                "passed": False,
                "row_count": sum(plan["split_row_counts"].values()),
                "split_row_counts": plan["split_row_counts"],
            },
        }
        proof = alignment.verify_assisted_alignment(
            (bundle / "original-source-trajectories.jsonl").read_bytes(),
            training_bundle.ORIGINAL_SOURCE_SHA256,
            (bundle / "source-trajectories.jsonl").read_bytes(),
            plan["assisted_manifest"],
            bundle / "aligned-dataset",
            plan["config"],
            output / "cache/hf",
            dict(training_bundle.TOKENIZER_SHA256),
        )
        admission.validate_proof(proof, plan["binding"], plan["assisted_manifest"])
        metadata["preflight"]["dataset"].update(passed=True, old_frontend_used=False, actual_arrow_native_proof=True)
        _save(output / "alignment-proof.json", proof["native_alignment_proof"])
        _save(output / "assisted-proof.json", proof)
        metadata["alignment_runtime_proof"] = proof["native_alignment_proof"]
        metadata["assisted_files"] = {name: _record(output / name) for name in admission.SIDECARS[4:]}
        for phase, command in zip(("initial", "resumed"), plan["commands"], strict=True):
            metadata["status"] = phase
            _save(output / "metadata.json", metadata)
            admission.require(
                source_inventory(bundle_inventory(bundle)["files"]) == plan["source"],
                "Input/source bytes changed before phase",
            )
            if phase == "resumed":
                (output / "checkpoints/checkpoint-500").rename(output / "initial-checkpoint-500")
            remaining = plan["timeouts"]["training_timeout_seconds"] - (time.monotonic() - began)
            admission.require(remaining > 0, "Training inner budget exhausted")
            run_smoke._run_phase(command, root, environment, output / f"{phase}.log", remaining)
            metadata["checkpoint_evidence"][phase] = {
                str(step): checkpoint_evidence(output / f"checkpoints/checkpoint-{step}", step) for step in (499, 500)
            }
            if phase == "resumed":
                admission.validate_checkpoint_evidence(metadata["checkpoint_evidence"])
        admission.require(
            source_inventory(bundle_inventory(bundle)["files"]) == plan["source"],
            "Input/source bytes changed during training",
        )
        admission.require(
            training_preflight.build_checkpoint_inventory_reader()(output / "initial-checkpoint-500")
            == metadata["checkpoint_evidence"]["initial"]["500"]["inventory"],
            "Preserved initial checkpoint500 changed during resume",
        )
        metadata.update(status="complete", training_verified=True)
        _save(output / "metadata.json", metadata)
        _, receipt = admission.read_training(output, plan)
        release = output / "complete-artifacts"
        release.mkdir()
        for name in (*admission.SIDECARS, "initial.log", "resumed.log"):
            shutil.copyfile(output / name, release / name)
        if (output / "preflight-report.json").is_file():
            shutil.copyfile(output / "preflight-report.json", release / "preflight-report.json")
        shutil.copytree(output / "checkpoints/checkpoint-500", release / "checkpoint-500")
        admission.require(
            training_preflight.build_checkpoint_inventory_reader()(release / "checkpoint-500")
            == metadata["checkpoint_evidence"]["resumed"]["500"]["inventory"],
            "Released checkpoint bytes differ",
        )
        retained = _retain_proof_evidence(output, release, proof["child_runs"])
        _save(release / "native-proof-evidence-inventory.json", {"schema": 1, "files": retained})
        _save(release / "assisted-admission.json", receipt)
    except BaseException as exc:
        metadata.update(
            failed_phase=metadata["status"], status="failed", training_verified=False, error_type=type(exc).__name__
        )
        if hasattr(exc, "preflight_report"):
            metadata["preflight_failure"] = exc.preflight_report
        if hasattr(exc, "child_runs"):
            metadata["failed_alignment_child_runs"] = exc.child_runs
        failed = output / "failed-artifacts"
        failed.mkdir(exist_ok=True)
        try:
            for name in (*admission.SIDECARS, "initial.log", "resumed.log", "preflight-report.json"):
                if (output / name).is_file():
                    shutil.copyfile(output / name, failed / name)
            children = metadata.get("failed_alignment_child_runs", proof.get("child_runs", {}))
            retained = _retain_proof_evidence(output, failed, children)
            _save(failed / "native-proof-evidence-inventory.json", {"schema": 1, "files": retained})
        except (OSError, ValueError) as retention_error:
            metadata["failure_retention_error_type"] = type(retention_error).__name__
        _save(output / "metadata.json", metadata)
        _save(failed / "metadata.json", metadata)
        release = output / "complete-artifacts"
        if release.exists():
            _save(release / "metadata.json", metadata)
            (release / "assisted-admission.json").unlink(missing_ok=True)
        raise
    return metadata
