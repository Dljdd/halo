"""Prepare or execute local K value-mask fixed96 Halo training and stock merge with full tensor audits."""

import argparse
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from prepare import ROOT, build, canonical, file_pin, physical, require, verified_paths, verify_sources


def save(path, value):
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")


def environment(paths, work):
    env = {
        key: value
        for key, value in os.environ.items()
        if not re.search(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|ACCESS_KEY|AUTH", key, re.I)
    }
    env.update(
        HF_HUB_CACHE=str(paths["base_cache"]),
        HF_DATASETS_CACHE=str(work / "dataset-cache"),
        TMPDIR=str(work / "tmp"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        PYTHONDONTWRITEBYTECODE="1",
        WANDB_DISABLED="true",
    )
    env.pop("PYTHONPATH", None)
    return env


def run_command(command, log, env, seconds):
    with log.open("xb") as stream, subprocess.Popen(
        command, env=env, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
    ) as process:
        try:
            result = process.wait(timeout=seconds)
            if result:
                raise subprocess.CalledProcessError(result, command)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def merge_commands(prepared, work):
    merged = work / "stock-merged"
    adapter = Path(prepared["paths"]["training_output"]) / "checkpoint-96"
    stock = list(prepared["stock_merge_command"])
    stock[stock.index("--output_dir") + 1] = str(merged)
    audit = [
        sys.executable,
        "-I",
        "-B",
        str(ROOT / "native/merge_arithmetic.py"),
        "--base-dir",
        prepared["base_snapshot"],
        "--adapter-dir",
        str(adapter),
        "--merged-dir",
        str(merged),
        "--base-hf-integrity",
        str(work / "base-integrity.json"),
        "--merge-provenance",
        str(work / "structural.json"),
        "--expected-checkpoint-step",
        "96",
        "--output",
        str(work / "arithmetic.json"),
        "--threads",
        "4",
        "--chunk-mib",
        "16",
        "--deadline-seconds",
        "900",
    ]
    return stock, audit


def execute(prepared, prepared_path, work, requirements, command_runner=run_command):
    paths = {key: Path(value) for key, value in prepared["paths"].items()}
    env = environment(paths, work)
    for name in ("tmp", "dataset-cache"):
        (work / name).mkdir()
    spec = {
        "schema": 1,
        "operation": "bake",
        "run_root": str(work),
        "data_root": str(paths["corpus"]),
        "base_cache": str(paths["base_cache"]),
        "e500_adapter": str(paths["e500_adapter"]),
        "data_files": prepared["data_files"],
        "source_inventory": prepared["source_inventory"],
        "input_custody_path": str(work / "current-local-custody.json"),
        "current_input_custody": prepared["current_local_custody"],
    }

    def actor(operation, seconds):
        spec["operation"] = operation
        path = work / (operation + "-spec.json")
        save(path, spec)
        command_runner(
            [
                sys.executable,
                "-B",
                str(ROOT / "native/local_actor.py"),
                "--spec",
                str(path),
                "--spec-sha256",
                file_pin(path)["sha256"],
            ],
            work / (operation + ".log"),
            dict(env, CUDA_VISIBLE_DEVICES="") if operation == "bake" else env,
            seconds,
        )

    actor("bake", 1800)
    cpu_path = work / "bake/receipt.json"
    cpu = json.loads(cpu_path.read_bytes())
    require(
        cpu["status"] == "K_LOCAL_CPU_ALL1152_NATIVE_OFFSET_MASK_ARROW_RELOAD_PASSED" and all(cpu["gates"].values()),
        "Fresh actual local all1152 CPU offset-mask gate required",
    )
    spec["cpu_receipt"] = file_pin(cpu_path)
    actor("train", 7200)
    train_result_path = work / "training-result.json"
    trained = json.loads(train_result_path.read_bytes())
    require(
        trained["status"] == "K_LOCAL_NATIVE_CHECKPOINT96_VERIFIED_NOT_QUALITY_OR_DURABILITY_PROOF"
        and trained["global_step"] == 96,
        "Actual native terminal96 result required",
    )
    checkpoint = paths["training_output"] / "checkpoint-96"
    adapter_files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        actual = file_pin(checkpoint / name)
        require(actual == trained["files"]["checkpoint-96/" + name], "Actual trained adapter inventory differs")
        adapter_files[name] = actual
    installed = importlib.util.find_spec("halo")
    require(installed is not None and installed.origin is not None, "Installed Halo package required")
    halo = Path(installed.origin).resolve(strict=True).parent
    for name, expected in {
        "adapter_merge.py": "40d0d4efd6960b8dc607a9fb9028553b1065c17eb5dab91854ffcf9ca4b95aa2",
        "adapter_stream_merge.py": "7aa610f17152d637cad846344ccb0d627eeb935cf7d136e40fa2ff49c9f3b6a7",
    }.items():
        require(file_pin(halo / "checkpoint/tools" / name)["sha256"] == expected, "Stock Halo merge source changed")
    require(shutil.disk_usage(work).free >= 128 * 1024**3, "128GiB merge scratch headroom required")
    stock, audit = merge_commands(prepared, work)
    command_runner(stock, work / "merge.log", dict(env, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4"), 2100)
    merged, base = work / "stock-merged", Path(prepared["base_snapshot"])
    base_actual = {}
    for name, expected in requirements["base_files"].items():
        actual = file_pin(base / name)
        require(actual == expected, "Original BASE changed during training/merge")
        base_actual[name] = actual
    for name, expected in requirements["original5_serving_assets"].items():
        target = merged / name
        if target.exists() or target.is_symlink():
            require(target.is_file() and not target.is_symlink(), "Physical original serving asset required")
            target.unlink()
        shutil.copyfile(base / name, target)
        require(file_pin(target) == expected, "Original serving asset copy differs")
    # These leaves are stdlib-only; source identity was verified before training.
    sys.path.insert(0, str(ROOT / "native"))
    from merge_report import validate_arithmetic_report  # noqa: PLC0415
    from structural import build_merged_reader  # noqa: PLC0415

    structure = build_merged_reader()(merged, base / "model.safetensors.index.json")
    require(structure["tensor_count"] == 1013, "Complete1013 tensor structure required")
    integrity = {
        "model": requirements["model"],
        "revision": requirements["revision"],
        "all_served_inventory_files_independently_matched": True,
        "checks": {
            name: {
                "recorded_bytes": row["bytes"],
                "recorded_sha256": row["sha256"],
                "sha256_matches": True,
                "size_matches": True,
            }
            for name, row in base_actual.items()
        },
    }
    structural = {
        "status": "structural_snapshot",
        "purpose": "pre_arithmetic_structural_snapshot",
        "arithmetic_verified": False,
        "plan": {
            "model": requirements["model"],
            "revision": requirements["revision"],
            "arithmetic_audit": {"required": True},
            "checkpoint_inventory": {"files": adapter_files},
        },
        "source_checkpoint": {"passed": True, "global_step": 96},
        "merged": structure,
    }
    save(work / "base-integrity.json", integrity)
    save(work / "structural.json", structural)
    command_runner(audit, work / "arithmetic.log", dict(env, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4"), 930)
    report = validate_arithmetic_report(
        json.loads((work / "arithmetic.json").read_bytes()),
        model=requirements["model"],
        revision=requirements["revision"],
        checkpoint_step=96,
        base_receipt_sha256=file_pin(work / "base-integrity.json")["sha256"],
        structural_snapshot_sha256=file_pin(work / "structural.json")["sha256"],
    )
    destination = paths["merge_output"]
    require(not destination.exists() and not destination.is_symlink(), "Fresh final serving output required")
    shutil.copytree(merged, destination, symlinks=False)
    for name, expected in structure["files"].items():
        require(file_pin(destination / name) == expected, "Merged serving copy differs")
    processor = destination / "processor_config.json"
    require(not processor.is_symlink(), "Physical pinned processor required")
    if not processor.exists():
        shutil.copyfile(ROOT / "native/assets/processor_config.json", processor)
    require(file_pin(processor) == requirements["processor"], "Pinned combined processor differs")
    proofs = destination / "proofs"
    proofs.mkdir()
    for name in ("structural.json", "base-integrity.json", "arithmetic.json", "current-local-custody.json"):
        shutil.copyfile(work / name, proofs / name)
    shutil.copyfile(cpu_path, proofs / "current-local-cpu.json")
    result = {
        "schema": 1,
        "status": "K_CURRENT_LOCAL_TRAIN96_STOCK_MERGE_ARITHMETIC_COMPLETE",
        "checkpoint": file_pin(train_result_path),
        "current_local_cpu": file_pin(cpu_path),
        "current_source_allowlist": prepared["current_source_allowlist"],
        "model": requirements["model"],
        "revision": requirements["revision"],
        "checkpoint_step": 96,
        "adapted_projections": report["adapted_projection_count"],
        "tensor_count": report["tensor_count"],
        "original5_serving_assets": requirements["original5_serving_assets"],
        "supplemental_processor": requirements["processor"],
        "files": {p.relative_to(destination).as_posix(): file_pin(p) for p in destination.rglob("*") if p.is_file()},
        "historical_candidate_or_native_receipt_modified": False,
        "numerical_forward_equivalence_claimed": False,
        "quality_claimed": False,
        "public_release_submission_authorized": False,
    }
    save(work / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-local-inputs", action="store_true", required=True)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--paths-sha256", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    source_pin = verify_sources()
    work = physical(str(args.work_dir))
    require(not work.exists() and not work.is_symlink(), "Fresh outside-checkout work directory required")
    requirements = json.loads((ROOT / "input-requirements.json").read_bytes())
    paths = verified_paths(physical(str(args.paths)), args.paths_sha256)
    for path in paths.values():
        require(
            not work.is_relative_to(path) and not path.is_relative_to(work),
            "Work and all inputs/outputs must be disjoint",
        )
    prepared = build(paths, work, requirements)
    work.mkdir(mode=0o700)
    custody = {
        "schema": 1,
        "status": "K_CURRENT_LOCAL_INPUT_BYTES_VERIFIED_NOT_NATIVE_OR_CLOUD_PROOF",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "local_paths": prepared["paths"],
        "paths_map": file_pin(args.paths),
        "source_allowlist": source_pin,
        "fixed_requirements": file_pin(ROOT / "input-requirements.json"),
        "historical_cloud_or_native_receipt_authority_claimed": False,
        "all_declared_local_input_hashes_matched": True,
        "native_or_model_execution_performed": False,
    }
    save(work / "current-local-custody.json", custody)
    prepared.update(
        current_source_allowlist=source_pin, current_local_custody=file_pin(work / "current-local-custody.json")
    )
    prepared_path = work / "prepared.json"
    save(prepared_path, prepared)
    if not args.execute:
        sys.stdout.write(
            json.dumps(
                {
                    "status": "LOCAL_PIPELINE_PREPARED_NO_EXECUTION",
                    "work": str(work),
                    "prepared": file_pin(prepared_path),
                    "native_or_model_execution": False,
                }
            )
            + "\n"
        )
        return
    result = execute(prepared, prepared_path, work, requirements)
    sys.stdout.write(
        json.dumps(
            {
                "status": result["status"],
                "result": str(work / "result.json"),
                "quality_claimed": False,
                "publication_authorized": False,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
