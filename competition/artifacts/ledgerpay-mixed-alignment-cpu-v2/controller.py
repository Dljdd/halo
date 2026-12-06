"""Prepare the two-config native mask proof; only an exact reviewed plan can be submitted."""

# ruff: noqa: PLC0415, T201 - CLI status output and source-free remote imports.

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
WORKSPACE = "dylanmoraes1502"
RESOURCES = {
    "cpu": (4.0, 4.0),
    "memory": (16384, 16384),
    "gpu": None,
    "timeout": 600,
    "startup_timeout": 300,
    "retries": 0,
    "max_containers": 1,
    "min_containers": 0,
    "buffer_containers": 0,
    "scaledown_window": 2,
    "single_use_containers": True,
    "include_source": False,
    "serialized": True,
    "block_network": True,
}
BASE = Path("/local")


def make_worker():
    def alignment_collator_proof(plan):
        import hashlib
        import json
        import os
        import signal
        import subprocess
        import time
        from contextlib import suppress
        from datetime import UTC, datetime, timedelta
        from pathlib import Path

        started = time.monotonic()
        actual = {}
        for root, prefix in ((Path("/proof"), ""), (Path("/inputs"), "bundle/")):
            for path in root.rglob("*"):
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError("Unsafe staged proof input")
                if path.is_file():
                    actual[prefix + str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != plan["input_inventory"]:
            return {"status": "input_hash_failed", "gpu_used": False}
        now = datetime.now(UTC)
        if (
            not timedelta(0)
            <= now - datetime.fromisoformat(plan["billing_evidence_verified_at_utc"])
            <= timedelta(hours=1)
        ):
            raise ValueError("Proof billing evidence became stale")
        env = {
            name: value
            for name, value in os.environ.items()
            if not any(
                part in name.upper()
                for part in ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "CREDIT_CODE", "CREDENTIAL")
            )
        }
        env.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH="/inputs:/workspace",
            PYTHONDONTWRITEBYTECODE="1",
            HF_HOME="/tmp/mixed-alignment-proof-cache/hf",
            HF_DATASETS_CACHE="/tmp/mixed-alignment-proof-cache/datasets",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",
        )
        proofs, attempts = {}, {}
        for steps in (100, 500):
            report_path = Path(f"/tmp/ledgerpay-mixed-alignment-cpu-v2-{steps}-proof.json")
            command = [
                "python",
                "/proof/ledgerpay-mixed-alignment-cpu-v2-check.py",
                "--steps",
                str(steps),
                "--output",
                str(report_path),
            ]
            child_started = time.monotonic()
            process = subprocess.Popen(
                command,
                cwd="/workspace",
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = process.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                timed_out = True
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                stdout, stderr = process.communicate(timeout=10)
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            try:
                report = json.loads(report_path.read_text()) if report_path.is_file() else None
            except (OSError, ValueError) as exc:
                report = {"passed": False, "error_type": type(exc).__name__}
            if report is not None:
                proofs[str(steps)] = report
            passed = (
                not timed_out
                and process.returncode == 0
                and isinstance(report, dict)
                and report.get("passed") is True
                and report.get("source_cases") == 1079
                and report.get("decision_rows") == 2518
                and report.get("split_case_counts") == {"train": 863, "test": 216}
                and report.get("split_row_counts") == {"train": 2011, "test": 507}
                and report.get("gpu_config_sha256") == plan["effective_configs"][str(steps)]["gpu_config_sha256"]
                and report.get("production_batch", {}).get("batch_size") == 1
                and report.get("padding_batch", {}).get("batch_size") == 4
                and all(
                    report.get(name, {}).get("decision_rows") == 2518
                    and report.get(name, {}).get("passed") is True
                    and report.get(name, {}).get("ownership_mismatches") == 0
                    for name in ("production_batch", "padding_batch")
                )
                and report.get("production_and_training_prefix_byte_and_token_equal") is True
                and report.get("historical_turns_unchanged") is True
                and report.get("native_include_marker") is True
                and report.get("gpu_used") is False
                and report.get("weights_loaded") is False
                and report.get("model_quality_validated") is False
            )
            attempts[str(steps)] = {
                "passed": passed,
                "timed_out": timed_out,
                "returncode": process.returncode,
                "elapsed_seconds": round(time.monotonic() - child_started, 3),
                "stdout_tail": stdout[-4000:],
                "stderr_tail": stderr[-8000:],
            }
        return {
            "status": "passed" if all(row["passed"] for row in attempts.values()) and len(attempts) == 2 else "failed",
            "attempts": attempts,
            "proofs": proofs,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "gpu_used": False,
            "weights_loaded": False,
            "model_quality_validated": False,
        }

    return alignment_collator_proof


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--billing-evidence", type=Path, required=True)
    args = parser.parse_args()
    from competition.ledgerpay.modal_smoke import billing_evidence
    from modal._serialization import deserialize, serialize

    record = billing_evidence(args.billing_evidence, WORKSPACE)
    worker = make_worker()
    serialized = serialize(worker)
    restored = deserialize(serialized, None)
    if not callable(restored) or restored.__code__.co_name != worker.__code__.co_name:
        raise ValueError("Worker serialization roundtrip failed")
    bundle = BASE / "ledgerpay-mixed-training-1079-aligned-v2"
    sources = {
        "ledgerpay-mixed-alignment-cpu-v2-check.py": BASE / "ledgerpay-mixed-alignment-cpu-v2-check.py",
        "config.json": BASE / "ledgerpay-gemma-config.json",
        **{
            f"tokenizer/{name}": BASE / "ledgerpay-original-tokenizer-assets" / name
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        },
        **{
            f"effective-config-{steps}.json": BASE
            / "ledgerpay-mixed-alignment-cpu-v2-configs"
            / f"effective-config-{steps}.json"
            for steps in (100, 500)
        },
        **{"bundle/" + str(path.relative_to(bundle)): path for path in bundle.rglob("*") if path.is_file()},
    }
    if any(path.is_symlink() or not path.is_file() for path in sources.values()):
        raise ValueError("Input source is missing or is a symlink")
    inventory = {name: sha(path) for name, path in sources.items()}
    bindings = json.loads((BASE / "ledgerpay-mixed-alignment-cpu-v2-configs/config-bindings.json").read_text())
    if {name.removeprefix("bundle/") for name in inventory if name.startswith("bundle/")} != set(
        bindings["inventory"]["files"]
    ):
        raise ValueError("Frozen bundle file inventory changed")
    if any(path.is_symlink() for path in bundle.rglob("*")):
        raise ValueError("Frozen bundle contains a symlink")
    for name, expected in bindings["tokenizer_files"].items():
        if inventory["tokenizer/" + name] != expected:
            raise ValueError("Pristine tokenizer source bytes changed")
    if inventory["config.json"] != "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3":
        raise ValueError("Pinned public model config bytes changed")
    for name, expected in bindings["inventory"]["files"].items():
        if inventory["bundle/" + name] != expected["sha256"]:
            raise ValueError("Frozen bundle source identity changed")
    plan = {
        "scope": "stock_halo_two_config_mixed_train_native_mask_proof",
        "source_root_commit": "5ecb3c4b22845e8d4e8a2281eb2dd547ed6d3a67",
        "workspace": WORKSPACE,
        "image": IMAGE,
        "builder_version": "2025.06",
        "resources": RESOURCES,
        "serialized_by_value": True,
        "worker_pickle_bytes": len(serialized),
        "worker_pickle_sha256": hashlib.sha256(serialized).hexdigest(),
        "input_inventory": inventory,
        "input_file_count": len(inventory),
        "input_bytes": sum(path.stat().st_size for path in sources.values()),
        "launcher_sha256": sha(Path(__file__)),
        "billing_evidence_file": str(args.billing_evidence),
        "billing_evidence_sha256": sha(args.billing_evidence),
        "billing_evidence_verified_at_utc": record["verified_at_utc"],
        "bundle_inventory_sha256": bindings["inventory"]["sha256"],
        "source_sha256": bindings["source_sha256"],
        "effective_configs": bindings["effective_configs"],
        "production_build_plan_inputs": {
            "bundle": "/inputs",
            "scratch": "/tmp/ledgerpay-smoke",
            "halo_root": "/workspace",
        },
        "secrets": [],
        "gpu_used": False,
        "creates_volumes_or_buckets": False,
        "heldout_benchmark_input": False,
        "original_training_bundle_modified": False,
        "proof_config_overrides": {},
        "native_proof_cpu_override": {"use_cpu": True},
        "expected_original_cases": 1079,
        "expected_decision_rows_per_config": 2518,
        "expected_split_cases": {"train": 863, "test": 216},
        "expected_split_rows": {"train": 2011, "test": 507},
        "child_timeout_seconds": 180,
        "native_verifier_timeout_seconds": 180,
        "number_of_config_attempts": 2,
        "estimated_worker_compute_usd": 0.052752,
        "estimated_maximum_startup_compute_usd": 0.026376,
        "estimate_is_not_actual_billing": True,
    }
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (BASE / "ledgerpay-mixed-alignment-cpu-v2-plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    (BASE / "ledgerpay-mixed-alignment-cpu-v2-source-inventory.json").write_text(
        json.dumps(
            {
                name: {"source_path": str(path), "bytes": path.stat().st_size, "sha256": inventory[name]}
                for name, path in sources.items()
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    (BASE / "ledgerpay-mixed-alignment-cpu-v2-worker.pickle").write_bytes(serialized)
    if not args.submit:
        print(
            json.dumps(
                {
                    "prepared_only": True,
                    "sha256": plan["sha256"],
                    "files": len(inventory),
                    "input_bytes": plan["input_bytes"],
                    "pickle_bytes": len(serialized),
                }
            )
        )
        return
    if args.expected_plan_sha256 != plan["sha256"]:
        raise ValueError("Submission requires the exact reviewed plan SHA256")
    import modal

    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != WORKSPACE:
        raise ValueError("Authenticated Modal workspace differs from reviewed account")
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    output = {
        "plan": plan,
        "status": "not_started",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "gpu_used": False,
    }
    output_path = BASE / "ledgerpay-mixed-alignment-cpu-v2-result.json"
    with tempfile.TemporaryDirectory(prefix="mixed-alignment-cpu-") as temporary:
        stage = Path(temporary)
        proof = stage / "proof"
        inputs = stage / "inputs"
        for name, source in sources.items():
            target = (inputs / name.removeprefix("bundle/")) if name.startswith("bundle/") else proof / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o444)
        actual = {
            prefix + str(path.relative_to(root)): sha(path)
            for root, prefix in ((proof, ""), (inputs, "bundle/"))
            for path in root.rglob("*")
            if path.is_file()
        }
        if actual != inventory:
            raise ValueError("Staged input inventory changed")
        for directory in sorted((path for path in stage.rglob("*") if path.is_dir()), reverse=True):
            directory.chmod(0o555)
        stage.chmod(0o555)
        app = modal.App("ledgerpay-mixed-alignment-cpu-v2-proof")
        image = (
            modal.Image.from_registry(IMAGE, platform="linux/amd64")
            .entrypoint([])
            .env(
                {
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONPATH": "/inputs:/workspace",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "OMP_NUM_THREADS": "2",
                }
            )
            .add_local_dir(proof, "/proof", copy=False)
            .add_local_dir(inputs, "/inputs", copy=False)
        )
        function = app.function(image=image, secrets=[], **RESOURCES)(worker)
        if (
            billing_evidence(args.billing_evidence, WORKSPACE) != record
            or sha(args.billing_evidence) != plan["billing_evidence_sha256"]
        ):
            raise ValueError("Billing evidence changed before launch")
        try:
            with app.run():
                output.update(status="running", modal_app_id=app.app_id)
                output_path.write_text(json.dumps(output, indent=2) + "\n")
                print(json.dumps({"status": "running", "modal_app_id": app.app_id, "gpu": None}), flush=True)
                output.update(function.remote(plan))
        except Exception as exc:
            output.update(
                status="platform_or_transport_failed", error_type=type(exc).__name__, modal_app_id=app.app_id
            )
            raise
        finally:
            output["finished_at_utc"] = datetime.now(UTC).isoformat()
            output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": output["status"], "output": str(output_path)}))


if __name__ == "__main__":
    main()
