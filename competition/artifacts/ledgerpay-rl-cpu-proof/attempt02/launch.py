"""Prepare one bounded CPU proof; submission needs a reviewed plan hash."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
WORKSPACE = "dylanmoraes1502"
RESOURCES = dict(
    cpu=(2.0, 2.0),
    memory=(8192, 8192),
    gpu=None,
    timeout=300,
    startup_timeout=300,
    retries=0,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
    include_source=False,
    serialized=True,
)


def make_worker():
    def rl_collator_proof(plan):
        import hashlib
        import json
        import os
        from pathlib import Path
        import subprocess
        import time

        started = time.monotonic()
        root = Path("/proof")
        actual = {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*")
            if path.is_file()
        }
        if actual != plan["input_inventory"]:
            return {"status": "input_hash_failed", "gpu_used": False}
        env = {
            name: value
            for name, value in os.environ.items()
            if not any(
                part in name.upper()
                for part in ("TOKEN", "SECRET", "PASSWORD", "API_KEY")
            )
        }
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": "/workspace",
                "HF_HOME": "/tmp/rl-proof-cache/hf",
                "HF_DATASETS_CACHE": "/tmp/rl-proof-cache/datasets",
                "TOKENIZERS_PARALLELISM": "false",
                "OMP_NUM_THREADS": "2",
            }
        )
        command = [
            "python",
            "/proof/ledgerpay-actual-rl-collator-check-attempt02.py",
            "--data",
            "/proof/offline-grpo.jsonl",
            "--tokenizer",
            "/proof/tokenizer",
            "--model-config",
            "/proof/config.json",
            "--recipe",
            "/proof/gemma-smoke.yaml",
            "--output",
            "/tmp/rl-collator-proof.json",
        ]
        try:
            completed = subprocess.run(
                command,
                cwd="/workspace",
                env=env,
                capture_output=True,
                text=True,
                timeout=260,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "status": "proof_timeout",
                "gpu_used": False,
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
        report_path = Path("/tmp/rl-collator-proof.json")
        report = json.loads(report_path.read_text()) if report_path.is_file() else None
        # No user/provider secrets are passed to this function or its child. The mounted assets are
        # the synthetic training groups, public model/tokenizer metadata and the reviewed proof source.
        return {
            "status": "passed"
            if completed.returncode == 0 and report and report["passed"]
            else "failed",
            "returncode": completed.returncode,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "stdout_tail": completed.stdout[-4000:],
            "stderr_tail": completed.stderr[-8000:],
            "proof": report,
            "gpu_used": False,
        }

    return rl_collator_proof


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--billing-evidence", type=Path, required=True)
    args = parser.parse_args()
    from competition.ledgerpay.modal_smoke import billing_evidence

    record = billing_evidence(args.billing_evidence, WORKSPACE)
    from modal._serialization import deserialize, serialize

    worker = make_worker()
    serialized = serialize(worker)
    restored = deserialize(serialized, None)
    if not callable(restored) or restored.__code__.co_name != worker.__code__.co_name:
        raise ValueError("Worker serialization roundtrip failed")
    base = Path("/local")
    tokenizer = (
        base / "ledgerpay-smoke-02-artifacts/ledgerpay-gemma-smoke-02/checkpoint-2"
    )
    sources = {
        "ledgerpay-actual-rl-collator-check-attempt02.py": base
        / "ledgerpay-actual-rl-collator-check-attempt02.py",
        "offline-grpo.jsonl": base
        / "ledgerpay-submission-artifacts/rollouts-training/offline-grpo.jsonl",
        "config.json": base / "ledgerpay-gemma-config.json",
        "gemma-smoke.yaml": base / "ledgerpay-actual-rl-collator-recipe-attempt02.yaml",
        **{
            "tokenizer/" + name: tokenizer / name
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
        },
    }
    if any(path.is_symlink() or not path.is_file() for path in sources.values()):
        raise ValueError("Input source is missing or is a symlink")
    inventory = {name: sha(path) for name, path in sources.items()}
    plan = {
        "scope": "stock_halo_cpu_rl_preparation_no_model_or_trainer",
        "attempt": 2,
        "cpu_proof_only_override": {"use_cpu": True},
        "original_training_recipe_modified": False,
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
        "secrets": [],
        "gpu_used": False,
        "estimated_compute_usd": 0.02,
        "estimate_is_not_actual_billing": True,
        "creates_volumes_or_buckets": False,
        "heldout_benchmark_input": False,
        "expected_groups": 36,
        "expected_candidates": 108,
        "expected_informative_train_validation": [11, 1],
    }
    plan["sha256"] = hashlib.sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (base / "ledgerpay-actual-rl-collator-preflight-attempt02.json").write_text(
        json.dumps(plan, indent=2) + "\n"
    )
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
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "billing_evidence_verified_at_utc": record["verified_at_utc"],
        "gpu_used": False,
    }
    output_path = base / "ledgerpay-actual-rl-collator-result-attempt02.json"
    with tempfile.TemporaryDirectory(prefix="rl-collator-proof-") as temporary:
        stage = Path(temporary) / "proof"
        for name, source in sources.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o444)
        actual = {
            str(path.relative_to(stage)): sha(path)
            for path in stage.rglob("*")
            if path.is_file()
        }
        if actual != inventory:
            raise ValueError("Staged input inventory changed")
        for directory in sorted(
            (path for path in stage.rglob("*") if path.is_dir()), reverse=True
        ):
            directory.chmod(0o555)
        stage.chmod(0o555)
        app = modal.App("ledgerpay-actual-rl-collator-cpu-proof")
        image = (
            modal.Image.from_registry(IMAGE, platform="linux/amd64")
            .entrypoint([])
            .env(
                {
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                    "PYTHONPATH": "/workspace",
                    "OMP_NUM_THREADS": "2",
                }
            )
            .add_local_dir(stage, "/proof", copy=False)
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
                print(
                    json.dumps(
                        {"status": "running", "modal_app_id": app.app_id, "gpu": None}
                    ),
                    flush=True,
                )
                output.update(function.remote(plan))
        except Exception as exc:
            output.update(
                status="platform_or_transport_failed",
                error_type=type(exc).__name__,
                modal_app_id=app.app_id,
            )
            raise
        finally:
            output["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": output["status"], "output": str(output_path)}))


if __name__ == "__main__":
    main()
