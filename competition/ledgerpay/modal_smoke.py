"""Review or submit one bounded stock-Halo smoke run on Modal."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from competition.ledgerpay.run_smoke import build_plan, bundle_inventory

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
RESOURCES = {
    "gpu": "H200",
    "cpu": (8.0, 8.0),
    "memory": (131072, 131072),
    "ephemeral_disk": 262144,
    "timeout": 1800,
    "startup_timeout": 600,
    "retries": 0,
    "max_containers": 1,
    "min_containers": 0,
    "buffer_containers": 0,
    "scaledown_window": 2,
    "single_use_containers": True,
    "include_source": False,
    "serialized": True,
}


def modal_plan(bundle: Path, run_name: str, volume: str, hf_secret: str | None = None) -> dict:
    """Validate local inputs without importing Modal, authenticating or creating account resources."""
    names = [volume] + ([hf_secret] if hf_secret is not None else [])
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", name) for name in names):
        raise ValueError("Volume and secret must be Modal resource names")
    inventory = bundle_inventory(bundle)
    build_plan(bundle, Path(tempfile.gettempdir()), run_name, Path("/workspace"))
    command = [
        "python",
        "-m",
        "competition.ledgerpay.run_smoke",
        "--bundle",
        "/inputs",
        "--scratch",
        "/tmp/ledgerpay-smoke",
        "--halo-root",
        "/workspace",
        "--run-name",
        run_name,
        "--expected-bundle-sha256",
        inventory["sha256"],
    ]
    plan = {
        "bundle": str(bundle.resolve(strict=True)),
        "bundle_inventory": inventory,
        "backend_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "image": IMAGE,
        "image_builder_version": "2025.06",
        "resources": RESOURCES,
        "run_name": run_name,
        "volume": volume,
        "volume_version": 2,
        "artifact_path": f"/artifacts/{run_name}",
        "hf_secret": hf_secret,
        "command": command,
        "environment": {"PYTHONPATH": "/inputs:/workspace", "HALO_IN_CONTAINER": "1"},
        "training_timeout_seconds": 1200,
        "minimum_free_local_disk_gib": 180,
        "minimum_free_ram_gib": 96,
        "estimated_30_minute_compute_usd": 3.194928,
        "cost_excludes": "image build, startup, container idle time, storage and network charges",
        "runtime_preflight_performed": False,
        "training_verified": False,
    }
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return plan


def _make_worker(volume):
    # Serialize this closure by value; the full checkout is never a Modal source mount.
    def worker(plan: dict) -> dict:
        scratch = Path("/tmp/ledgerpay-smoke")
        scratch.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(scratch).free < plan["minimum_free_local_disk_gib"] * 1024**3:
            raise ValueError("Insufficient free ephemeral disk")
        destination = Path(plan["artifact_path"])
        if destination.exists():
            raise ValueError("Artifact destination already exists; choose a fresh run name")
        subprocess.run(
            plan["command"],
            cwd="/workspace",
            env={**os.environ, **plan["environment"], "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
            timeout=1500,
        )
        release = scratch / plan["run_name"] / "complete-artifacts"
        metadata = json.loads((release / "metadata.json").read_text())
        if metadata.get("status") != "complete" or metadata.get("training_verified") is not True:
            raise ValueError("Only verified completed artifacts may be persisted")
        expected = {"checkpoint-2", "smoke.yaml", "train.log", "resume.log", "metadata.json"}
        if {path.name for path in release.iterdir()} != expected:
            raise ValueError("Completed artifact inventory differs from the runner contract")
        if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in release.rglob("*")):
            raise ValueError("Completed artifacts must contain only regular files and directories")
        shutil.copytree(release, destination)
        (destination / "modal-plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        volume.commit()
        return {"training_verified": True, "volume": plan["volume"], "path": f"/{plan['run_name']}"}

    return worker


def submit(plan: dict, expected_plan_sha256: str) -> dict:
    """Submit only after matching the full reviewed plan and staging its allowlisted inputs."""
    if bundle_inventory(Path(plan["bundle"])) != plan["bundle_inventory"]:
        raise ValueError("Input bundle differs from the reviewed Modal plan")
    actual = modal_plan(Path(plan["bundle"]), plan["run_name"], plan["volume"], plan["hf_secret"])
    if actual != plan or actual["sha256"] != expected_plan_sha256:
        raise ValueError("Inputs or backend differ from the reviewed Modal plan")
    if not all(os.environ.get(name) for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")):
        raise ValueError("Add MODAL_TOKEN_ID and MODAL_TOKEN_SECRET through secure environment settings")
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = plan["image_builder_version"]
    import modal  # noqa: PLC0415 — optional submission dependency; planning never imports it.

    with tempfile.TemporaryDirectory(prefix="ledgerpay-modal-inputs-") as temporary:
        staged = Path(temporary) / "inputs"
        staged.mkdir()
        for relative in plan["bundle_inventory"]["files"]:
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(plan["bundle"]) / relative, target)
        if bundle_inventory(staged) != plan["bundle_inventory"]:
            raise ValueError("Bundle changed while staging reviewed inputs")
        app = modal.App(f"ledgerpay-smoke-{plan['run_name']}")
        image = (
            modal.Image.from_registry(plan["image"], platform="linux/amd64")
            .entrypoint([])
            .env(plan["environment"])
            .add_local_dir(staged, "/inputs", copy=False)
        )
        volume = modal.Volume.from_name(plan["volume"], create_if_missing=True, version=2)
        function = app.function(
            image=image,
            volumes={"/artifacts": volume},
            secrets=(
                [modal.Secret.from_name(plan["hf_secret"], required_keys=["HF_TOKEN"])] if plan["hf_secret"] else []
            ),
            **RESOURCES,
        )(_make_worker(volume))
        with app.run():
            return function.remote(plan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--hf-secret")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--expected-plan-sha256")
    args = parser.parse_args(argv)
    try:
        plan = modal_plan(args.bundle, args.run_name, args.volume, args.hf_secret)
        if args.dry_run:
            result = {"dry_run": True, "plan": plan}
        else:
            if not args.expected_plan_sha256:
                raise ValueError("Execution requires --expected-plan-sha256 from the reviewed dry run")
            result = submit(plan, args.expected_plan_sha256)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0
    except Exception as exc:
        sys.stderr.write(f"Modal smoke failed: {type(exc).__name__}; inspect the reviewed plan and Modal logs\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
