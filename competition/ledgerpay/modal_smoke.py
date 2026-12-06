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
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path

from competition.ledgerpay.modal_billing import METHOD, PROVENANCE_KEYS, SCOPE, validate_mixed_evidence
from competition.ledgerpay.run_smoke import ALIGNED_TRAINING_STEPS, TRAINING_METHODS, build_plan, bundle_inventory
from competition.ledgerpay.training_preflight import (
    ALIGNED_EXPORT_STEPS,
    build_checkpoint_inventory_reader,
    training_timeouts,
)

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
RESOURCE_PARAMETERS = (
    ("gpu", "H200"),
    ("cpu", (8.0, 8.0)),
    ("memory", (131072, 131072)),
    ("ephemeral_disk", 524288),
    ("timeout", training_timeouts(2)["worker_timeout_seconds"]),
    ("startup_timeout", training_timeouts(2)["startup_timeout_seconds"]),
    ("retries", 0),
    ("max_containers", 1),
    ("min_containers", 0),
    ("buffer_containers", 0),
    ("scaledown_window", 2),
    ("single_use_containers", True),
    ("include_source", False),
    ("serialized", True),
)


BILLING_KEYS = frozenset(
    {
        "schema",
        "verification_method",
        "workspace",
        "verified_at_utc",
        "token_workspace_verified",
        "compute_credit_active",
        "compute_credit_applicable",
        "applicable_compute_credit_remaining_usd",
        "applicable_compute_credit_expires_at_utc",
        "net_spend_limit_usd",
        "net_spend_limit_explicitly_set",
        "usage_limit_usd",
        "cycle_usage_usd",
        "free_volume_storage_headroom_gib",
        "storage_overage_usd",
        "artifact_cleanup_planned_within_hours",
    }
)


def build_failure_writer(diagnostic_files: tuple[str, ...] = ("train.log", "resume.log")):
    """Build a by-value diagnostics callback without capturing credential values."""
    if (
        not isinstance(diagnostic_files, tuple)
        or not 1 <= len(diagnostic_files) <= 8
        or any(
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", name)
            or any(part.startswith(".") for part in name.split("/"))
            for name in diagnostic_files
        )
        or len({Path(name).name for name in diagnostic_files}) != len(diagnostic_files)
        or any(Path(name).name == "metadata.json" for name in diagnostic_files)
    ):
        raise ValueError("Diagnostics require one to eight safe relative paths with unique non-metadata basenames")
    tail_bytes = min(384 * 1024, 768 * 1024 // len(diagnostic_files))

    def persist_failure(run: Path, destination: Path, volume, exception: Exception) -> None:
        """Persist only sanitized metadata and bounded log tails, then preserve the caller's failure."""
        if run.is_symlink():
            raise ValueError("Failure diagnostics cannot read a symlinked run directory")
        canonical_run = run.resolve()

        def regular_file(name):
            path = run
            for part in Path(name).parts:
                path = path / part
                if path.is_symlink():
                    return None
            return path if path.is_file() and path.resolve().is_relative_to(canonical_run) else None

        secrets = tuple(
            value
            for name in (
                "HF_TOKEN",
                "HUGGING_FACE_HUB_TOKEN",
                "MODAL_TOKEN_ID",
                "MODAL_TOKEN_SECRET",
                "OPENROUTER_API_KEY",
                "WHITECIRCLE_API_KEY",
                "OPENAI_API_KEY",
            )
            if (value := os.environ.get(name))
        )

        def redact(text):
            for secret in sorted(secrets, key=len, reverse=True):
                text = text.replace(secret, "[REDACTED]")
            text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
            text = re.sub(r"\x1b\][^\x07]*(?:\x07|\x1b\\)", "", text)
            text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
            for secret in sorted(secrets, key=len, reverse=True):
                text = text.replace(secret, "[REDACTED]")
            text = re.sub(r"(?i)\bBearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", text)
            text = re.sub(r"(?i)(https?://[^\s\"'<>?]+)\?[^\s\"'<>]*", r"\1?[REDACTED]", text)
            return re.sub(r"(?i)(https?://)[^/\s]+@", r"\1[REDACTED]@", text)

        metadata = {"status": "failed", "training_verified": False, "worker_error_type": type(exception).__name__}
        source = regular_file("metadata.json")
        if source is not None and source.stat().st_size <= 65536:
            try:
                raw = json.loads(source.read_text())
                if isinstance(raw, dict):
                    metadata["runner"] = {
                        key: redact(value[:256])
                        for key, value in raw.items()
                        if key in ("status", "error_type", "started_at", "finished_at") and isinstance(value, str)
                    }
                    metadata["preflight"] = (
                        {
                            key: {"passed": value.get("passed")}
                            for key, value in raw.get("preflight", {}).items()
                            if key in ("cuda", "capacity", "model_access", "dataset")
                            and isinstance(value, dict)
                            and type(value.get("passed")) is bool
                        }
                        if isinstance(raw.get("preflight"), dict)
                        else {}
                    )
            except (OSError, ValueError):
                metadata["runner_metadata_unreadable"] = True
        files = {"metadata.json": redact(json.dumps(metadata, indent=2, sort_keys=True)) + "\n"}
        for relative in diagnostic_files:
            path = regular_file(relative)
            if path is None:
                continue
            with path.open("rb") as stream:
                offset = max(0, path.stat().st_size - tail_bytes)
                stream.seek(offset)
                data = stream.read(tail_bytes)
            if offset:
                data = data.split(b"\n", 1)[1] if b"\n" in data else b""
            name = path.name
            files[name] = (
                redact(data.decode("utf-8", errors="replace")).encode()[-tail_bytes:].decode("utf-8", errors="ignore")
            )
            sys.stderr.write(f"Sanitized {name} tail:\n{files[name][-8192:]}\n")
        failure = destination.with_name(destination.name + "-failure-artifacts")
        failure.mkdir(parents=True)
        for name, contents in files.items():
            (failure / name).write_text(contents)
        if sum(path.stat().st_size for path in failure.iterdir()) > 1024**2:
            raise ValueError("Failure diagnostics exceed 1 MiB")
        volume.commit()

    return persist_failure


def _utc_timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Billing timestamps must be verified ISO 8601 UTC strings")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("Billing timestamps must explicitly use UTC")
    return parsed


def billing_evidence(path: Path, workspace: str | None, now: datetime | None = None) -> dict:
    """Validate documented manual or mixed evidence without making an API-limit verification claim."""
    if not path.is_file() or path.stat().st_size > 16384:
        raise ValueError("Billing evidence must be a JSON file of at most 16 KiB")
    record = json.loads(path.read_text())
    if not isinstance(record, dict) or set(record) not in (BILLING_KEYS, BILLING_KEYS | PROVENANCE_KEYS):
        raise ValueError("Billing evidence must contain exactly the documented fields")
    if type(record["schema"]) is not int or record["schema"] not in (1, 2):
        raise ValueError("Unsupported billing evidence schema")
    mixed = record["schema"] == 2 and record["verification_method"] == METHOD
    if not (
        (
            record["schema"] == 1
            and record["verification_method"] == "manual_modal_usage_and_billing"
            and set(record) == BILLING_KEYS
        )
        or (mixed and set(record) == BILLING_KEYS | PROVENANCE_KEYS)
    ):
        raise ValueError("Billing verification must identify its documented schema and source")
    if not workspace or record["workspace"] != workspace or not re.fullmatch(r"[\w.-]{1,64}", workspace, re.ASCII):
        raise ValueError("Billing workspace must match the explicitly reviewed token workspace")
    for key in (
        "token_workspace_verified",
        "compute_credit_active",
        "compute_credit_applicable",
        "net_spend_limit_explicitly_set",
    ):
        if record[key] is not True:
            raise ValueError("Token workspace, applicable active credits and explicit spend limit must be verified")
    numeric = (
        "applicable_compute_credit_remaining_usd",
        "net_spend_limit_usd",
        "usage_limit_usd",
        "cycle_usage_usd",
        "free_volume_storage_headroom_gib",
        "storage_overage_usd",
        "artifact_cleanup_planned_within_hours",
    )
    if any(type(record[key]) not in (int, float) or not isfinite(record[key]) or record[key] < 0 for key in numeric):
        raise ValueError("Billing amounts must be finite nonnegative numbers")
    credit, usage = record["applicable_compute_credit_remaining_usd"], record["usage_limit_usd"]
    if record["net_spend_limit_usd"] != 0 or record["storage_overage_usd"] != 0:
        raise ValueError("Credits-only execution requires explicit zero net spend and no storage overage")
    if credit < 10 or (not mixed and usage > credit) or usage - record["cycle_usage_usd"] < 10:
        raise ValueError("Applicable credits and remaining usage allowance must cover the $10 smoke reserve")
    if record["free_volume_storage_headroom_gib"] < 2 or not 0 < record["artifact_cleanup_planned_within_hours"] <= 24:
        raise ValueError("Verify 2 GiB free storage headroom and plan artifact cleanup within 24 hours")
    now = now or datetime.now(UTC)
    age = now - _utc_timestamp(record["verified_at_utc"])
    if age < timedelta(0) or age > timedelta(hours=1):
        raise ValueError("Billing evidence must be no more than one hour old and not from the future")
    expiry = record["applicable_compute_credit_expires_at_utc"]
    if expiry is not None and _utc_timestamp(expiry) <= now + timedelta(seconds=2400):
        raise ValueError("Applicable credits must remain active beyond the planned startup and execution window")
    if mixed:
        if path.is_symlink():
            raise ValueError("Mixed billing evidence must be a regular file")
        validate_mixed_evidence(record, path, workspace)
    return record


def modal_plan(
    bundle: Path,
    run_name: str,
    volume: str,
    hf_secret: str | None = None,
    billing_file: Path | None = None,
    workspace: str | None = None,
    *,
    steps: int = 2,
    method: str = "sft",
) -> dict:
    """Validate local inputs without importing Modal, authenticating or creating account resources."""
    names = [volume] + ([hf_secret] if hf_secret is not None else [])
    if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", name) for name in names):
        raise ValueError("Volume and secret must be Modal resource names")
    inventory = bundle_inventory(bundle, method)
    build_plan(bundle, Path(tempfile.gettempdir()), run_name, Path("/workspace"), steps=steps, method=method)
    record = billing_evidence(billing_file, workspace) if billing_file is not None else None
    timeouts = training_timeouts(steps, method=method)
    resources = dict(RESOURCE_PARAMETERS)
    resources.update(timeout=timeouts["worker_timeout_seconds"], startup_timeout=timeouts["startup_timeout_seconds"])
    reserve = 20 if steps == 500 else 10
    if record is not None:
        if (
            record["applicable_compute_credit_remaining_usd"] < reserve
            or record["usage_limit_usd"] - record["cycle_usage_usd"] < reserve
        ):
            raise ValueError("Applicable credits and usage allowance must cover the reviewed training reserve")
        expiry = record["applicable_compute_credit_expires_at_utc"]
        window = timeouts["worker_timeout_seconds"] + timeouts["startup_timeout_seconds"]
        if expiry is not None and _utc_timestamp(expiry) <= datetime.now(UTC) + timedelta(seconds=window):
            raise ValueError("Applicable credits must outlast the full reviewed startup and training window")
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
    if steps != 2:
        command.extend(["--steps", str(steps)])
    if method != "sft":
        command.extend(["--method", method])
    plan = {
        "bundle": str(bundle.resolve(strict=True)),
        "bundle_inventory": inventory,
        "backend_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "image": IMAGE,
        "image_builder_version": "2025.06",
        "resources": resources,
        "workspace": workspace,
        "billing_evidence_file": str(billing_file.resolve(strict=True)) if billing_file is not None else None,
        "billing_evidence": record,
        "credit_expiry_status": (
            "unverified"
            if record is None
            else "unknown"
            if record["applicable_compute_credit_expires_at_utc"] is None
            else "known"
        ),
        "credits_only_ready": record is not None,
        "billing_verification_scope": SCOPE
        if record and record["schema"] == 2
        else "manual participant record; provider billing and identity not API-verified",
        "smoke_credit_reserve_usd": reserve,
        "max_durable_artifact_bytes": 2 * 1024**3,
        "resume_failure_recovery": method == "sft-aligned" and steps in ALIGNED_EXPORT_STEPS,
        "run_name": run_name,
        "steps": steps,
        "method": method,
        "volume": volume,
        "volume_version": 2,
        "artifact_path": f"/artifacts/{run_name}",
        "hf_secret": hf_secret,
        "command": command,
        "environment": {"PYTHONPATH": "/inputs:/workspace", "HALO_IN_CONTAINER": "1"},
        "training_timeout_seconds": timeouts["training_timeout_seconds"],
        "subprocess_timeout_seconds": timeouts["subprocess_timeout_seconds"],
        "minimum_free_local_disk_gib": 180,
        "minimum_free_ram_gib": 96,
        "estimated_30_minute_compute_usd": 3.194928,
        "cost_excludes": "image build, startup, container idle time, storage and network charges",
        "runtime_preflight_performed": False,
        "training_verified": False,
    }
    if record and record["schema"] == 2:
        plan["billing_provenance_source_sha256"] = hashlib.sha256(
            Path(__file__).with_name("modal_billing.py").read_bytes()
        ).hexdigest()
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return plan


def build_recovery_writer():
    """Return a by-value private recovery copier, independent of a source-package install."""
    checkpoint_reader = build_checkpoint_inventory_reader()
    allowed_steps = ALIGNED_EXPORT_STEPS

    def persist(run: Path, destination: Path, volume, plan: dict) -> None:
        release = run / "recovery-artifacts"
        if not release.exists():
            return
        if run.is_symlink() or release.is_symlink() or release.resolve() != release or not release.is_dir():
            raise ValueError("Recovery artifacts must be a regular canonical directory")
        sidecars = {"metadata.json", "smoke.yaml", "alignment-proof.json", "alignment-manifest.json"}
        inventory_path = release / "recovery-inventory.json"
        if inventory_path.is_symlink() or not inventory_path.is_file() or inventory_path.stat().st_size > 4 * 1024**2:
            raise ValueError("Recovery inventory must be a bounded regular file")
        inventory = json.loads(inventory_path.read_text())
        if (
            not isinstance(inventory, dict)
            or set(inventory) != {"schema", "files"}
            or type(inventory["schema"]) is not int
            or inventory["schema"] != 1
            or not isinstance(inventory["files"], dict)
        ):
            raise ValueError("Invalid recovery inventory")
        expected, actual = inventory["files"], {}
        if any(
            not isinstance(details, dict)
            or set(details) != {"bytes", "sha256"}
            or type(details["bytes"]) is not int
            or details["bytes"] < 0
            or not isinstance(details["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", details["sha256"])
            for details in expected.values()
        ):
            raise ValueError("Recovery file receipts require exact byte counts and SHA256 hashes")
        steps = plan["steps"]
        if type(steps) is not int or steps not in allowed_steps or plan["method"] != "sft-aligned":
            raise ValueError("Recovery requires a reviewed aligned export-step plan")
        final_name, preceding_name = f"checkpoint-{steps}", f"checkpoint-{steps - 1}"
        roots = {path.name for path in release.iterdir()}
        if roots not in (
            sidecars | {"recovery-inventory.json", final_name},
            sidecars | {"recovery-inventory.json", final_name, preceding_name},
        ):
            raise ValueError("Recovery directory differs from the curated inventory")
        for name in sorted(roots & {preceding_name, final_name}):
            for filename, details in checkpoint_reader(release / name).items():
                actual[f"{name}/{filename}"] = details
        for name in sidecars:
            path = release / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024**2:
                raise ValueError("Recovery evidence must be a bounded regular file")
            actual[name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if actual != expected:
            raise ValueError("Recovery artifact bytes differ from the verified runner inventory")
        metadata = json.loads((release / "metadata.json").read_text())
        if (
            not isinstance(metadata, dict)
            or metadata.get("status") != "resume_failed"
            or metadata.get("training_verified") is not False
            or metadata.get("resume_verified") is not False
            or metadata.get("initial_training_verified") is not True
            or metadata.get("method") != "sft-aligned"
            or type(metadata.get("steps")) is not int
            or metadata["steps"] != steps
            or metadata.get("source") != plan["bundle_inventory"]
        ):
            raise ValueError("Recovery must identify incomplete resume of the reviewed aligned run")
        plan_json = json.dumps(plan, indent=2, sort_keys=True) + "\n"
        total = (
            sum(details["bytes"] for details in actual.values())
            + inventory_path.stat().st_size
            + len(plan_json.encode())
        )
        if total > plan["max_durable_artifact_bytes"] - 1024**2:
            raise ValueError("Recovery plus diagnostics exceeds the reviewed free-storage allowance")
        target = destination.with_name(destination.name + "-recovery-artifacts")
        if target.exists():
            raise ValueError("Recovery destination exists")
        copied = created_target = False
        try:
            target.mkdir(parents=True)
            created_target = True
            shutil.copytree(release, target, dirs_exist_ok=True)
            (target / "modal-plan.json").write_text(plan_json)
            for relative, details in actual.items():
                path = target / relative
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024**2), b""):
                        digest.update(chunk)
                if path.stat().st_size != details["bytes"] or digest.hexdigest() != details["sha256"]:
                    raise ValueError("Durable recovery copy differs from verified local artifacts")
            copied = True
            volume.commit()
        except Exception:
            if created_target and not copied and target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
                volume.commit()
            raise

    return persist


def _make_worker(volume):
    persist_failure = build_failure_writer()
    persist_aligned_failure = build_failure_writer(("train.log", "resume.log", "alignment-proof.json"))
    persist_recovery = build_recovery_writer()

    # Serialize this closure by value; the full checkout is never a Modal source mount.
    def worker(plan: dict) -> dict:
        record = plan["billing_evidence"]
        if not plan["credits_only_ready"] or not record:
            raise ValueError("Fresh credits-only billing evidence is required")
        now = datetime.now(UTC)
        verified = datetime.fromisoformat(record["verified_at_utc"])
        expiry_value = record["applicable_compute_credit_expires_at_utc"]
        expiry = datetime.fromisoformat(expiry_value) if expiry_value is not None else None
        if not timedelta(0) <= now - verified <= timedelta(hours=1) or (
            expiry is not None and expiry <= now + timedelta(seconds=plan["resources"]["timeout"])
        ):
            raise ValueError("Billing evidence became stale or credit expiry is too close during startup")
        scratch = Path("/tmp/ledgerpay-smoke")
        scratch.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(scratch).free < plan["minimum_free_local_disk_gib"] * 1024**3:
            raise ValueError("Insufficient free ephemeral disk")
        destination = Path(plan["artifact_path"])
        if any(
            destination.with_name(destination.name + suffix).exists()
            for suffix in ("", "-failure-artifacts", "-recovery-artifacts")
        ):
            raise ValueError("Artifact destination already exists; choose a fresh run name")
        created_destination = False
        try:
            subprocess.run(
                plan["command"],
                cwd="/workspace",
                env={**os.environ, **plan["environment"], "PYTHONDONTWRITEBYTECODE": "1"},
                check=True,
                timeout=plan["subprocess_timeout_seconds"],
            )
            release = scratch / plan["run_name"] / "complete-artifacts"
            metadata = json.loads((release / "metadata.json").read_text())
            if metadata.get("status") != "complete" or metadata.get("training_verified") is not True:
                raise ValueError("Only verified completed artifacts may be persisted")
            expected = {f"checkpoint-{plan['steps']}", "smoke.yaml", "train.log", "resume.log", "metadata.json"}
            if plan["method"] == "sft-aligned":
                expected |= {"alignment-proof.json", "alignment-manifest.json"}
            if {path.name for path in release.iterdir()} != expected:
                raise ValueError("Completed artifact inventory differs from the runner contract")
            if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in release.rglob("*")):
                raise ValueError("Completed artifacts must contain only regular files and directories")
            plan_json = json.dumps(plan, indent=2, sort_keys=True) + "\n"
            artifact_bytes = sum(path.stat().st_size for path in release.rglob("*") if path.is_file())
            if artifact_bytes + len(plan_json.encode()) > plan["max_durable_artifact_bytes"]:
                raise ValueError("Completed artifacts exceed the reviewed free-storage allowance; inspect job logs")
            destination.mkdir(parents=True)
            created_destination = True
            shutil.copytree(release, destination, dirs_exist_ok=True)
            (destination / "modal-plan.json").write_text(plan_json)
            volume.commit()
            return {"training_verified": True, "volume": plan["volume"], "path": f"/{plan['run_name']}"}
        except Exception as exc:
            try:
                if created_destination:
                    shutil.rmtree(destination)
                writer = persist_aligned_failure if plan["method"] == "sft-aligned" else persist_failure
                writer(scratch / plan["run_name"], destination, volume, exc)
            except Exception as diagnostic_error:
                sys.stderr.write(f"Failure diagnostics unavailable: {type(diagnostic_error).__name__}\n")
            try:
                if plan["resume_failure_recovery"]:
                    persist_recovery(scratch / plan["run_name"], destination, volume, plan)
            except Exception as recovery_error:
                sys.stderr.write(f"Recovery artifacts unavailable: {type(recovery_error).__name__}\n")
            raise RuntimeError("Smoke worker failed; inspect sanitized failure diagnostics") from None

    return worker


def submit(plan: dict, expected_plan_sha256: str) -> dict:
    """Submit only after matching the full reviewed plan and staging its allowlisted inputs."""
    if bundle_inventory(Path(plan["bundle"]), plan["method"]) != plan["bundle_inventory"]:
        raise ValueError("Input bundle differs from the reviewed Modal plan")
    actual = modal_plan(
        Path(plan["bundle"]),
        plan["run_name"],
        plan["volume"],
        plan["hf_secret"],
        Path(plan["billing_evidence_file"]) if plan["billing_evidence_file"] else None,
        plan["workspace"],
        steps=plan["steps"],
        method=plan["method"],
    )
    if actual != plan or actual["sha256"] != expected_plan_sha256:
        raise ValueError("Inputs or backend differ from the reviewed Modal plan")
    plan = actual
    if not plan["credits_only_ready"]:
        raise ValueError("Execution requires fresh reviewed credits-only billing evidence")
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
        if bundle_inventory(staged, plan["method"]) != plan["bundle_inventory"]:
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
            **plan["resources"],
        )(_make_worker(volume))
        if billing_evidence(Path(plan["billing_evidence_file"]), plan["workspace"]) != plan["billing_evidence"]:
            raise ValueError("Billing evidence changed before submission")
        with app.run():
            return function.remote(plan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", type=int, choices=ALIGNED_TRAINING_STEPS, default=2)
    parser.add_argument("--method", choices=TRAINING_METHODS, default="sft")
    parser.add_argument("--volume", required=True)
    parser.add_argument("--hf-secret")
    parser.add_argument("--billing-evidence", type=Path)
    parser.add_argument("--workspace")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--expected-plan-sha256")
    args = parser.parse_args(argv)
    try:
        plan = modal_plan(
            args.bundle,
            args.run_name,
            args.volume,
            args.hf_secret,
            args.billing_evidence,
            args.workspace,
            steps=args.steps,
            method=args.method,
        )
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
