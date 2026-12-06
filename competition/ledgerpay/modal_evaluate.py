"""Review or submit one private, bounded Gemma base-versus-trained serving evaluation."""

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath

from competition.ledgerpay.modal_smoke import billing_evidence, build_failure_writer
from competition.ledgerpay.serve_evaluate import (
    CANARY_QUESTIONS_SHA256,
    CANARY_SOURCE_REVISION,
    COMPOSITIONAL_BENCHMARK,
    COMPOSITIONAL_MANIFEST_SHA256,
    EXECUTION_PROTOCOL_SHA256,
    LEGACY_BENCHMARK,
    compositional_batches,
    verify_aligned_candidate,
    verify_compositional_canary,
)
from competition.ledgerpay.training_diagnostic import (
    FILES as DEVELOPMENT_FILES,
)
from competition.ledgerpay.training_diagnostic import (
    PURPOSE as DEVELOPMENT_PURPOSE,
)
from competition.ledgerpay.training_diagnostic import (
    verify_frozen_development,
)
from competition.ledgerpay.training_preflight import ALIGNED_EXPORT_STEPS, MODEL, REVISION

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
RESOURCE_PARAMETERS = (
    ("gpu", "H200"),
    ("cpu", (8.0, 8.0)),
    ("memory", (131072, 131072)),
    ("ephemeral_disk", 524288),
    ("timeout", 3600),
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
PACKAGE_FILES = frozenset(
    f"competition/ledgerpay/{name}.py"
    for name in (
        "__init__",
        "domain",
        "scenarios",
        "investigation",
        "baseline",
        "evaluation",
        "protocol",
        "policy",
        "hosted",
        "datasets",
        "training_preflight",
        "model_reference",
        "merge_report",
        "serve_evaluate",
        "training_diagnostic",
    )
)
FROZEN_FILES = frozenset({"frozen_eval_manifest.json", "frozen_eval_cases.jsonl", "frozen_eval_fixtures.jsonl"})
REGRESSION_FILES = frozenset({"regression/questions.jsonl", "regression/manifest.json"})
COMPOSITIONAL_PACKAGE_FILES = PACKAGE_FILES | frozenset(
    {
        "competition/ledgerpay/compositional.py",
        "competition/ledgerpay/compositional_freeze.py",
    }
)
COMPOSITIONAL_SOURCE_FILES = frozenset(
    {
        "compositional.py",
        "compositional_freeze.py",
        "domain.py",
        "protocol.py",
        "evaluation.py",
        "investigation.py",
        "hosted.py",
        "policy.py",
        "baseline.py",
        "scenarios.py",
    }
)


def build_input_reader(purpose: str = "final_evaluation", benchmark: str = LEGACY_BENCHMARK):
    """Return a by-value allowlist reader; no SDK, credentials or model files enter the bundle."""
    if purpose not in ("final_evaluation", DEVELOPMENT_PURPOSE):
        raise ValueError("Select final evaluation or training-family development")
    development = purpose == DEVELOPMENT_PURPOSE
    if benchmark not in (LEGACY_BENCHMARK, COMPOSITIONAL_BENCHMARK) or (development and benchmark != LEGACY_BENCHMARK):
        raise ValueError("Compositional inputs must select the explicit final benchmark, never development")
    compositional = benchmark == COMPOSITIONAL_BENCHMARK
    required = (
        (COMPOSITIONAL_PACKAGE_FILES | FROZEN_FILES | REGRESSION_FILES | {"execution_protocol.json"})
        if compositional
        else PACKAGE_FILES | (DEVELOPMENT_FILES if development else FROZEN_FILES)
    )
    optional = frozenset() if development or compositional else REGRESSION_FILES
    manifest_name = "development_manifest.json" if development else "frozen_eval_manifest.json"
    data_files = (DEVELOPMENT_FILES if development else FROZEN_FILES) - {manifest_name}

    def inspect(root: Path) -> dict:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Evaluation inputs must be a regular directory")
        files = {}
        for item in sorted(root.rglob("*")):
            relative = item.relative_to(root)
            if item.is_symlink() or any(
                part.startswith(".") or part in {"cache", "__pycache__", "halo"} for part in relative.parts
            ):
                raise ValueError("Evaluation inputs cannot contain symlinks, hidden paths, caches or Halo overrides")
            if item.is_dir():
                continue
            if not item.is_file() or str(relative) not in required | optional or item.stat().st_size > 10_000_000:
                raise ValueError("Evaluation input is outside the reviewed allowlist or exceeds 10 MB")
            raw = item.read_bytes()
            if item.suffix == ".py":
                for node in ast.walk(ast.parse(raw)):
                    names = (
                        [alias.name for alias in node.names]
                        if isinstance(node, ast.Import)
                        else [node.module]
                        if isinstance(node, ast.ImportFrom) and not node.level
                        else []
                    )
                    for name in names:
                        if name and name.split(".")[0] not in sys.stdlib_module_names | {"competition"}:
                            raise ValueError(
                                "Evaluation bundle Python modules must use only stdlib and the owned package"
                            )
            files[str(relative)] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        if not required <= files.keys() or (optional & files.keys() and not optional <= files.keys()):
            raise ValueError("Evaluation bundle is missing required runtime, frozen inputs or paired canary files")
        if sum(item["bytes"] for item in files.values()) > 16 * 1024**2:
            raise ValueError("Evaluation bundle exceeds 16 MiB")
        frozen = json.loads((root / manifest_name).read_text())
        if compositional:
            if (
                files[manifest_name]["sha256"] != COMPOSITIONAL_MANIFEST_SHA256
                or frozen.get("benchmark_id") != COMPOSITIONAL_BENCHMARK
                or set(frozen.get("source_sha256", {})) != COMPOSITIONAL_SOURCE_FILES
                or any(
                    frozen["source_sha256"][name] != files[f"competition/ledgerpay/{name}"]["sha256"]
                    for name in COMPOSITIONAL_SOURCE_FILES
                )
            ):
                raise ValueError("Compositional runtime source or committed freeze identity mismatch")
            if files["execution_protocol.json"]["sha256"] != EXECUTION_PROTOCOL_SHA256:
                raise ValueError("Compositional execution protocol differs from the prospective freeze")
            regression = json.loads((root / "regression/manifest.json").read_text())
            if (
                files["regression/questions.jsonl"]["sha256"] != CANARY_QUESTIONS_SHA256
                or regression.get("questions_sha256") != CANARY_QUESTIONS_SHA256
                or regression.get("source_revision") != CANARY_SOURCE_REVISION
            ):
                raise ValueError("Compositional canary differs from the pinned existing source")
        if development and (frozen.get("purpose") != purpose or frozen.get("not_valid_final_score") is not True):
            raise ValueError("Development inputs must declare a non-final training-family purpose")
        if development and frozen.get("source_sha256") != {
            Path(name).name: files[name]["sha256"] for name in PACKAGE_FILES
        }:
            raise ValueError("Development runtime source bytes differ from the frozen manifest")
        for name in data_files:
            if frozen.get("files", {}).get(name) != files[name]["sha256"]:
                raise ValueError("Frozen evaluation files differ from their manifest")
        if optional and optional <= files.keys():
            regression = json.loads((root / "regression/manifest.json").read_text())
            if regression.get("questions_sha256") != files["regression/questions.jsonl"]["sha256"]:
                raise ValueError("Regression questions differ from their frozen manifest")
        return {
            "files": files,
            "sha256": hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        }

    return inspect


def evaluation_plan(
    bundle: Path,
    run_name: str,
    model_volume: str,
    model_run: str,
    output_volume: str,
    billing_file: Path | None = None,
    workspace: str | None = None,
    export_review: Path | None = None,
    *,
    purpose: str = "final_evaluation",
    benchmark: str = LEGACY_BENCHMARK,
    candidate_method: str = "sft",
) -> dict:
    for name in (run_name, model_run):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", name):
            raise ValueError("Run names must be lowercase resource names of at most 48 characters")
    if model_volume == output_volume or any(
        not re.fullmatch(r"[\w.-]{1,64}", name, re.ASCII) for name in (model_volume, output_volume)
    ):
        raise ValueError("Use distinct named private model and reports Volumes")
    compositional = benchmark == COMPOSITIONAL_BENCHMARK
    if candidate_method not in ("sft", "sft-aligned") or (compositional and candidate_method != "sft-aligned"):
        raise ValueError(
            "Select the legacy SFT20 or explicit approved-step aligned candidate; new final requires aligned"
        )
    inventory = build_input_reader(purpose, benchmark)(bundle)
    if compositional:
        compositional_batches(bundle / "frozen_eval_manifest.json", bundle / "execution_protocol.json")
        verify_compositional_canary(bundle / "regression/questions.jsonl")
    if purpose == DEVELOPMENT_PURPOSE:
        verify_frozen_development(bundle / "development_manifest.json")
    billing = billing_evidence(billing_file, workspace) if billing_file is not None else None
    if billing is not None:
        if (
            min(
                billing["applicable_compute_credit_remaining_usd"],
                billing["usage_limit_usd"] - billing["cycle_usage_usd"],
            )
            < 20
        ):
            raise ValueError("Evaluation requires a $20 applicable compute credit reserve")
        if billing["free_volume_storage_headroom_gib"] < 64:
            raise ValueError("Evaluation requires 64 GiB free account Volume storage headroom")
        expiry = billing["applicable_compute_credit_expires_at_utc"]
        if expiry is not None and datetime.fromisoformat(expiry) <= datetime.now(UTC) + timedelta(seconds=4200):
            raise ValueError("Credits must remain active through startup and evaluation")
    expected_step = None if candidate_method == "sft-aligned" else 20
    review = json.loads(export_review.read_text()) if export_review is not None else None
    if review is not None:
        if not isinstance(review, dict) or any(
            not isinstance(review.get(key), dict) for key in ("plan", "merged", "source_checkpoint")
        ):
            raise ValueError("Export review must contain the complete provenance object")
        exported, merged = review.get("plan", {}), review.get("merged", {})
        if candidate_method == "sft-aligned":
            expected_step = verify_aligned_candidate(review)
            if type(expected_step) is not int or expected_step not in ALIGNED_EXPORT_STEPS:
                raise ValueError("Aligned checkpoint step is not an approved validated recipe step")
        unhashed = {key: value for key, value in exported.items() if key != "sha256"}
        if (
            review.get("status") != "complete"
            or review.get("source_checkpoint", {}).get("global_step") != expected_step
            or review["source_checkpoint"].get("passed") is not True
            or exported.get("export_ready") is not True
            or exported.get("model") != MODEL
            or exported.get("revision") != REVISION
            or exported.get("output_volume") != model_volume
            or exported.get("run_name") != model_run
            or exported.get("sha256")
            != hashlib.sha256(json.dumps(unhashed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            or merged.get("structural_verified") is not True
            or not isinstance(merged.get("files"), dict)
            or not {"config.json", "model.safetensors.index.json"} <= merged.get("files", {}).keys()
        ):
            raise ValueError(
                f"Review must describe a complete pinned checkpoint-{expected_step} export on the selected Volume"
            )
        for name, entry in merged["files"].items():
            path = PurePosixPath(name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != name
                or any(part.startswith(".") and part != ".gitattributes" for part in path.parts)
                or any(part in {"cache", "__pycache__"} for part in path.parts)
                or path.suffix in {".pt", ".pth", ".bin", ".py"}
                or not isinstance(entry, dict)
                or set(entry) != {"bytes", "sha256"}
                or type(entry["bytes"]) is not int
                or entry["bytes"] <= 0
                or not isinstance(entry["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            ):
                raise ValueError("Export review contains an unsafe path, file size or hash")
        if (
            not any(name.endswith(".safetensors") for name in merged["files"])
            or sum(item["bytes"] for item in merged["files"].values()) > 64 * 1024**3
        ):
            raise ValueError("Export review must include complete model shards within 64 GiB")
    run = f"/tmp/ledgerpay-evaluation/{run_name}"
    command = [
        "python3",
        "-m",
        "competition.ledgerpay.serve_evaluate",
        "--merged-model",
        f"/merged/{model_run}/merged",
        "--merge-provenance",
        f"/merged/{model_run}/provenance.json",
        "--frozen-eval-manifest",
        "/inputs/development_manifest.json" if purpose == DEVELOPMENT_PURPOSE else "/inputs/frozen_eval_manifest.json",
        "--output",
        f"{run}/reports",
        "--scratch-root",
        f"{run}/scratch",
        "--image-id",
        IMAGE,
        "--global-deadline-seconds",
        "3300",
    ]
    if inventory["files"].keys() >= REGRESSION_FILES:
        command += ["--regression-jsonl", "/inputs/regression/questions.jsonl"]
    if purpose == DEVELOPMENT_PURPOSE:
        command += ["--purpose", purpose]
    if candidate_method == "sft-aligned":
        command += ["--candidate-method", candidate_method]
    if compositional:
        command += ["--execution-protocol", "/inputs/execution_protocol.json", "--benchmark", benchmark]
    plan = {
        "bundle": str(bundle.resolve(strict=True)),
        "bundle_inventory": inventory,
        "backend_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "common_source_sha256": hashlib.sha256(Path(__file__).with_name("modal_smoke.py").read_bytes()).hexdigest(),
        "image": IMAGE,
        "image_builder_version": "2025.06",
        "modal_version": "1.7.0",
        "image_build_commands": [
            'if ! command -v python >/dev/null 2>&1; then ln -s "$(command -v python3)" /usr/local/bin/python; fi',
            "python3 -m pip install --no-cache-dir 'modal==1.7.0'",
        ],
        "resources": dict(RESOURCE_PARAMETERS),
        "run_name": run_name,
        "model_volume": model_volume,
        "model_run": model_run,
        "model_volume_read_only": True,
        "output_volume": output_volume,
        "artifact_path": f"/reports/{run_name}",
        "command": command,
        "billing_evidence_file": str(billing_file.resolve(strict=True)) if billing_file else None,
        "billing_evidence": billing,
        "workspace": workspace,
        "export_review_file": str(export_review.resolve(strict=True)) if export_review else None,
        "export_review_sha256": hashlib.sha256(export_review.read_bytes()).hexdigest() if export_review else None,
        "merged_inventory": review["merged"] if review else None,
        "evaluation_ready": billing is not None and review is not None,
        "max_durable_artifact_bytes": 2 * 1024**3,
        "minimum_free_local_disk_gib": 180,
        "environment": {
            "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat:/inputs",
            "VLLM_SERVER_DEV_MODE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        "model": MODEL,
        "revision": REVISION,
        "billing_verification_scope": "manual evidence; provider billing not API-verified",
    }
    if candidate_method == "sft-aligned":
        plan.update(candidate_method=candidate_method, expected_checkpoint_step=expected_step)
    if compositional:
        plan.update(benchmark=benchmark)
    if purpose == DEVELOPMENT_PURPOSE:
        plan.update(purpose=purpose, not_valid_final_score=True)
    if billing and billing["schema"] == 2:
        # This client-only dependency is needed only for schema2 evidence.
        from competition.ledgerpay.modal_billing import SCOPE as MIXED_BILLING_SCOPE  # noqa: PLC0415

        plan["billing_verification_scope"] = MIXED_BILLING_SCOPE
        plan["billing_provenance_source_sha256"] = hashlib.sha256(
            Path(__file__).with_name("modal_billing.py").read_bytes()
        ).hexdigest()
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return plan


def build_provenance_verifier():
    """Trust the explicit SDK mount alias while rejecting symlinks or escapes below it."""

    def verify(path: Path, trusted_mount: Path, expected_sha256: str) -> Path:
        if (
            not path.is_absolute()
            or not trusted_mount.is_absolute()
            or ".." in path.parts
            or ".." in trusted_mount.parts
        ):
            raise ValueError("Export provenance must be a lexical descendant of the trusted mount")
        relative = path.relative_to(trusted_mount)
        if not relative.parts:
            raise ValueError("Export provenance cannot be the mount itself")
        current = trusted_mount
        for component in relative.parts:
            current = current / component
            if current.is_symlink():
                raise ValueError("Export provenance contains a symlink below the trusted mount")
        canonical_mount = trusted_mount.resolve(strict=True)
        canonical = path.resolve(strict=True)
        if canonical == canonical_mount or not canonical.is_relative_to(canonical_mount):
            raise ValueError("Export provenance escapes the trusted mount")
        if not canonical.is_file() or canonical.stat().st_size > 10_000_000:
            raise ValueError("Export provenance must be a regular file of at most 10 MB")
        if hashlib.sha256(canonical.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError("Mounted export provenance differs from the reviewed file")
        return canonical

    return verify


def build_failed_report_writer(
    purpose: str = "final_evaluation", candidate_method: str = "sft-aligned", benchmark: str = COMPOSITIONAL_BENCHMARK
):
    """Preserve complete bounded final JSON artifacts without applying log-tail truncation."""
    development = purpose == DEVELOPMENT_PURPOSE and benchmark == LEGACY_BENCHMARK
    final = purpose == "final_evaluation" and benchmark == COMPOSITIONAL_BENCHMARK
    if candidate_method != "sft-aligned" or not (development or final):
        raise ValueError(
            "Full raw retention requires explicit aligned TRAIN development or compositional final purpose"
        )
    seeds = (61001,) if development else (71001, 71002, 71003)
    names = frozenset(
        [
            f"{phase}-seed{seed}{suffix}.json"
            for phase in ("base", "trained")
            for seed in seeds
            for suffix in ("", "-interrupted")
        ]
        + (
            [
                f"{phase}-{name}.json"
                for phase in ("base", "trained")
                for name in ("regression", "regression-interrupted")
            ]
            if final
            else []
        )
        + [
            "serving-identity-base.json",
            "serving-identity-trained.json",
            "base-model-inventory.json",
            "summary.json",
            "comparison.json",
        ]
    )

    def persist(run: Path, destination: Path, volume, total_cap: int) -> dict:
        if type(total_cap) is not int or not 65536 <= total_cap <= 2 * 1024**3:
            raise ValueError("Final failure artifacts require a bounded total cap")
        source = run / "reports"
        failure = destination.with_name(destination.name + "-failure-artifacts")
        if source.is_symlink() or not source.is_dir() or failure.is_symlink() or not failure.is_dir():
            raise ValueError("Final failure JSON must come from owned regular report directories")
        target = failure / "reports"
        if target.exists() or target.is_symlink():
            raise ValueError("Raw failure report destination already exists")
        used = 0
        for item in failure.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise ValueError("Failure artifacts contain a symlink or special file")
            if item.is_file():
                used += item.stat().st_size
        inventory = {
            "status": "incomplete",
            "purpose": purpose,
            "candidate_method": candidate_method,
            "benchmark": benchmark,
            "not_valid_final_score": development,
            "comparison_complete": False,
            "automatic_retry": False,
            "file_cap_bytes": 10_000_000,
            "total_cap_bytes": total_cap,
            "files": {},
            "unavailable": {},
        }
        target.mkdir()
        for name in sorted(names):
            item = source / name
            if not item.exists() and not item.is_symlink():
                inventory["unavailable"][name] = "not_written"
                continue
            if item.is_symlink() or not item.is_file():
                raise ValueError("Raw final report is not a regular file")
            size = item.stat().st_size
            if size > 10_000_000:
                inventory["unavailable"][name] = "exceeds_per_file_cap_not_truncated"
                continue
            if used + size + 65536 > total_cap:
                inventory["unavailable"][name] = "exceeds_total_cap_not_truncated"
                continue
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    digest.update(chunk)
            copied = target / name
            shutil.copyfile(item, copied)
            check = hashlib.sha256()
            with copied.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    check.update(chunk)
            if copied.stat().st_size != size or check.hexdigest() != digest.hexdigest():
                raise ValueError("Full failure report copy differs from its source bytes")
            used += size
            inventory["files"][name] = {"bytes": size, "sha256": digest.hexdigest(), "full_bytes_preserved": True}
        payload = json.dumps(inventory, indent=2, sort_keys=True) + "\n"
        if used + len(payload.encode()) > total_cap:
            raise ValueError("Failure report inventory exceeds its total cap")
        (failure / "raw-report-inventory.json").write_text(payload)
        volume.commit()
        return inventory

    return persist


def make_evaluation_worker(
    volume, purpose: str = "final_evaluation", benchmark: str = LEGACY_BENCHMARK, candidate_method: str = "sft"
):
    inspect_inputs = build_input_reader(purpose, benchmark)
    persist_failure = build_failure_writer(
        (
            "train.log",
            "reports/server-base.log",
            "reports/server-trained.log",
            "reports/summary.json",
            "reports/serving-identity-base.json",
            "reports/serving-identity-trained.json",
        )
    )
    verify_provenance = build_provenance_verifier()
    raw_retention = candidate_method == "sft-aligned" and (
        (purpose == DEVELOPMENT_PURPOSE and benchmark == LEGACY_BENCHMARK)
        or (purpose == "final_evaluation" and benchmark == COMPOSITIONAL_BENCHMARK)
    )
    persist_reports = build_failed_report_writer(purpose, candidate_method, benchmark) if raw_retention else None

    def worker(plan: dict) -> dict:
        if plan.get("candidate_method", "sft") != candidate_method:
            raise ValueError("Worker candidate differs from the reviewed plan")
        if plan.get("benchmark", LEGACY_BENCHMARK) != benchmark:
            raise ValueError("Worker benchmark differs from the reviewed plan")
        if plan.get("purpose", "final_evaluation") != purpose:
            raise ValueError("Worker purpose differs from the reviewed plan")
        billing = plan["billing_evidence"]
        now = datetime.now(UTC)
        if (
            not plan["evaluation_ready"]
            or not billing
            or not timedelta(0) <= now - datetime.fromisoformat(billing["verified_at_utc"]) <= timedelta(hours=1)
        ):
            raise ValueError("Evaluation requires fresh reviewed billing and completed export evidence")
        expiry = billing["applicable_compute_credit_expires_at_utc"]
        if expiry is not None and datetime.fromisoformat(expiry) <= now + timedelta(seconds=4200):
            raise ValueError("Evaluation credit expiry no longer covers the execution window")
        run, destination = Path("/tmp/ledgerpay-evaluation") / plan["run_name"], Path(plan["artifact_path"])
        if any(
            path.exists() or path.is_symlink()
            for path in (run, destination, destination.with_name(destination.name + "-failure-artifacts"))
        ):
            raise ValueError("Evaluation run or destination already exists")
        run.mkdir(parents=True)
        created = False
        try:
            mounts = []
            for line in Path("/proc/self/mountinfo").read_text().splitlines():
                fields, details = line.split(" - ", 1)
                mount = Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields.split()[4]))
                if run.resolve().is_relative_to(mount):
                    mounts.append((len(mount.parts), details.split()[0]))
            if not mounts:
                raise ValueError("Cannot identify evaluation scratch filesystem")
            filesystem = max(mounts)[1]
            if filesystem.startswith(("fuse", "nfs")) or filesystem in {
                "tmpfs",
                "cifs",
                "9p",
                "ceph",
                "squashfs",
                "autofs",
            }:
                raise ValueError("Evaluation scratch must use local ephemeral disk")
            if shutil.disk_usage(run).free < plan["minimum_free_local_disk_gib"] * 1024**3:
                raise ValueError("Insufficient local scratch capacity")
            if inspect_inputs(Path("/inputs")) != plan["bundle_inventory"]:
                raise ValueError("Runtime inputs differ from the reviewed bundle")
            provenance = Path("/merged") / plan["model_run"] / "provenance.json"
            verify_provenance(provenance, Path("/merged"), plan["export_review_sha256"])
            environment = {**os.environ, **plan["environment"]}
            for key in ("HF_HOME", "HF_HUB_CACHE", "TMPDIR"):
                environment[key] = str(run / key.lower())
                Path(environment[key]).mkdir()
            with (run / "train.log").open("wb") as log:
                subprocess.run(
                    plan["command"],
                    cwd="/inputs",
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=3400,
                    check=True,
                )
            reports = run / "reports"
            summary_path = reports / "summary.json"
            if summary_path.is_symlink() or not summary_path.is_file() or summary_path.stat().st_size > 1024**2:
                raise ValueError("Evaluation summary must be a regular file of at most 1 MiB")
            summary = json.loads(summary_path.read_text())
            if summary.get("status") != "complete" or summary.get("comparison_complete") is not True:
                raise ValueError("Runtime did not complete the base-versus-trained comparison")
            if benchmark == COMPOSITIONAL_BENCHMARK and (
                summary.get("benchmark") != benchmark
                or summary.get("expected_checkpoint_step") != plan.get("expected_checkpoint_step")
                or summary.get("comparison", {}).get("seeds") != [71001, 71002, 71003]
                or summary.get("comparison", {}).get("case_count_per_model") != 216
                or summary.get("comparison", {}).get("unique_case_count_per_model") != 72
                or summary.get("execution_protocol_sha256") != EXECUTION_PROTOCOL_SHA256
            ):
                raise ValueError("Runtime summary differs from the reviewed compositional final contract")
            if candidate_method == "sft-aligned" and (
                summary.get("candidate_method") != candidate_method
                or summary.get("expected_checkpoint_step") != plan.get("expected_checkpoint_step")
            ):
                raise ValueError("Runtime summary differs from the reviewed aligned candidate")
            if purpose == DEVELOPMENT_PURPOSE and (
                summary.get("purpose") != purpose or summary.get("not_valid_final_score") is not True
            ):
                raise ValueError("Development runtime summary must explicitly exclude final scoring")
            files = {}
            for item in sorted(reports.rglob("*")):
                if item.is_symlink() or not (item.is_file() or item.is_dir()):
                    raise ValueError("Evaluation reports contain a symlink or special file")
                if item.is_dir():
                    continue
                if item.suffix not in {".json", ".jsonl", ".log", ".txt"} or any(
                    part.startswith(".") or part in {"cache", "merged", "checkpoints"}
                    for part in item.relative_to(reports).parts
                ):
                    raise ValueError("Evaluation output includes unsupported files")
                size = item.stat().st_size
                if size + sum(entry["bytes"] for entry in files.values()) > plan["max_durable_artifact_bytes"]:
                    raise ValueError("Evaluation reports exceed the 2 GiB storage cap")
                digest = hashlib.sha256()
                with item.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024**2), b""):
                        digest.update(chunk)
                files[str(item.relative_to(reports))] = {"bytes": size, "sha256": digest.hexdigest()}
            metadata = (
                json.dumps({"plan": plan, "files": files, "scratch_filesystem": filesystem}, indent=2, sort_keys=True)
                + "\n"
            )
            if (
                sum(item["bytes"] for item in files.values()) + len(metadata.encode())
                > plan["max_durable_artifact_bytes"]
            ):
                raise ValueError("Evaluation reports exceed the 2 GiB storage cap")
            destination.mkdir(parents=True)
            created = True
            shutil.copytree(reports, destination, dirs_exist_ok=True)
            (destination / "modal-provenance.json").write_text(metadata)
            volume.commit()
            return {
                "comparison_complete": True,
                "volume": plan["output_volume"],
                "path": f"/{plan['run_name']}",
                "summary": summary,
            }
        except Exception as exc:
            try:
                if created:
                    shutil.rmtree(destination)
                persist_failure(run, destination, volume, exc)
                if persist_reports is not None and (run / "reports").is_dir():
                    persist_reports(run, destination, volume, plan["max_durable_artifact_bytes"])
            except Exception as diagnostic_error:
                sys.stderr.write(f"Evaluation diagnostics unavailable: {type(diagnostic_error).__name__}\n")
            raise RuntimeError("Evaluation failed; inspect sanitized diagnostics") from None

    return worker


def submit(plan: dict, expected_plan_sha256: str) -> dict:
    actual = evaluation_plan(
        Path(plan["bundle"]),
        plan["run_name"],
        plan["model_volume"],
        plan["model_run"],
        plan["output_volume"],
        Path(plan["billing_evidence_file"]) if plan["billing_evidence_file"] else None,
        plan["workspace"],
        Path(plan["export_review_file"]) if plan["export_review_file"] else None,
        purpose=plan.get("purpose", "final_evaluation"),
        benchmark=plan.get("benchmark", LEGACY_BENCHMARK),
        candidate_method=plan.get("candidate_method", "sft"),
    )
    if actual != plan or actual["sha256"] != expected_plan_sha256 or not actual["evaluation_ready"]:
        raise ValueError("Evaluation requires the complete unchanged reviewed plan")
    plan = actual
    if not all(os.environ.get(name) for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")):
        raise ValueError("Modal authentication must come from secure environment settings")
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = plan["image_builder_version"]
    import modal  # noqa: PLC0415 — optional remote submission dependency.

    if modal.__version__ != "1.7.0":
        raise ValueError("Evaluation requires Modal SDK 1.7.0")
    with tempfile.TemporaryDirectory(prefix="ledgerpay-evaluation-inputs-") as temporary:
        staged = Path(temporary) / "inputs"
        for relative in plan["bundle_inventory"]["files"]:
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(plan["bundle"]) / relative, target)
        if (
            build_input_reader(plan.get("purpose", "final_evaluation"), plan.get("benchmark", LEGACY_BENCHMARK))(
                staged
            )
            != plan["bundle_inventory"]
        ):
            raise ValueError("Evaluation inputs changed during staging")
        app = modal.App(f"ledgerpay-evaluation-{plan['run_name']}")
        image = (
            modal.Image.from_registry(IMAGE, platform="linux/amd64")
            .entrypoint([])
            .run_commands(*plan["image_build_commands"])
            .env(plan["environment"])
            .add_local_dir(staged, "/inputs", copy=False)
        )
        source = modal.Volume.from_name(plan["model_volume"], create_if_missing=False, version=2)
        output = modal.Volume.from_name(plan["output_volume"], create_if_missing=True, version=2)
        function = app.function(
            image=image,
            volumes={"/merged": source.with_mount_options(read_only=True), "/reports": output},
            **dict(RESOURCE_PARAMETERS),
        )(
            make_evaluation_worker(
                output,
                plan.get("purpose", "final_evaluation"),
                plan.get("benchmark", LEGACY_BENCHMARK),
                plan.get("candidate_method", "sft"),
            )
        )
        if billing_evidence(Path(plan["billing_evidence_file"]), plan["workspace"]) != plan["billing_evidence"]:
            raise ValueError("Evaluation billing evidence changed before submission")
        with app.run():
            return function.remote(plan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "billing-evidence", "export-review"):
        parser.add_argument(f"--{name}", type=Path, required=name == "bundle")
    for name in ("run-name", "model-volume", "model-run", "output-volume"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workspace")
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--purpose", choices=("final_evaluation", DEVELOPMENT_PURPOSE), default="final_evaluation")
    parser.add_argument("--benchmark", choices=(LEGACY_BENCHMARK, COMPOSITIONAL_BENCHMARK), default=LEGACY_BENCHMARK)
    parser.add_argument("--candidate-method", choices=("sft", "sft-aligned"), default="sft")
    args = parser.parse_args(argv)
    try:
        plan = evaluation_plan(
            args.bundle,
            args.run_name,
            args.model_volume,
            args.model_run,
            args.output_volume,
            args.billing_evidence,
            args.workspace,
            args.export_review,
            purpose=args.purpose,
            benchmark=args.benchmark,
            candidate_method=args.candidate_method,
        )
        if not args.dry_run and not args.expected_plan_sha256:
            raise ValueError("Execution requires the reviewed plan hash")
        result = {"dry_run": True, "plan": plan} if args.dry_run else submit(plan, args.expected_plan_sha256)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return 0
    except Exception as exc:
        sys.stderr.write(
            f"Modal evaluation failed: {type(exc).__name__}; inspect reviewed inputs and sanitized diagnostics\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
