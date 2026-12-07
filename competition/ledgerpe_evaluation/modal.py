"""Review and submit bounded private prospective three-model evaluation jobs."""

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
from pathlib import Path

from competition.ledgerpay.modal_evaluate import build_provenance_verifier
from competition.ledgerpay.modal_smoke import billing_evidence, build_failure_writer
from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.reproduce import SOURCE_MODULES
from competition.ledgerpay.serve_evaluate import verify_aligned_candidate
from competition.ledgerpay.training_review_v2 import verify_candidate
from competition.ledgerpe_evaluation.data import verify_split_bundle
from competition.ledgerpe_evaluation.runtime import BUDGETS, MANIFEST_SHA256, STUDY_SHA256, verify_selection

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
OLD_SOURCE_PINS = (
    ("competition/ledgerpay/__init__.py", "dfcc0cc0bdd02c19098d99090e83347f1e5e5e762a73d6630b9fed961dbc6bf5"),
    ("competition/ledgerpay/domain.py", "ceb76a06aa87330986e8d6e3bb1017104991dc5c8143ccdc862733c9c020f10d"),
    ("competition/ledgerpay/scenarios.py", "55fc5d94b8835924c2182e05fa1be1e602745257fd456d22e950e189dcd9f96f"),
    ("competition/ledgerpay/investigation.py", "e9834419f91ce59a0f1ca8710742750c9b4a5e93feaab60b6ca403d2bed62f1b"),
    ("competition/ledgerpay/baseline.py", "967bacb045b05bda2c0c86934eb4cbcf7924ee393706c700d9f90498d296530a"),
    ("competition/ledgerpay/evaluation.py", "2f563b040d01bb918d5c4fe82133bf9d6d39c3c26b45c8704bd1ca3a073939bd"),
    ("competition/ledgerpay/protocol.py", "f40a3daceeea4e67af1ad5f19337f5f10bdf0ee22bdf09dc55ab155837c60638"),
    ("competition/ledgerpay/policy.py", "93e38180996877057abb589be9b62d38bdf3ec9030d6ac657d09d58de3e2eca1"),
    ("competition/ledgerpay/hosted.py", "486e7f5c688799ec92a2f5a107424b0ad38066e1114f9e3c7350c08addc1aab9"),
    ("competition/ledgerpay/datasets.py", "f90e84efeaed0f098e5b5deebea9fc1f26ad12a2740ff8bd7df28bf86c7490ff"),
    ("competition/ledgerpay/model_reference.py", "3830a5916e7906739e82b83b2c68610084efbaea47b4540ad6b862f8a530893e"),
    (
        "competition/ledgerpay/training_preflight.py",
        "f76c992390467d3e3f34b43d2da037ec91ca31b605c819de5c80419d9288be4b",
    ),
    (
        "competition/ledgerpay/training_diagnostic.py",
        "ee80a17124b26caef674e29b9acf9ed909fb8eaf0f8d30e52041f60478eaa1bd",
    ),
    ("competition/ledgerpay/serve_evaluate.py", "2ed9e71a8318c018317d36648c1085b0be72d6e8065675cb293321ebceec153d"),
    ("competition/ledgerpay/compositional.py", "9d90eb54cbae3866b41fbec32bcc74182ead8de42105ac8dff503ff559fda836"),
    (
        "competition/ledgerpay/compositional_freeze.py",
        "155236a5ad26e0a4f71e6ad70e69a5e3baa8538f4b2f8a6ad32464b84dc00572",
    ),
    ("competition/ledgerpay/merge_report.py", "5749af5d5703e2b4dcb3630975286ea13f21e3cd6ec4600a1fa8d4c356a48e93"),
)
NEW_FILES = (
    "competition/ledgerpe_evaluation/__init__.py",
    "competition/ledgerpe_evaluation/data.py",
    "competition/ledgerpe_evaluation/runtime.py",
    "competition/ledgerpe_evaluation/scoring.py",
    "competition/ledgerpay/training_review_v2.py",
)
RESOURCES = (
    ("gpu", "H200"),
    ("cpu", (8.0, 8.0)),
    ("memory", (131072, 131072)),
    ("ephemeral_disk", 524288),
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


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_record(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 10 * 1024**2:
        raise ValueError("Reviewed records must be bounded regular files")
    result = json.loads(path.read_text())
    if not isinstance(result, dict):
        raise ValueError("Reviewed records must be JSON objects")
    return result


def admission(record: dict, provenance: dict) -> None:
    age = datetime.now(UTC) - datetime.fromisoformat(record["verified_at_utc"])
    if record["schema"] != 2 or not timedelta(0) <= age <= timedelta(minutes=15):
        raise ValueError("Prospective compute requires source-bound billing observed within 15 minutes")
    if provenance.get("pending_usage_reserve_usd", 0) < 60:
        raise ValueError("Keep at least $60 in the bound pending-compute reserve")
    if (
        min(record["applicable_compute_credit_remaining_usd"], record["usage_limit_usd"] - record["cycle_usage_usd"])
        < 40
    ):
        raise ValueError("The prospective pass requires its full $40 planning envelope")
    if record["net_spend_limit_usd"] != 0 or record["free_volume_storage_headroom_gib"] < 128:
        raise ValueError("Keep explicit zero net spend and at least 128 GiB free Volume headroom")


def input_inventory(bundle: Path, selected: dict) -> dict:
    old = {f"competition/ledgerpay/{name}.py" for name in SOURCE_MODULES}
    names = old | set(NEW_FILES) | {"evaluation_manifest.json"} | set(selected["selected_files"])
    result = {}
    for name in sorted(names):
        relative = Path(name)
        path = bundle / relative
        if relative.is_absolute() or ".." in relative.parts or any(part.startswith(".") for part in relative.parts):
            raise ValueError("Runtime inputs must be explicit relative file paths")
        current = bundle
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Runtime inputs cannot contain symlinks")
        if not path.is_file() or not 0 < path.stat().st_size <= 10 * 1024**2:
            raise ValueError("Runtime input is missing or exceeds 10 MiB")
        result[name] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
    for name, pin in OLD_SOURCE_PINS:
        if result[name]["sha256"] != pin:
            raise ValueError("Original published scorer source must remain byte-exact")
    for name in NEW_FILES:
        if result[name]["sha256"] != file_sha(Path(__file__).parents[2] / name):
            raise ValueError("New runtime source differs from the reviewed current code")
    if sum(row["bytes"] for row in result.values()) > 16 * 1024**2:
        raise ValueError("Prospective runtime inputs exceed 16 MiB")
    if selected["split"] == "dev" and any(name.startswith(("test_", "regression/")) for name in result):
        raise ValueError("Development must not stage final fixtures or canary questions")
    return result


def build_plan(
    bundle: Path,
    run_name: str,
    split: str,
    model_volume: str,
    output_volume: str,
    current_review: Path,
    candidate_review: Path,
    base_review: Path,
    protocol_file: Path,
    billing_file: Path,
    workspace: str,
    selection_file: Path | None = None,
) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", run_name) or model_volume == output_volume:
        raise ValueError("Use a unique lowercase run and distinct private model/report Volumes")
    for name in (model_volume, output_volume):
        if not re.fullmatch(r"[\w.-]{1,64}", name, re.ASCII):
            raise ValueError("Private Volume names must be explicit safe resource names")
    if split not in ("dev", "test"):
        raise ValueError("Select the prospective development or final split")
    if split == "test" and selection_file is None:
        raise ValueError("Final scoring requires a completed development selection seal")
    manifest_file = bundle / "evaluation_manifest.json"
    manifest_sha = file_sha(manifest_file)
    if manifest_sha != MANIFEST_SHA256:
        raise ValueError("Dataset must match the exact sealed prospective manifest")
    if read_record(manifest_file).get("study_protocol_sha256") != STUDY_SHA256:
        raise ValueError("Dataset freeze must bind the preregistered study protocol")
    records = {"current": read_record(current_review), "candidate": read_record(candidate_review)}
    if verify_aligned_candidate(records["current"]) != 500 or verify_candidate(records["candidate"]) != 500:
        raise ValueError("Both reviewed comparison models must be complete approved 500-step exports")
    models = {
        role: {
            "run_name": record["plan"]["run_name"],
            "provenance_sha256": file_sha(path),
            "review_file": str(path.resolve()),
            "review_schema": 1 if role == "current" else 2,
            "served_alias": "ledgerpe-" + role,
        }
        for role, record, path in (
            ("current", records["current"], current_review),
            ("candidate", records["candidate"], candidate_review),
        )
    }
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", entry["run_name"]) for entry in models.values()):
        raise ValueError("Model export run names must be safe lexical mount descendants")
    if models["current"]["provenance_sha256"] != "225f223116f35e66620451e1dbf28897d0b5b4af6b024890c537d25c0b8e5b17":
        raise ValueError("Current comparator must be the exact published mixed500 export")
    for record in records.values():
        if record["plan"]["output_volume"] != model_volume:
            raise ValueError("Model reviews describe a different private source Volume")
    protocol = read_record(protocol_file)
    if protocol.get("candidate_count") != 1 or protocol.get("candidate_id") != "ledgerpe-contrastive-500-v2":
        raise ValueError("Use the sealed one-candidate prospective protocol")
    protocol_sha = file_sha(protocol_file)
    if protocol_sha != STUDY_SHA256:
        raise ValueError("Prospective protocol differs from its preregistered immutable record")
    selection = read_record(selection_file) if selection_file else None
    phases = ["base", "current", "candidate"]
    if split == "test":
        if selection is None:
            raise ValueError("Final scoring requires a completed development selection seal")
        if selection.get("dev_manifest_sha256") != manifest_sha:
            raise ValueError("Final data differs from the full freeze bound by development selection")
        if not verify_selection(selection, models, protocol_sha):
            phases = ["base", "current"]
    elif selection is not None:
        raise ValueError("Development must not consume a final selection receipt")
    # Only a complete validated selection may precede opening confirmation fixtures.
    selected = verify_split_bundle(manifest_file, split)
    billing = billing_evidence(billing_file, workspace)
    billing_provenance = read_record(billing_file.parent / billing["provenance_file"])
    admission(billing, billing_provenance)
    base = read_record(base_review)
    if base.get("all_served_inventory_files_independently_matched") is not True or base.get("revision") != REVISION:
        raise ValueError("Require the independent pinned public-base integrity receipt")
    base_files = {
        name: {"bytes": row["recorded_bytes"], "sha256": row["recorded_sha256"]}
        for name, row in base["checks"].items()
    }
    limits = next(row for row in BUDGETS if row[0] == split)
    resources = dict(RESOURCES)
    resources["timeout"] = limits[3]
    expiry = billing["applicable_compute_credit_expires_at_utc"]
    if expiry is not None and datetime.fromisoformat(expiry) <= datetime.now(UTC) + timedelta(seconds=limits[3] + 600):
        raise ValueError("Known credit expiry must cover startup and the entire evaluation")
    plan = {
        "schema": 1,
        "benchmark_id": "ledgerpe-prospective-v2",
        "split": split,
        "run_name": run_name,
        "model": MODEL,
        "revision": REVISION,
        "image": IMAGE,
        "image_builder_version": "2025.06",
        "resources": resources,
        "global_seconds": limits[1],
        "per_model_seconds": limits[2],
        "bundle": str(bundle.resolve()),
        "input_inventory": input_inventory(bundle, selected),
        "dataset_verification": selected,
        "phases": phases,
        "models": models,
        "selection": selection,
        "selection_file": str(selection_file.resolve()) if selection_file else None,
        "protocol_file": str(protocol_file.resolve()),
        "protocol_sha256": protocol_sha,
        "base_review_file": str(base_review.resolve()),
        "base_review_sha256": file_sha(base_review),
        "base_inventory": base_files,
        "model_volume": model_volume,
        "output_volume": output_volume,
        "workspace": workspace,
        "billing_file": str(billing_file.resolve()),
        "billing_record": billing,
        "billing_provenance": billing_provenance,
        "billing_source_sha256": file_sha(Path(__file__).parents[1] / "ledgerpay/modal_billing.py"),
        "backend_source_sha256": file_sha(Path(__file__)),
        "max_artifact_bytes": 2 * 1024**3,
        "environment": {
            "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat:/inputs",
            "VLLM_SERVER_DEV_MODE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        "planning_credit_envelope_usd": 40,
        "provider_cash_cap_verified_by_API": False,
    }
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return plan


def build_report_writer():
    """Build a by-value copier for complete or interrupted private reports and their exact inventory."""

    def persist(run: Path, destination: Path, volume, plan: dict, complete: bool, filesystem: str, observed: dict):
        reports = run / "reports"
        if not reports.exists():
            return None
        if reports.is_symlink() or not reports.is_dir():
            raise ValueError("Private reports must be a regular directory")
        target = destination if complete else destination.with_name(destination.name + "-failed")
        if target.exists() or target.is_symlink():
            raise ValueError("Private reports destination already exists")
        files = {}
        for item in reports.rglob("*"):
            if item.is_symlink() or not (item.is_file() or item.is_dir()):
                raise ValueError("Report tree contains a symlink or special file")
            if item.is_file():
                relative = item.relative_to(reports).as_posix()
                if item.suffix not in {".json", ".log", ".txt"} or any(
                    part.startswith(".") for part in Path(relative).parts
                ):
                    raise ValueError("Private report tree contains an unexpected file")
                digest = hashlib.sha256()
                with item.open("rb") as stream:
                    while chunk := stream.read(1024**2):
                        digest.update(chunk)
                files[relative] = {"bytes": item.stat().st_size, "sha256": digest.hexdigest()}
        metadata = (
            json.dumps(
                {
                    "plan": plan,
                    "files": files,
                    "complete": complete,
                    "filesystem": filesystem,
                    "resource_preflight": observed,
                },
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
        if sum(row["bytes"] for row in files.values()) + len(metadata.encode()) > plan["max_artifact_bytes"]:
            raise ValueError("Private evaluation reports exceed their complete 2 GiB storage cap")
        shutil.copytree(reports, target)
        for name, record in files.items():
            item = target / name
            if item.is_symlink() or not item.is_file() or item.stat().st_size != record["bytes"]:
                raise ValueError("Private report changed during copy")
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                while chunk := stream.read(1024**2):
                    digest.update(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError("Private copied report differs from its source inventory")
        (target / "modal-provenance.json").write_text(metadata)
        volume.commit()
        return {"path": str(target), "files": files, "runtime_complete": complete}

    return persist


def make_worker(volume):
    verify_provenance = build_provenance_verifier()
    persist_reports = build_report_writer()
    persist_diagnostics = build_failure_writer(("train.log", "reports/summary.json", "resource-preflight.json"))

    def verify_files(root: Path, inventory: dict) -> None:
        actual = set()
        for item in root.rglob("*"):
            if item.is_symlink() or not (item.is_file() or item.is_dir()):
                raise ValueError("Runtime inputs contain a symlink or special file")
            if item.is_file():
                actual.add(item.relative_to(root).as_posix())
        if actual != set(inventory):
            raise ValueError("Runtime source/data allowlist differs from the reviewed plan")
        for name, record in inventory.items():
            item = root / name
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                while chunk := stream.read(1024**2):
                    digest.update(chunk)
            if item.stat().st_size != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise ValueError("Runtime source/data bytes differ from the reviewed plan")

    def worker(plan: dict) -> dict:
        unhashed = {key: value for key, value in plan.items() if key != "sha256"}
        if (
            hashlib.sha256(json.dumps(unhashed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            != plan["sha256"]
        ):
            raise ValueError("Worker requires the unchanged reviewed plan digest")
        record = plan["billing_record"]
        age = datetime.now(UTC) - datetime.fromisoformat(record["verified_at_utc"])
        if not timedelta(0) <= age <= timedelta(minutes=15) or record["net_spend_limit_usd"] != 0:
            raise ValueError("Worker admission requires fresh explicit zero-spend evidence")
        if plan["billing_provenance"]["pending_usage_reserve_usd"] < 60:
            raise ValueError("Worker admission must preserve the $60 pending reserve")
        run = Path("/tmp/ledgerpe-v2") / plan["run_name"]
        destination = Path("/reports") / plan["run_name"]
        if any(
            path.exists() or path.is_symlink()
            for path in (run, destination, destination.with_name(destination.name + "-failed"))
        ):
            raise ValueError("Use fresh local and durable run paths")
        run.mkdir(parents=True)
        created = False
        filesystem = "unverified"
        observed = {"verified": False}
        stage = "scratch_preflight"
        (run / "metadata.json").write_text(json.dumps({"status": "starting", "stage": stage}))
        try:
            mounts = []
            for line in Path("/proc/self/mountinfo").read_text().splitlines():
                fields, details = line.split(" - ", 1)
                mount = Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), fields.split()[4]))
                if run.resolve().is_relative_to(mount):
                    mounts.append((len(mount.parts), details.split()[0]))
            filesystem = max(mounts)[1] if mounts else "unknown"
            if filesystem.startswith(("fuse", "nfs")) or filesystem in {
                "unknown",
                "tmpfs",
                "cifs",
                "9p",
                "ceph",
                "squashfs",
                "autofs",
            }:
                raise ValueError("Evaluation requires local ephemeral scratch")
            if shutil.disk_usage(run).free < 180 * 1024**3:
                raise ValueError("Evaluation requires 180 GiB free local scratch")
            stage = "runtime_inputs"
            (run / "metadata.json").write_text(json.dumps({"status": "running", "stage": stage}))
            verify_files(Path("/inputs"), plan["input_inventory"])
            stage = "resource_preflight"
            (run / "metadata.json").write_text(json.dumps({"status": "running", "stage": stage}))
            memory = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    memory["host_available_bytes"] = int(line.split()[1]) * 1024
            limit = Path("/sys/fs/cgroup/memory.max")
            current = Path("/sys/fs/cgroup/memory.current")
            available = memory.get("host_available_bytes", 0)
            if limit.is_file() and current.is_file() and limit.read_text().strip().isdigit():
                memory["cgroup_limit_bytes"] = int(limit.read_text())
                memory["cgroup_current_bytes"] = int(current.read_text())
                available = min(available, memory["cgroup_limit_bytes"] - memory["cgroup_current_bytes"])
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            rows = [row.strip().split(", ") for row in gpu.stdout.splitlines() if row.strip()]
            observed = {"filesystem": filesystem, "ram": memory, "available_ram_bytes": available, "gpu": rows}
            (run / "resource-preflight.json").write_text(json.dumps(observed, sort_keys=True))
            if available < 96 * 1024**3:
                raise ValueError("Evaluation requires 96 GiB free physical/cgroup RAM")
            if len(rows) != 1 or "H200" not in rows[0][0] or int(rows[0][1]) < 140000 or int(rows[0][2]) < 130000:
                raise ValueError("Evaluation requires one healthy unoccupied H200")
            stage = "model_provenance"
            (run / "metadata.json").write_text(json.dumps({"status": "running", "stage": stage}))
            for role in plan["phases"]:
                if role != "base":
                    entry = plan["models"][role]
                    verify_provenance(
                        Path("/merged") / entry["run_name"] / "provenance.json",
                        Path("/merged"),
                        entry["provenance_sha256"],
                    )
            (run / "plan.json").write_text(json.dumps(plan, sort_keys=True))
            environment = {
                key: value
                for key, value in os.environ.items()
                if not re.search("TOKEN|SECRET|API_KEY|CREDIT_CODE", key)
            }
            environment.update(
                plan["environment"], NO_PROXY="127.0.0.1,localhost,::1", no_proxy="127.0.0.1,localhost,::1"
            )
            command = [
                "python3",
                "-m",
                "competition.ledgerpe_evaluation.runtime",
                "--plan",
                str(run / "plan.json"),
                "--expected-plan-sha256",
                plan["sha256"],
                "--inputs",
                "/inputs",
                "--output",
                str(run / "reports"),
                "--scratch",
                str(run / "scratch"),
            ]
            stage = "prospective_runtime"
            (run / "metadata.json").write_text(json.dumps({"status": "running", "stage": stage}))
            with (run / "train.log").open("wb") as log:
                subprocess.run(
                    command,
                    cwd="/inputs",
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=plan["global_seconds"] + 30,
                    check=True,
                )
            summary = json.loads((run / "reports/summary.json").read_text())
            if summary.get("status") != "complete" or summary.get("comparison_complete") is not True:
                raise ValueError("Runtime did not complete every sealed model phase")
            created = True
        finally:
            error = sys.exc_info()[0]
            (run / "metadata.json").write_text(
                json.dumps(
                    {
                        "status": "complete" if created else "failed",
                        "stage": stage,
                        "error_type": error.__name__ if error else None,
                    }
                )
            )
            artifact_error = None
            try:
                persist_reports(run, destination, volume, plan, created, filesystem, observed)
            except BaseException as exc:
                artifact_error = exc
            if not created or artifact_error is not None:
                try:
                    persist_diagnostics(
                        run, destination, volume, artifact_error or RuntimeError("Prospective runtime failed")
                    )
                except BaseException as exc:
                    if artifact_error is None:
                        artifact_error = exc
            if artifact_error is not None:
                raise artifact_error
        return {
            "status": "complete",
            "comparison_complete": True,
            "path": str(destination),
            "plan_sha256": plan["sha256"],
        }

    return worker


def submit(plan: dict, expected: str) -> dict:
    actual = build_plan(
        Path(plan["bundle"]),
        plan["run_name"],
        plan["split"],
        plan["model_volume"],
        plan["output_volume"],
        Path(plan["models"]["current"]["review_file"]),
        Path(plan["models"]["candidate"]["review_file"]),
        Path(plan["base_review_file"]),
        Path(plan["protocol_file"]),
        Path(plan["billing_file"]),
        plan["workspace"],
        Path(plan["selection_file"]) if plan["selection_file"] else None,
    )
    if actual != plan or actual["sha256"] != expected:
        raise ValueError("Submission requires the complete unchanged reviewed plan")
    plan = actual
    if not all(os.environ.get(name) for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")):
        raise ValueError("Modal authentication must come from the secure environment")
    import modal  # noqa: PLC0415 -- optional remote provider SDK.

    if modal.__version__ != "1.7.0":
        raise ValueError("Use the reviewed Modal SDK 1.7.0")
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != plan["workspace"]:
        raise ValueError("Authenticated Modal workspace differs from the billing evidence")
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
    with tempfile.TemporaryDirectory(prefix="ledgerpe-v2-inputs-") as temporary:
        staged = Path(temporary)
        for name, record in plan["input_inventory"].items():
            target = staged / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(plan["bundle"]) / name, target)
            if target.stat().st_size != record["bytes"] or file_sha(target) != record["sha256"]:
                raise ValueError("Runtime input changed during staging")
        app = modal.App("ledgerpe-v2-" + plan["run_name"])
        image = (
            modal.Image.from_registry(IMAGE, platform="linux/amd64")
            .entrypoint([])
            .run_commands(
                'if ! command -v python >/dev/null 2>&1; then ln -s "$(command -v python3)" /usr/local/bin/python; fi',
                "python3 -m pip install --no-cache-dir 'modal==1.7.0'",
            )
            .env(plan["environment"])
            .add_local_dir(staged, "/inputs", copy=False)
        )
        source = modal.Volume.from_name(plan["model_volume"], create_if_missing=False, version=2)
        output = modal.Volume.from_name(plan["output_volume"], create_if_missing=True, version=2)
        function = app.function(
            image=image,
            volumes={"/merged": source.with_mount_options(read_only=True), "/reports": output},
            **plan["resources"],
        )(make_worker(output))
        admission(billing_evidence(Path(plan["billing_file"]), plan["workspace"]), plan["billing_provenance"])
        with app.run():
            return function.remote(plan)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "current-review", "candidate-review", "base-review", "protocol", "billing-evidence"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("run-name", "model-volume", "output-volume", "workspace"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--expected-plan-sha256")
    args = parser.parse_args()
    try:
        plan = build_plan(
            args.bundle,
            args.run_name,
            args.split,
            args.model_volume,
            args.output_volume,
            args.current_review,
            args.candidate_review,
            args.base_review,
            args.protocol,
            args.billing_evidence,
            args.workspace,
            args.selection,
        )
        if not args.dry_run and not args.expected_plan_sha256:
            raise ValueError("Execution requires the reviewed plan hash")
        result = {"dry_run": True, "plan": plan} if args.dry_run else submit(plan, args.expected_plan_sha256)
        sys.stdout.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
        return 0
    except Exception as exc:
        sys.stderr.write("Prospective evaluation failed: " + type(exc).__name__ + "; inspect private diagnostics\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
