"""Plan or submit a private CPU-only stock Halo streaming checkpoint merge."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from competition.ledgerpay.modal_billing import SCOPE as MIXED_BILLING_SCOPE
from competition.ledgerpay.modal_smoke import IMAGE, billing_evidence, build_failure_writer
from competition.ledgerpay.run_smoke import bundle_inventory
from competition.ledgerpay.serve_evaluate import build_aligned_training_validator
from competition.ledgerpay.training_preflight import MODEL, REVISION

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


def build_training_reader():
    """Bind an aligned checkpoint to reviewed completion, recipe and native-mask evidence."""
    validate = build_aligned_training_validator()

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
) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", run_name):
        raise ValueError("Invalid export run name")
    if source_volume == output_volume or any(
        not re.fullmatch(r"[\w.-]{1,64}", name, re.ASCII) for name in (source_volume, output_volume)
    ):
        raise ValueError("Use distinct named private source and output Volumes")
    if method not in ("sft", "sft-aligned"):
        raise ValueError("Export method must be sft or sft-aligned")
    if method == "sft" and (source_run is not None or training_review is not None):
        raise ValueError("Legacy SFT20 export does not accept aligned training options")
    training = None
    source_checkpoint = f"/source{SOURCE_CHECKPOINT}"
    if method == "sft-aligned":
        if (
            not isinstance(source_run, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", source_run)
            or training_review is None
        ):
            raise ValueError("Aligned export requires a reviewed source run and training evidence directory")
        training = build_training_reader()(training_review, source_run)
        source_checkpoint = f"/source/{source_run}/checkpoint-{training['recipe']['max_steps']}"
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
            expected_step=training["recipe"]["max_steps"],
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
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return plan


def make_export_worker(volume):
    inspect_checkpoint, inspect_merged = build_checkpoint_reader(), build_merged_reader()
    inspect_training = build_training_reader()
    persist_failure = build_failure_writer()

    def worker(plan: dict) -> dict:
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
            if (
                plan.get("method") == "sft-aligned"
                and inspect_training(checkpoint.parent, plan["source_run"], trusted_mount=Path("/source"))
                != plan["training_provenance"]
            ):
                raise ValueError("Source training evidence differs from the reviewed provenance")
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
                ["python", "-c", probe, str(checkpoint), str(run), str(plan.get("expected_step", 20))],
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
            if type(checkpoint_metadata.get("global_step")) is not int or checkpoint_metadata[
                "global_step"
            ] != plan.get("expected_step", 20):
                raise ValueError("Export checkpoint step differs from the reviewed recipe")
            (run / "metadata.json").write_text(json.dumps({"status": "merge", "training_verified": False}))
            with (run / "train.log").open("wb") as log:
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
            provenance_json = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
            state = (checkpoint / "trainer_state.json").read_bytes()
            size = (
                sum(value["bytes"] for value in result["files"].values()) + len(provenance_json.encode()) + len(state)
            )
            if size > plan["max_durable_artifact_bytes"]:
                raise ValueError("Merged artifacts exceed the 64 GiB storage budget")
            destination.mkdir(parents=True)
            created = True
            shutil.copytree(merged, destination / "merged")
            (destination / "checkpoint-metadata.json").write_bytes(state)
            (destination / "provenance.json").write_text(provenance_json)
            volume.commit()
            return {
                "structural_verified": True,
                "serving_verified": False,
                "volume": plan["output_volume"],
                "path": f"/{plan['run_name']}",
            }
        except Exception as exc:
            try:
                if created:
                    shutil.rmtree(destination)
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
        )(make_export_worker(output))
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
