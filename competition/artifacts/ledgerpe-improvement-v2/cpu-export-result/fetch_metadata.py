"""Read and validate six required metadata files and optional bounded logs from one completed private contrastive export."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from competition.ledgerpay.training_review_v2 import verify_arithmetic_sidecars, verify_candidate

WORKSPACE = "dylanmoraes1502"
VOLUME_NAME = "ledgerpay-private-exports"
VOLUME_ID = "vo-tafSBVnxUssquIv4PoawNB"
NAMES = (
    "provenance.json",
    "checkpoint-metadata.json",
    "arithmetic-audit.json",
    "arithmetic-source-preflight.json",
    "pre-arithmetic-provenance.json",
    "merged/model.safetensors.index.json",
)
OPTIONAL_LOGS = ("train.log", "arithmetic-audit.log")
RUN = "/ledgerpe-contrastive-500-v2-export-r1"
PLAN_SHA256 = "954d64aee54dea692cca6a559508d7bdd5954dab7bfab322a710cb46530f16ec"
PLAN_FILE_SHA256 = "db907122fb24ccbb09d7b16d934545128a5cbb41024d5da3c8c01e63c06abfff"
REVIEW_SOURCE_SHA256 = "a7fd8f75b03560a3ff120b961ca9b00134eeede454f7fc83b6c29b0d7259e92b"
FILE_CAP = 8 * 1024**2
TOTAL_CAP = 16 * 1024**2


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def reviewed_plan(path):
    raw = path.read_bytes()
    if not 0 < len(raw) <= FILE_CAP:
        raise ValueError("Reviewed export plan exceeds the metadata bound")
    document = json.loads(raw)
    plan = document.get("plan", document)
    if not isinstance(plan, dict):
        raise ValueError("Reviewed plan must be a JSON object")
    canonical = {key: value for key, value in plan.items() if key != "sha256"}
    if (
        digest(raw) != PLAN_FILE_SHA256
        or plan.get("sha256") != PLAN_SHA256
        or plan.get("sha256") != digest(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode())
        or type(plan.get("expected_step")) is not int
        or plan["expected_step"] != 500
        or plan.get("method") != "sft-aligned"
        or plan.get("run_name") != RUN.lstrip("/")
        or plan.get("source_run") != "ledgerpe-contrastive-500-v2"
        or plan.get("source_checkpoint") != "/source/ledgerpe-contrastive-500-v2/checkpoint-500"
        or plan.get("training_review_contract") != "schema2-train-only-v1"
        or plan.get("training_review_source_sha256") != REVIEW_SOURCE_SHA256
        or digest(Path(sys.modules[verify_candidate.__module__].__file__).read_bytes()) != REVIEW_SOURCE_SHA256
        or plan.get("output_volume") != VOLUME_NAME
        or plan.get("workspace") != WORKSPACE
        or plan.get("arithmetic_audit", {}).get("required") is not True
    ):
        raise ValueError("Reviewed plan does not bind this exact contrastive export and required arithmetic proof")
    return plan, digest(raw)


def completion_callback(path, run):
    raw = path.read_bytes()
    if not 0 < len(raw) <= 4096:
        raise ValueError("Completion callback is missing or too large")
    callback = json.loads(raw)
    if (
        callback.get("path") != run
        or callback.get("volume") != VOLUME_NAME
        or callback.get("structural_verified") is not True
        or callback.get("arithmetic_verified") is not True
        or callback.get("serving_verified") is not False
        or callback.get("numerical_forward_equivalence_established") is not False
    ):
        raise ValueError("A complete matching export callback is required before metadata access")
    return digest(raw)


def select_entries(volume, run):
    entries = {}
    wanted = {run.lstrip("/") + "/" + name: name for name in (*NAMES, *OPTIONAL_LOGS)}
    for directory in (run, run + "/merged"):
        count = 0
        for entry in volume.iterdir(directory, recursive=False):
            count += 1
            if count > 128:
                raise ValueError("Export metadata directory listing exceeds its entry bound")
            relative = entry.path.lstrip("/")
            if relative not in wanted:
                continue
            name = wanted[relative]
            if (
                name in entries
                or int(entry.type) != 1
                or type(entry.size) is not int
                or not 0 < entry.size <= FILE_CAP
            ):
                raise ValueError("Selected export metadata must be a bounded unique regular file")
            entries[name] = entry
    if not set(NAMES) <= set(entries) or sum(entry.size for entry in entries.values()) > TOTAL_CAP:
        raise ValueError("Export must contain all six bounded metadata files")
    return entries


def validate_download(root, plan):
    provenance = json.loads((root / "provenance.json").read_text())
    if provenance.get("plan") != plan:
        raise ValueError("Whole remote export plan differs from the explicit reviewed plan")
    if verify_candidate(provenance) != 500:
        raise ValueError("Validated training recipe has a different checkpoint step")
    if (
        provenance.get("arithmetic_verified") is not True
        or provenance.get("merged", {}).get("structural_verified") is not True
    ):
        raise ValueError("Completed structural and required arithmetic proof are missing")
    state_raw = (root / "checkpoint-metadata.json").read_bytes()
    expected_state = plan["checkpoint_inventory"]["files"]["trainer_state.json"]
    state = json.loads(state_raw)
    if (
        len(state_raw) != expected_state["bytes"]
        or digest(state_raw) != expected_state["sha256"]
        or type(state.get("global_step")) is not int
        or state["global_step"] != 500
    ):
        raise ValueError("Checkpoint metadata differs from the reviewed trainer state")
    verify_arithmetic_sidecars(root / "provenance.json", provenance, root / "merged")
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed-plan", type=Path, required=True)
    parser.add_argument("--completion-callback", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, default=Path("/tmp"))
    args = parser.parse_args(argv)
    local = args.local_root.resolve(strict=True)
    run = RUN
    output = local / "ledgerpe-contrastive-500-v2-export-r1-metadata"
    canonical = local / "ledgerpe-contrastive-500-v2-export-provenance.json"
    callback = args.completion_callback
    plan, plan_file_sha = reviewed_plan(args.reviewed_plan)
    callback_sha = completion_callback(callback, run)
    if output.exists() or output.is_symlink() or canonical.exists() or canonical.is_symlink():
        raise ValueError("Metadata output and canonical provenance must be new paths")
    import modal  # noqa: PLC0415 - optional authenticated SDK, only used by explicit execution.

    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != WORKSPACE:
        raise ValueError("Authenticated workspace differs from the fixed private workspace")
    volume = modal.Volume.from_name(VOLUME_NAME, environment_name="main", create_if_missing=False, version=2)
    volume.hydrate()
    if volume.object_id != VOLUME_ID:
        raise ValueError("Private export Volume identity changed")
    entries = select_entries(volume, run)
    stage = Path(tempfile.mkdtemp(prefix="ledgerpe-contrastive-500-v2-metadata-stage-", dir=local))
    files = {}
    try:
        total = 0
        for name in (*NAMES, *OPTIONAL_LOGS):
            if name not in entries:
                continue
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            size, hash_state = 0, hashlib.sha256()
            with target.open("xb") as stream:
                for chunk in volume.read_file(run + "/" + name):
                    size += len(chunk)
                    total += len(chunk)
                    if size > entries[name].size or size > FILE_CAP or total > TOTAL_CAP:
                        raise ValueError("Streamed metadata exceeded its declared size or download budget")
                    hash_state.update(chunk)
                    stream.write(chunk)
            if size != entries[name].size:
                raise ValueError("Metadata stream size differs from its reviewed directory entry")
            files[name] = {"bytes": size, "sha256": hash_state.hexdigest()}
        validate_download(stage, plan)
        if (
            reviewed_plan(args.reviewed_plan) != (plan, plan_file_sha)
            or completion_callback(callback, run) != callback_sha
        ):
            raise ValueError("Reviewed plan or completion callback changed during metadata access")
        receipt = {
            "schema": 1,
            "scope": "six required bounded export metadata files and at most two optional logs; no weight reads",
            "required_files": list(NAMES),
            "optional_logs_present": [name for name in OPTIONAL_LOGS if name in files],
            "optional_logs_absent": [name for name in OPTIONAL_LOGS if name not in files],
            "absence_note": "Success exports need not persist worker logs; no logs are invented",
            "training_review_contract": "schema2-train-only-v1",
            "training_review_source_sha256": REVIEW_SOURCE_SHA256,
            "steps": 500,
            "run": run,
            "volume_id": VOLUME_ID,
            "workspace": WORKSPACE,
            "environment": "main",
            "plan_sha256": plan["sha256"],
            "reviewed_plan_file_sha256": plan_file_sha,
            "completion_callback_sha256": callback_sha,
            "metadata_validation_passed": True,
            "files": files,
            "total_bytes": total,
            "model_weights_downloaded": False,
        }
        (stage / "download-review.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        temporary = stage / "canonical-provenance.tmp"
        temporary.write_bytes((stage / "provenance.json").read_bytes())
        stage.chmod(0o755)
        os.rename(stage, output)
        os.link(output / temporary.name, canonical)
        (output / temporary.name).unlink()
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    sys.stdout.write(
        json.dumps(
            {
                "metadata_validation_passed": True,
                "steps": 500,
                "files": len(files),
                "bytes": total,
                "output": str(output),
                "canonical": str(canonical),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"Export metadata validation failed: {type(exc).__name__}; no canonical success was issued\n")
        raise SystemExit(1) from None
