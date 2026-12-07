"""Review and copy schema2 TRAIN-only aligned candidates without changing the published schema1 runtime."""

import hashlib
import json
import re
import shutil
from pathlib import Path

from competition.ledgerpay.merge_report import validate_arithmetic_report
from competition.ledgerpay.training_preflight import ALIGNED_EXPORT_STEPS, MODEL, REVISION

CONTRACT = "schema2-train-only-v1"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _volume_descendant(path: Path, trusted_mount: Path) -> Path:
    if (
        not path.is_absolute()
        or not trusted_mount.is_absolute()
        or ".." in path.parts
        or ".." in trusted_mount.parts
        or not path.is_relative_to(trusted_mount)
        or path == trusted_mount
    ):
        raise ValueError("Merged inputs must be lexical descendants of the trusted Volume mount")
    current = trusted_mount
    for component in path.relative_to(trusted_mount).parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("Merged input contains a symlink below the trusted Volume mount")
    canonical_mount, canonical = trusted_mount.resolve(strict=True), path.resolve(strict=True)
    if canonical == canonical_mount or not canonical.is_relative_to(canonical_mount):
        raise ValueError("Merged input escapes the trusted Volume mount")
    return canonical


def build_training_validator():
    """Return one pure, by-value validator shared by aligned export and serving review."""
    model, revision, approved_steps = MODEL, REVISION, ALIGNED_EXPORT_STEPS
    base_pins = {
        "test": "ef580c35c0ec5ddcaa21a261d2f469c57e9219d1be6767c95a240f1d0c548807",
        "train": "7c7106d76d35d336e374f56ac13e67fffa725cafa739625913b6017b1253302f",
    }
    base_source = "7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f"

    def validate(reviewed: dict, source_run: str) -> dict:
        if (
            not isinstance(reviewed, dict)
            or set(reviewed) != {"files", "metadata", "recipe", "alignment_proof", "alignment_manifest"}
            or any(not isinstance(value, dict) for value in reviewed.values())
            or not isinstance(source_run, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", source_run)
        ):
            raise ValueError("Aligned review must identify the complete typed training evidence and source run")
        names = {"metadata.json", "smoke.yaml", "alignment-proof.json", "alignment-manifest.json"}
        if set(reviewed["files"]) != names:
            raise ValueError("Aligned review must inventory exactly four training sidecars")
        for entry in reviewed["files"].values():
            if (
                not isinstance(entry, dict)
                or set(entry) != {"bytes", "sha256"}
                or type(entry["bytes"]) is not int
                or not 0 < entry["bytes"] <= 4 * 1024**2
                or not isinstance(entry["sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            ):
                raise ValueError("Aligned training sidecar inventory has an invalid size or digest")
        files = reviewed["files"]
        metadata, recipe = reviewed["metadata"], reviewed["recipe"]
        proof, manifest = reviewed["alignment_proof"], reviewed["alignment_manifest"]
        steps = recipe.get("max_steps")
        if type(steps) is not int or steps not in approved_steps:
            raise ValueError("Aligned export requires an approved integer SFT step count")
        expected = {
            "model_name_or_path": model,
            "model_revision": revision,
            "max_steps": steps,
            "test_size": None,
            "force_chat_template": True,
            "train_on_last_assistant_only": True,
            "train_on_completions_only": True,
            "assistant_message_template": "<|turn>model\n<|channel>thought\n<channel|>",
            "report_to": "none",
            "push_to_hub": False,
            "trust_remote_code": False,
            "lora_r": 16,
            "use_peft": True,
            "bf16": True,
            "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        }
        if any(
            recipe.get(key) != value or type(recipe.get(key)) is not type(value) for key, value in expected.items()
        ):
            raise ValueError("Aligned export requires the pinned approved-step SFT recipe")
        output = Path(recipe.get("output_dir", ""))
        template = Path(recipe.get("chat_template", ""))
        if output.name != "checkpoints" or output.parent.name != source_run or template.name != "gemma-aligned.jinja":
            raise ValueError("Aligned recipe must identify the reviewed source run and template")
        launch = ["halo", "launch", "sft", str(output.parent / "smoke.yaml"), "-n", "1"]
        if (
            metadata.get("status") != "complete"
            or metadata.get("training_verified") is not True
            or metadata.get("method") != "sft-aligned"
            or type(metadata.get("steps")) is not int
            or metadata["steps"] != recipe["max_steps"]
            or metadata.get("commands")
            != [launch, [*launch, f"--resume_from_checkpoint={output / f'checkpoint-{steps - 1}'}"]]
            or metadata.get("alignment_runtime_proof") != proof
        ):
            raise ValueError("Aligned training completion or resume provenance is invalid")
        splits = manifest.get("splits", {})
        if set(splits) != {"train", "test"}:
            raise ValueError("Aligned manifest must contain exactly train and test")
        counts, case_ids = {}, set()
        for name, split in splits.items():
            ids, hashes = split.get("case_ids"), split.get("source_row_sha256")
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(value, str) and value for value in ids)
                or len(set(ids)) != len(ids)
                or case_ids.intersection(ids)
                or type(split.get("case_count")) is not int
                or split["case_count"] != len(ids)
                or type(split.get("row_count")) is not int
                or split["row_count"] < len(ids)
                or not isinstance(hashes, dict)
                or set(hashes) != set(ids)
                or not all(
                    isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()
                )
            ):
                raise ValueError("Aligned manifest split identity is invalid")
            counts[name] = split["row_count"]
            case_ids.update(ids)
        if (
            type(manifest.get("schema")) is not int
            or manifest["schema"] != 2
            or manifest.get("model") != model
            or manifest.get("revision") != revision
            or manifest.get("datasets_version") != "5.0.1"
            or type(manifest.get("split_seed")) is not int
            or manifest["split_seed"] != 42
            or type(manifest.get("validation_cases")) is not int
            or manifest["validation_cases"] != splits["test"]["case_count"]
            or manifest.get("pristine_template_sha256")
            != "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
            or type(proof.get("schema")) is not int
            or proof["schema"] != 1
            or any(
                proof.get(key) is not True
                for key in (
                    "case_disjoint",
                    "production_and_training_prefix_byte_and_token_equal",
                    "historical_turns_unchanged",
                )
            )
            or proof.get("split_case_counts") != {name: split["case_count"] for name, split in splits.items()}
            or proof.get("passed") is not True
            or proof.get("supervision_contract") != "native_final_assistant_marker_json_terminator"
            or type(proof.get("decision_rows")) is not int
            or proof["decision_rows"] != sum(counts.values())
            or proof.get("split_row_counts") != counts
            or metadata.get("preflight", {}).get("dataset", {}).get("row_count") != sum(counts.values())
            or metadata.get("preflight", {}).get("dataset", {}).get("split_row_counts") != counts
        ):
            raise ValueError("Aligned manifest or actual runtime mask proof is invalid")
        common_keys = {
            "schema",
            "model",
            "revision",
            "datasets_version",
            "source_sha256",
            "split_seed",
            "validation_cases",
            "template_sha256",
            "pristine_template_sha256",
            "tokenizer_files",
            "splits",
        }
        if (
            set(manifest)
            != common_keys | {"base_case_count", "base_source_sha256", "train_only_groups", "split_contract"}
            or type(manifest.get("base_case_count")) is not int
            or manifest["base_case_count"] != 1079
            or manifest.get("base_source_sha256") != base_source
            or manifest.get("split_contract") != "base_seed42_validation_unchanged_supplemental_train_only"
            or manifest["validation_cases"] != 216
            or splits["train"]["case_count"] != 1103
            or splits["test"]["case_count"] != 216
        ):
            raise ValueError("Schema2 review requires the fixed base split and 240 TRAIN-only cases")
        for name, count, rows in (("train", 863, 2011), ("test", 216, 507)):
            ids = splits[name]["case_ids"][:count]
            base = {
                "case_ids": ids,
                "case_count": count,
                "row_count": rows,
                "source_row_sha256": {case_id: splits[name]["source_row_sha256"][case_id] for case_id in ids},
            }
            if (
                hashlib.sha256(json.dumps(base, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                != base_pins[name]
            ):
                raise ValueError("Schema2 base case order or canonical row hashes differ from the original split")
        groups = manifest.get("train_only_groups")
        extras = splits["train"]["case_ids"][863:]
        if not isinstance(groups, dict) or len(groups) != 120:
            raise ValueError("Schema2 review requires exactly 120 complete TRAIN-only groups")
        members = []
        for group_id, ids in groups.items():
            if (
                not isinstance(group_id, str)
                or not group_id
                or not isinstance(ids, list)
                or len(ids) != 2
                or any(not isinstance(value, str) or not value for value in ids)
            ):
                raise ValueError("Schema2 groups require two ordered case IDs")
            members.extend(ids)
        if (
            len(set(members)) != 240
            or set(members) != set(extras)
            or {tuple(ids) for ids in groups.values()}
            != {tuple(extras[index : index + 2]) for index in range(0, 240, 2)}
            or counts["test"] != 507
            or counts["train"] < 2011 + 240
        ):
            raise ValueError("Schema2 groups must cover only adjacent supplemental TRAIN cases")
        source = metadata.get("source", {})
        source_files = source.get("files", {})
        if (
            source.get("sha256")
            != hashlib.sha256(json.dumps(source_files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        ):
            raise ValueError("Aligned source inventory digest is invalid")
        bindings = {
            "alignment-manifest.json": files["alignment-manifest.json"]["sha256"],
            "source-trajectories.jsonl": manifest.get("source_sha256"),
            "gemma-aligned.jinja": manifest.get("template_sha256"),
        }
        tokenizer = manifest.get("tokenizer_files", {})
        if set(tokenizer) != {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"} or (
            tokenizer.get("chat_template.jinja") != manifest["pristine_template_sha256"]
        ):
            raise ValueError("Aligned pinned tokenizer identity is invalid")
        for digest in [*bindings.values(), *tokenizer.values()]:
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Aligned evidence requires complete SHA256 hashes")
        if any(source_files.get(name, {}).get("sha256") != digest for name, digest in bindings.items()):
            raise ValueError("Aligned source inventory differs from the manifest")
        config_digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        verifier = source_files.get("competition/ledgerpay/training_alignment.py", {}).get("sha256")
        if (
            proof.get("gpu_config_sha256") != config_digest
            or not isinstance(verifier, str)
            or not re.fullmatch(r"[0-9a-f]{64}", verifier)
            or proof.get("verifier_sha256") != verifier
        ):
            raise ValueError("Actual alignment proof is not bound to the reviewed recipe and verifier source")
        proof_assets = proof.get("tokenizer_files")
        if (
            not isinstance(proof_assets, dict)
            or not set(tokenizer) <= set(proof_assets)
            or set(proof_assets) - set(tokenizer) not in (set(), {"config.json"})
            or any(proof_assets.get(name) != digest for name, digest in tokenizer.items())
            or (
                "config.json" in proof_assets
                and proof_assets["config.json"] != "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3"
            )
        ):
            raise ValueError("Actual alignment proof tokenizer assets differ from the pinned training manifest")
        for name, batch_size in (("production_batch", 1), ("padding_batch", 4)):
            batch = proof.get(name)
            if (
                not isinstance(batch, dict)
                or batch.get("passed") is not True
                or type(batch.get("batch_size")) is not int
                or batch["batch_size"] != batch_size
                or type(batch.get("decision_rows")) is not int
                or batch["decision_rows"] != sum(counts.values())
                or type(batch.get("ownership_mismatches")) is not int
                or batch["ownership_mismatches"] != 0
            ):
                raise ValueError("Actual production and padding mask proofs must cover every row without mismatches")
        return reviewed

    return validate


def verify_required_arithmetic(provenance: dict) -> dict | None:
    """Validate the source pin and required report without loading model tensors."""
    plan = provenance.get("plan", {})
    required = plan.get("arithmetic_audit")
    if required is None:
        raise ValueError("Schema2 candidate requires arithmetic verification")
    if not isinstance(required, dict) or type(required.get("required")) is not bool:
        raise ValueError("Arithmetic requirement must be an explicit boolean")
    if required["required"] is False:
        raise ValueError("Schema2 candidate requires arithmetic verification")
    training = build_training_validator()(plan.get("training_provenance"), plan.get("source_run"))
    expected_step = training["recipe"]["max_steps"]
    checkpoint_step = provenance.get("source_checkpoint", {}).get("global_step")
    if (
        type(plan.get("expected_step")) is not int
        or plan["expected_step"] != expected_step
        or type(checkpoint_step) is not int
        or checkpoint_step != expected_step
    ):
        raise ValueError("Arithmetic report step differs from the validated aligned training recipe")
    validator = required.get("inputs", {}).get("validator", {})
    validator_path = Path(__file__).with_name("merge_report.py")
    if validator.get("sha256") != _sha(validator_path) or validator.get("bytes") != validator_path.stat().st_size:
        raise ValueError("Arithmetic report validator source differs from the reviewed export")
    audit = provenance.get("arithmetic_audit")
    if (
        provenance.get("status") != "complete"
        or provenance.get("arithmetic_verified") is not True
        or not isinstance(audit, dict)
        or audit.get("passed") is not True
        or audit.get("report_file") != "arithmetic-audit.json"
        or audit.get("structural_snapshot_file") != "pre-arithmetic-provenance.json"
        or audit.get("source_preflight_file") != "arithmetic-source-preflight.json"
    ):
        raise ValueError("A required arithmetic audit cannot be replaced by a structural or pre-audit snapshot")
    for field in ("report_sha256", "structural_snapshot_sha256", "source_preflight_sha256"):
        if not isinstance(audit.get(field), str) or not re.fullmatch(r"[0-9a-f]{64}", audit[field]):
            raise ValueError("Required arithmetic sidecars need complete raw-byte SHA256 receipts")
    try:
        receipt_sha = required["inputs"]["base_integrity_review"]["sha256"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Required arithmetic audit must bind the reviewed public-base receipt") from exc
    return validate_arithmetic_report(
        audit.get("report"),
        model=MODEL,
        revision=REVISION,
        checkpoint_step=expected_step,
        base_receipt_sha256=receipt_sha,
        structural_snapshot_sha256=audit["structural_snapshot_sha256"],
    )


def verify_arithmetic_sidecars(
    provenance_path: Path, provenance: dict, source: Path, trusted_mount: Path | None = None
) -> None:
    """Verify required audit sidecars and the tensor-key index before any weight file copy."""
    report = verify_required_arithmetic(provenance)
    if report is None:
        return
    audit = provenance["arithmetic_audit"]
    documents = {}
    for kind in ("report", "structural_snapshot", "source_preflight"):
        path = provenance_path.parent / audit[kind + "_file"]
        if trusted_mount is not None:
            path = _volume_descendant(path, trusted_mount.resolve(strict=True))
        if (
            path.is_symlink()
            or path.resolve() != path
            or not path.is_file()
            or not 0 < path.stat().st_size <= 10_000_000
        ):
            raise ValueError("Required arithmetic sidecar path or raw-byte hash differs from the reviewed export")
        with path.open("rb") as stream:
            raw = stream.read(10_000_001)
        if not 0 < len(raw) <= 10_000_000 or hashlib.sha256(raw).hexdigest() != audit[kind + "_sha256"]:
            raise ValueError("Required arithmetic sidecar raw-byte hash differs from the reviewed export")
        documents[kind] = json.loads(raw)
    snapshot, preflight = documents["structural_snapshot"], documents["source_preflight"]
    if (
        documents["report"] != report
        or not isinstance(snapshot, dict)
        or snapshot.get("status") != "structural_snapshot"
        or snapshot.get("purpose") != "pre_arithmetic_structural_snapshot"
        or snapshot.get("arithmetic_verified") is not False
        or "arithmetic_audit" in snapshot
        or any(snapshot.get(key) != provenance.get(key) for key in ("plan", "source_checkpoint", "merged"))
    ):
        raise ValueError("Arithmetic report or structural snapshot differs from the final reviewed export")
    if (
        not isinstance(preflight, dict)
        or type(preflight.get("schema")) is not int
        or preflight["schema"] != 1
        or preflight.get("purpose") != "merge_arithmetic_source_preflight"
        or preflight.get("status") != "source_identity_verified"
        or preflight.get("arithmetic_verified") is not False
        or preflight.get("numerical_forward_equivalence_established") is not False
        or preflight.get("source_identity") != report["source_identity"]
    ):
        raise ValueError("Arithmetic source preflight differs from the actual full audit implementation identity")
    index_path = source / "model.safetensors.index.json"
    expected = provenance.get("merged", {}).get("files", {}).get("model.safetensors.index.json", {})
    if (
        index_path.is_symlink()
        or not index_path.is_file()
        or index_path.stat().st_size != expected.get("bytes")
        or _sha(index_path) != expected.get("sha256")
    ):
        raise ValueError("Arithmetic tensor-key coverage must use the reviewed merged index")
    index = json.loads(index_path.read_text())
    if (
        not isinstance(index, dict)
        or not isinstance(index.get("weight_map"), dict)
        or set(index["weight_map"]) != {row["key"] for row in report["rows"]}
    ):
        raise ValueError("Arithmetic audit tensor keys differ from the reviewed merged model index")


def verify_candidate(provenance: dict) -> int:
    """Return the approved recipe step after validating completed aligned export provenance."""
    if not isinstance(provenance, dict) or not isinstance(provenance.get("plan"), dict):
        raise ValueError("Aligned candidate requires complete export provenance")
    plan = provenance["plan"]
    checkpoint = provenance.get("source_checkpoint", {})
    source_run = plan.get("source_run")
    training = build_training_validator()(plan.get("training_provenance"), source_run)
    expected_step = training["recipe"]["max_steps"]
    if (
        provenance.get("status") != "complete"
        or plan.get("model") != MODEL
        or plan.get("revision") != REVISION
        or plan.get("method") != "sft-aligned"
        or type(plan.get("expected_step")) is not int
        or plan["expected_step"] != expected_step
        or plan.get("source_checkpoint") != f"/source/{source_run}/checkpoint-{expected_step}"
        or plan.get("export_ready") is not True
        or not isinstance(checkpoint, dict)
        or checkpoint.get("passed") is not True
        or type(checkpoint.get("global_step")) is not int
        or checkpoint["global_step"] != expected_step
        or plan.get("aligned_validator_source_sha256") != _sha(Path(__file__).with_name("serve_evaluate.py"))
        or plan.get("training_review_contract") != CONTRACT
        or plan.get("training_review_source_sha256") != _sha(Path(__file__))
        or plan.get("arithmetic_audit", {}).get("required") is not True
    ):
        raise ValueError("Aligned candidate must match its reviewed approved-step recipe and checkpoint")
    expected_plan = {key: value for key, value in plan.items() if key != "sha256"}
    if (
        plan.get("sha256")
        != hashlib.sha256(json.dumps(expected_plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    ):
        raise ValueError("Aligned export plan digest is invalid")
    inventory = plan.get("checkpoint_inventory", {})
    files = inventory.get("files", {})
    if (
        not isinstance(files, dict)
        or not {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"} <= files.keys()
        or inventory.get("sha256") != hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    ):
        raise ValueError("Aligned candidate checkpoint review inventory is incomplete")
    for entry in files.values():
        if (
            not isinstance(entry, dict)
            or set(entry) != {"bytes", "sha256"}
            or type(entry["bytes"]) is not int
            or not 0 < entry["bytes"] <= 2 * 1024**3
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("Aligned candidate checkpoint inventory has an invalid size or digest")

    verify_required_arithmetic(provenance)
    return expected_step


def copy_verified_candidate(
    source: Path,
    provenance_path: Path,
    destination: Path,
    *,
    trusted_mount: Path | None = None,
) -> dict:
    """Copy only inventoried merged weights to local scratch and verify every copied byte."""
    if trusted_mount is not None:
        source = _volume_descendant(source, trusted_mount)
        provenance_path = _volume_descendant(provenance_path, trusted_mount)
    if provenance_path.is_symlink() or provenance_path.resolve() != provenance_path or not provenance_path.is_file():
        raise ValueError("Merged provenance must be a regular local file")
    provenance = json.loads(provenance_path.read_text())
    expected_step = verify_candidate(provenance)
    plan, merged = provenance.get("plan", {}), provenance.get("merged", {})
    files = merged.get("files", {})
    if (
        provenance.get("status") != "complete"
        or plan.get("model") != MODEL
        or plan.get("revision") != REVISION
        or merged.get("structural_verified") is not True
        or provenance.get("source_checkpoint", {}).get("passed") is not True
        or provenance.get("source_checkpoint", {}).get("global_step") != expected_step
        or not plan.get("checkpoint_inventory", {}).get("files")
        or not isinstance(files, dict)
        or not {"config.json", "model.safetensors.index.json", "tokenizer.json"} <= files.keys()
        or any(
            Path(name).name.startswith("adapter_") and name != "original_adapter_config/adapter_config.json"
            for name in files
        )
        or source.is_symlink()
        or source.resolve() != source
        or not source.is_dir()
        or destination.exists()
    ):
        raise ValueError("A complete stock-merged pinned Gemma model and checkpoint provenance are required")
    verify_arithmetic_sidecars(provenance_path, provenance, source, trusted_mount)
    sidecar = files.get("original_adapter_config/adapter_config.json")
    if sidecar is not None and sidecar != plan["checkpoint_inventory"]["files"].get("adapter_config.json"):
        raise ValueError("Original adapter configuration differs from the reviewed checkpoint")
    actual = set()
    for item in source.rglob("*"):
        if item.is_symlink() or not (item.is_file() or item.is_dir()):
            raise ValueError("Merged model contains a symlink or special file")
        if item.is_file():
            actual.add(str(item.relative_to(source)))
    if actual != set(files):
        raise ValueError("Merged file tree differs from the export inventory")
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") != "gemma4" or config.get("architectures") != ["Gemma4ForConditionalGeneration"]:
        raise ValueError("Merged architecture differs from the pinned Gemma model")
    total = 0
    for name, record in files.items():
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not isinstance(record, dict)
            or type(record.get("bytes")) is not int
            or record["bytes"] <= 0
            or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")))
        ):
            raise ValueError("Invalid merged file inventory entry")
        total += record["bytes"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < 2 * total + 10 * 1024**3:
        raise ValueError("Local scratch needs space for merged weights, the pinned base, and runtime outputs")
    destination.mkdir()
    for name, record in files.items():
        item, target = source / name, destination / name
        if item.stat().st_size != record["bytes"]:
            raise ValueError("Merged source size differs from export provenance")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)
        if target.stat().st_size != record["bytes"] or _sha(target) != record["sha256"]:
            raise ValueError("Copied merged weights differ from export provenance")
    return {
        "provenance_sha256": _sha(provenance_path),
        "export_provenance": provenance,
        "source_model": str(source),
        "source_provenance": str(provenance_path),
        "trusted_mount": str(trusted_mount) if trusted_mount is not None else None,
        "local_model": str(destination),
        "copied_files": files,
        "copied_bytes": total,
    }
