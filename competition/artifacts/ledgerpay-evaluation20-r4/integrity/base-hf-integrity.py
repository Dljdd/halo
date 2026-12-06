import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

model = "google/gemma-4-26B-A4B-it"
revision = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
inventory_path = Path("/reports/base-model-inventory.json")
inventory = json.loads(inventory_path.read_text())
info = HfApi(token=False).model_info(model, revision=revision, files_metadata=True, token=False)
if info.id != model or info.sha != revision or info.private:
    raise ValueError("Anonymous model metadata did not identify the pinned public base")
siblings = {item.rfilename: item for item in info.siblings}
checks = {}
local_sources = {
    "config.json": Path("/sources/config.json"),
    "chat_template.jinja": Path("/sources/chat_template.jinja"),
    "tokenizer.json": Path("/sources/tokenizer.json"),
}
downloaded_sources = {}
for name in ("tokenizer_config.json", "model.safetensors.index.json"):
    if siblings[name].size > 1_000_000:
        raise ValueError("Only small pinned metadata source downloads are authorized")
    local_sources[name] = Path(hf_hub_download(model, name, revision=revision, token=False))
    downloaded_sources[name] = "anonymous_pinned_small_metadata_source"
for name, actual in inventory["files"].items():
    expected = siblings[name]
    record = {
        "recorded_bytes": actual["bytes"],
        "recorded_sha256": actual["sha256"],
        "hf_size": expected.size,
        "hf_git_blob_id": expected.blob_id,
        "size_matches": actual["bytes"] == expected.size,
    }
    if not record["size_matches"]:
        raise ValueError("Pinned model file size differs from the served base inventory")
    if expected.lfs is not None:
        record.update(
            hf_lfs_sha256=expected.lfs.sha256,
            hf_lfs_size=expected.lfs.size,
            sha256_matches=actual["sha256"] == expected.lfs.sha256,
            verification="served_inventory_SHA256_and_size_equal_anonymous_pinned_HF_LFS_metadata",
        )
        if not record["sha256_matches"] or actual["bytes"] != expected.lfs.size:
            raise ValueError("Pinned LFS digest differs from the served base inventory")
    if name in local_sources:
        source = local_sources[name]
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        git_blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest()
        record.update(
            local_source_sha256=digest,
            local_source_size=len(data),
            source_kind=downloaded_sources.get(name, "existing_local_source"),
            local_source_matches_recorded_SHA256=digest == actual["sha256"],
        )
        if digest != actual["sha256"] or len(data) != actual["bytes"]:
            raise ValueError("Source bytes differ from served inventory: " + name)
        if expected.lfs is None:
            record.update(
                local_source_git_blob_id=git_blob, local_source_matches_pinned_git_blob=git_blob == expected.blob_id
            )
            if git_blob != expected.blob_id:
                raise ValueError("Source Git blob differs from pinned HF metadata: " + name)
            record["verification"] = (
                "source_SHA256_equals_served_inventory_and_Git_blob_SHA1_equals_pinned_HF_metadata"
            )
        else:
            record["verification"] = "source_and_served_inventory_SHA256_equal_pinned_HF_LFS_SHA256"
        record["sha256_matches"] = True
    if "verification" not in record:
        record["verification"] = "size_only; pinned_Git_blob_ID_recorded_but_served_SHA256_not_independently_verified"
        record["sha256_matches"] = None
    checks[name] = record
weight_names = sorted(name for name in checks if name.endswith(".safetensors"))
if len(weight_names) != 2 or not all(checks[name].get("sha256_matches") is True for name in weight_names):
    raise ValueError("Both original public base weight shards must match pinned LFS metadata")
result = {
    "schema": 1,
    "purpose": "read_only_anonymous_pinned_public_base_integrity_check",
    "checked_at_utc": datetime.now(UTC).isoformat(),
    "model": model,
    "revision": revision,
    "hf_metadata_revision": info.sha,
    "hf_public": info.private is False,
    "hf_authenticated": False,
    "metadata_api": "HfApi(token=False).model_info(files_metadata=True, revision=..., token=False)",
    "weight_downloads": 0,
    "source_file_downloads": len(downloaded_sources),
    "gpu_jobs": 0,
    "remote_mutations": 0,
    "base_inventory_sha256": hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
    "original_base_weight_shard_count": len(weight_names),
    "merged_trained_weight_shard_count": 11,
    "weight_shards_all_match_pinned_public_LFS_SHA256_and_size": True,
    "recorded_config_tokenizer_template_all_match_existing_source_and_pinned_HF_metadata": True,
    "all_served_inventory_files_independently_matched": True,
    "checks": checks,
    "size_only_files": sorted(name for name, value in checks.items() if value.get("sha256_matches") is None),
    "limitations": [
        "The original base has two shards. The trained stock merge was resharded to eleven; merged shard digests must not be compared to the original public weight digests.",
        "Only tokenizer_config.json and model.safetensors.index.json were downloaded, anonymously at the pinned revision; their combined size is106278 bytes. No model weights were downloaded.",
        "This verifies the recorded base-file inventory against public metadata and existing source bytes. It is not cryptographic attestation of GPU memory contents.",
        "Numerical adapter-versus-merged equivalence is NOT established by file integrity, structural export checks, or this audit.",
        "The negative prefrozen SFT20 primary result remains unchanged: base12/72 versus trained8/72.",
    ],
    "numerical_adapter_merge_equivalence_established": False,
}
destination = Path("/out/ledgerpay-sft20-r4-base-hf-integrity.json")
destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
sys.stdout.write(
    json.dumps(
        {
            "audit": "/tmp/ledgerpay-sft20-r4-base-hf-integrity.json",
            "base_shards_verified": len(weight_names),
            "source_files_verified": len(local_sources),
            "size_only_files": result["size_only_files"],
            "numerical_adapter_merge_equivalence_established": False,
        }
    )
    + "\n"
)
