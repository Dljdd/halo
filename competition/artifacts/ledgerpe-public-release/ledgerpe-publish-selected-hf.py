"""Publish only one approved existing Halo asset without changing files or hardware."""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi

ASSETS = {
    "model": ("dylowisp/ledgerpe-gemma4-halo-mixed-500", "model", "773e9bdb7b6a1dbd7e173ef294774086672a600f"),
    "training": ("dylowisp/ledgerpe-halo-mixed-incidents", "dataset", "5623d3f14915b07bd37808e5ea6fe9fefa0bce79"),
    "evaluation": ("dylowisp/ledgerpe-halo-evaluation", "dataset", "6030d6cef9bc9d54c7a520f5b4c578b7d94c2794"),
    "writeup": ("dylowisp/ledgerpe-halo-writeup", "space", None),
}


def inventory(info):
    return {x.rfilename: {"bytes": x.size, "git_blob_sha1": x.blob_id,
                         "lfs_sha256": x.lfs.sha256 if x.lfs else None}
            for x in info.siblings}


def save(path, data):
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    for name in ("HF_TOKEN", "GH_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET",
                 "MODAL_CREDIT_CODE", "OPENROUTER_API_KEY", "WHITECIRCLE_API_KEY"):
        assert not os.environ.get(name) or os.environ[name].encode() not in raw
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    path.chmod(0o644)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--asset", choices=ASSETS, required=True)
parser.add_argument("--expected-writeup-head")
parser.add_argument("--receipt", type=Path, required=True)
parser.add_argument("--publish", action="store_true")
args = parser.parse_args()
repo, kind, head = ASSETS[args.asset]
if kind == "space":
    assert args.expected_writeup_head and len(args.expected_writeup_head) == 40
    head = args.expected_writeup_head
else:
    assert args.expected_writeup_head is None
assert not args.receipt.exists() and not args.receipt.is_symlink()
api = HfApi()
assert api.whoami()["name"] == "dylowisp"
before = api.repo_info(repo, repo_type=kind, revision="main", files_metadata=True)
assert before.sha == head and before.private is True
assert getattr(before, "gated", False) in (False, None)
original = inventory(before)
assert original and all(x["bytes"] is not None for x in original.values())
if kind == "space":
    runtime = api.get_space_runtime(repo)
    assert before.sdk == "static"
    assert runtime.hardware in (None, "cpu-basic") and runtime.requested_hardware in (None, "cpu-basic")
record = {"schema": 1, "status": "reviewed_not_published", "repo_id": repo,
          "repo_type": kind, "revision": head, "private_before": True,
          "files": original, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "authorization": "Participant explicitly approved publication in this conversation; later X steering leaves X posting to the participant.",
          "content_changed": False, "created_repository": False, "hardware_requested": False}
if not args.publish:
    print(json.dumps({"asset": args.asset, "prepared": True, "files": len(original), "remote_mutations": False}))
else:
    record.update(status="visibility_update_started", started_at_utc=datetime.now(UTC).isoformat())
    save(args.receipt, record)
    api.update_repo_settings(repo_id=repo, repo_type=kind, private=False)
    record.update(status="visibility_updated_verification_pending")
    save(args.receipt, record)
    after = api.repo_info(repo, repo_type=kind, revision="main", files_metadata=True)
    assert after.private is False and after.sha == head and inventory(after) == original
    assert getattr(after, "gated", False) in (False, None)
    if kind == "space":
        runtime = api.get_space_runtime(repo)
        assert after.sdk == "static" and runtime.hardware in (None, "cpu-basic")
        assert runtime.requested_hardware in (None, "cpu-basic")
    record.update(status="published_content_unchanged_verified", private_after=False,
                  verified_at_utc=datetime.now(UTC).isoformat(), anonymous_access_verified=False)
    save(args.receipt, record)
    print(json.dumps({"repo_id": repo, "private": False, "revision": head,
                      "files_unchanged": len(original), "status": record["status"]}))
