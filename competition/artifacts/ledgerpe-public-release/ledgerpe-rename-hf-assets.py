"""Rename approved existing HF repositories while preserving every file and revision."""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError


def files(info):
    return {x.rfilename: {"bytes": x.size, "git_blob_sha1": x.blob_id,
                         "lfs_sha256": x.lfs.sha256 if x.lfs else None}
            for x in info.siblings}


def save(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    assert not any(os.environ[n].encode() in raw for n in (
        "HF_TOKEN", "GH_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET",
        "MODAL_CREDIT_CODE", "OPENROUTER_API_KEY", "WHITECIRCLE_API_KEY"))
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    path.chmod(0o644)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--group", choices=("experiments", "writeup"), required=True)
parser.add_argument("--writeup-head")
parser.add_argument("--receipt", type=Path, required=True)
args = parser.parse_args()
assert not args.receipt.exists() and not args.receipt.is_symlink()
specs = [
    ("ledgerpay-gemma4-halo-mixed-500", "ledgerpe-gemma4-halo-mixed-500", "model", "773e9bdb7b6a1dbd7e173ef294774086672a600f", False),
    ("ledgerpay-halo-mixed-incidents", "ledgerpe-halo-mixed-incidents", "dataset", "5623d3f14915b07bd37808e5ea6fe9fefa0bce79", True),
    ("ledgerpay-halo-evaluation", "ledgerpe-halo-evaluation", "dataset", "6030d6cef9bc9d54c7a520f5b4c578b7d94c2794", True),
]
if args.group == "writeup":
    assert args.writeup_head and len(args.writeup_head) == 40
    specs = [("ledgerpay-halo-writeup", "ledgerpe-halo-writeup", "space", args.writeup_head, True)]
else:
    assert args.writeup_head is None
api = HfApi()
assert api.whoami()["name"] == "dylowisp"
prepared = []
for old, new, kind, head, private in specs:
    old, new = "dylowisp/" + old, "dylowisp/" + new
    before = api.repo_info(old, repo_type=kind, files_metadata=True)
    assert before.id == old and before.sha == head and before.private is private
    try:
        api.repo_info(new, repo_type=kind)
    except RepositoryNotFoundError as exc:
        assert exc.response is not None and exc.response.status_code == 404
    else:
        raise ValueError("Rename destination already exists; nothing will be overwritten")
    prepared.append({"from_id": old, "to_id": new, "repo_type": kind,
                     "revision": head, "private": private, "files": files(before), "status": "prepared"})
record = {"schema": 1, "authorization": "Participant requested LedgerPe naming including Hugging Face repositories in this conversation.",
          "created_repositories": False, "deleted_repositories": False, "content_changed": False,
          "visibility_changed": False, "moves": prepared, "status": "preflight_passed"}
save(args.receipt, record)
for item in record["moves"]:
    item["status"] = "move_started"
    save(args.receipt, record)
    api.move_repo(from_id=item["from_id"], to_id=item["to_id"], repo_type=item["repo_type"])
    item["status"] = "moved_verification_pending"
    save(args.receipt, record)
    after = api.repo_info(item["to_id"], repo_type=item["repo_type"], files_metadata=True)
    assert after.id == item["to_id"] and after.sha == item["revision"]
    assert after.private is item["private"] and files(after) == item["files"]
    item.update(status="renamed_content_and_revision_preserved", verified_at_utc=datetime.now(UTC).isoformat())
    save(args.receipt, record)
record["status"] = "all_requested_renames_verified"
save(args.receipt, record)
print(json.dumps({"status": record["status"], "repos": [x["to_id"] for x in record["moves"]], "content_changed": False}))
