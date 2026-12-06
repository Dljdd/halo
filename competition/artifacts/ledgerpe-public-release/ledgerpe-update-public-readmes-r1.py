"""Review local LedgerPe README payloads, or explicitly apply README-only guarded commits to existing public repos."""
import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

SECRET_NAMES = ("OPENROUTER_API_KEY", "WHITECIRCLE_API_KEY", "MODAL_CREDIT_CODE", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "HF_TOKEN", "GH_TOKEN")
EXPECTED = {
 "model": ("dylowisp/ledgerpe-gemma4-halo-mixed-500", "model", "773e9bdb7b6a1dbd7e173ef294774086672a600f"),
 "training": ("dylowisp/ledgerpe-halo-mixed-incidents", "dataset", "5623d3f14915b07bd37808e5ea6fe9fefa0bce79"),
 "evaluation": ("dylowisp/ledgerpe-halo-evaluation", "dataset", "6030d6cef9bc9d54c7a520f5b4c578b7d94c2794"),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def safe_json(path, value, exclusive=False):
    raw = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    if any(os.environ[name].encode() in raw for name in SECRET_NAMES if os.environ.get(name)):
        raise ValueError("Credential value in output; nothing printed")
    if exclusive:
        with path.open("xb") as stream:
            stream.write(raw)
    else:
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)


def local_review(path, expected):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 250_000:
        raise ValueError("Require the bounded local manifest")
    manifest = json.loads(path.read_text())
    canonical = {k:v for k,v in manifest.items() if k != "sha256"}
    if sha(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()) != manifest.get("sha256") or manifest["sha256"] != expected:
        raise ValueError("Whole reviewed manifest differs")
    if manifest["updater_sha256"] != sha(Path(__file__).read_bytes()) or set(manifest["assets"]) != set(EXPECTED):
        raise ValueError("Updater or exact three-repo scope differs")
    payloads = {}
    for role, (repo_id, repo_type, head) in EXPECTED.items():
        item = manifest["assets"][role]
        if (item["repo_id"], item["repo_type"], item["expected_parent_commit"]) != (repo_id, repo_type, head):
            raise ValueError("Unapproved repo identity or parent revision")
        source = Path(item["readme_path"])
        if source.is_symlink() or not source.is_file() or {p.name for p in source.parent.iterdir()} != {"README.md"}:
            raise ValueError("Each payload directory must contain only its README")
        raw = source.read_bytes()
        if len(raw) != item["readme_bytes"] or sha(raw) != item["readme_sha256"] or blob(raw) != item["readme_git_blob_sha1"]:
            raise ValueError("Reviewed README bytes differ")
        if len(raw) > 32_768 or b"LedgerPe" not in raw or b"LedgerPay" in raw:
            raise ValueError("Require small current LedgerPe display cards")
        if any(os.environ[name].encode() in raw for name in SECRET_NAMES if os.environ.get(name)):
            raise ValueError("Credential value in payload")
        before = item["baseline_files"]["README.md"]
        original = Path(item["original_readme_path"]).read_bytes()
        if sha(original) != item["original_readme_sha256"] or len(original) != before["bytes"] or blob(original) != before["git_blob_sha1"]:
            raise ValueError("Prior source card differs from the renamed public repository baseline")
        for evidence in item["local_evidence"]:
            raw_evidence = Path(evidence["path"]).read_bytes()
            if len(raw_evidence) != evidence["bytes"] or sha(raw_evidence) != evidence["sha256"]:
                raise ValueError("Rename/publication evidence changed")
        payloads[role] = raw
    return manifest, payloads


def files(info):
    return {entry.rfilename: {"bytes": entry.size, "git_blob_sha1": entry.blob_id,
                             "lfs_sha256": entry.lfs.sha256 if entry.lfs else None} for entry in info.siblings}


def apply(manifest, payloads, receipt):
    # No SDK import or account request occurs during the default local check.
    from huggingface_hub import CommitOperationAdd, HfApi
    if receipt.exists() or receipt.is_symlink():
        raise ValueError("Receipt exists; inspect a prior attempt instead of retrying commits")
    api = HfApi()
    if api.whoami()["name"] != "dylowisp":
        raise ValueError("Authenticated identity differs")
    # Complete all existing/public/head/file checks before issuing the first mutation.
    for role in EXPECTED:
        item = manifest["assets"][role]
        before = api.repo_info(item["repo_id"], repo_type=item["repo_type"], revision="main", files_metadata=True)
        if before.id != item["repo_id"] or before.private is not False or before.sha != item["expected_parent_commit"] or files(before) != item["baseline_files"]:
            raise ValueError("Repository must already exist, be public, and match every reviewed baseline file and head")
    record = {"schema": 1, "status": "preflight_passed", "record_generated_at_utc": datetime.now(UTC).isoformat(),
              "manifest_sha256": manifest["sha256"], "created_repositories": False, "deleted_files": False,
              "visibility_or_settings_changed": False, "technical_files_changed": False,
              "only_path_updated": "README.md", "anonymous_access_verified_by_this_update": False, "updates": []}
    safe_json(receipt, record, exclusive=True)
    for role in EXPECTED:
        item = manifest["assets"][role]
        update = {"role": role, "repo_id": item["repo_id"], "repo_type": item["repo_type"],
                  "previous_revision": item["expected_parent_commit"], "status": "commit_request_started"}
        record["updates"].append(update)
        safe_json(receipt, record)
        # Exactly one README operation, exact parent; no folder upload, creation, deletion or settings API.
        commit = api.create_commit(repo_id=item["repo_id"], repo_type=item["repo_type"], revision="main",
                                   parent_commit=item["expected_parent_commit"], create_pr=False,
                                   operations=[CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=payloads[role])],
                                   commit_message="Use LedgerPe branding and current public experiment documentation")
        update.update(status="commit_returned_verification_pending", revision=commit.oid)
        safe_json(receipt, record)
        after = api.repo_info(item["repo_id"], repo_type=item["repo_type"], revision="main", files_metadata=True)
        observed = files(after)
        expected_files = dict(item["baseline_files"])
        expected_files["README.md"] = {"bytes": len(payloads[role]), "git_blob_sha1": blob(payloads[role]), "lfs_sha256": None}
        if after.id != item["repo_id"] or after.private is not False or after.sha != commit.oid or observed != expected_files:
            raise ValueError("Post-commit verification failed; inspect receipt, never retry automatically")
        update.update(status="readme_only_verified", non_readme_files_unchanged=True,
                      readme_sha256=sha(payloads[role]), files=observed)
        safe_json(receipt, record)
    record["status"] = "all_three_readme_only_updates_verified"
    safe_json(receipt, record)
    return {"status": record["status"], "receipt": str(receipt), "technical_files_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    manifest, payloads = local_review(args.manifest, args.expected_manifest_sha256)
    if args.apply:
        if args.receipt is None:
            parser.error("Explicit apply requires a fresh local receipt path")
        result = apply(manifest, payloads, args.receipt)
    else:
        result = {"status": "local_review_passed_NO_API_CALLS", "manifest_sha256": manifest["sha256"],
                  "repos": [manifest["assets"][role]["repo_id"] for role in EXPECTED],
                  "operations_if_applied": "one README.md addition per existing public repo, exact parent commits",
                  "anonymous_access_claim": "pending separate verification receipt"}
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit("README update stopped: " + type(exc).__name__ + "; inspect local inputs/receipt, no automatic retry") from None
