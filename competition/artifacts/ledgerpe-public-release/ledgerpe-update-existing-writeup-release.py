"""Update reviewed files in the existing static Space only; never change visibility or create a repository."""

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

REPOSITORY = "dylowisp/ledgerpay-halo-writeup"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prior-upload-receipt", type=Path, required=True)
    parser.add_argument("--final-review-receipt", type=Path, required=True)
    parser.add_argument("--clean-reproduction-receipt", type=Path, required=True)
    parser.add_argument("--release-verification-receipt", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    require(not args.receipt.exists(), "Preserve prior update receipts")
    manifest = json.loads(args.manifest.read_text())
    prior = json.loads(args.prior_upload_receipt.read_text())
    require(
        manifest["repository"] == REPOSITORY and type(manifest["required_private"]) is bool and manifest["sdk"] == "static",
        "Reviewed static Space identity changed",
    )
    require(
        manifest["primary_status"] == "reviewed_final_result"
        and manifest["publication_authorized"] is True
        and manifest["public_asset_verification_reviewed"] is True,
        "Pending final results cannot be uploaded by this updater",
    )
    require(
        manifest["live_clean_reproduction_status"] == "reviewed_complete",
        "Live clean-reproduction review is still pending",
    )
    require(
        sha(args.clean_reproduction_receipt) == manifest["clean_reproduction_receipt_sha256"]
        and isinstance(json.loads(args.clean_reproduction_receipt.read_text()), dict),
        "Actual reviewed clean-reproduction receipt is not bound",
    )
    require(
        sha(args.final_review_receipt) == manifest["final_review_receipt_sha256"]
        and isinstance(json.loads(args.final_review_receipt.read_text()), dict),
        "Actual reviewed final receipt is not bound",
    )
    require(
        sha(args.prior_upload_receipt) == manifest["prior_upload_receipt_sha256"]
        and prior["repository"] == REPOSITORY
        and prior["private"] is True,
        "Prior verified private Space receipt changed",
    )
    require(
        prior["revision"] == manifest["prior_space_revision"] and sha(args.source) == manifest["source_sha256"],
        "Source or existing Space revision changed",
    )
    require(
        sha(args.release_verification_receipt) == manifest["release_verification_receipt_sha256"]
        and isinstance(json.loads(args.release_verification_receipt.read_text()), dict),
        "Actual reviewed public-asset verification receipt is not bound",
    )
    files = {path.name: path for path in args.stage.iterdir()}
    require(
        not args.stage.is_symlink() and set(files) == {"README.md", "index.html"},
        "Static stage must contain exactly the two reviewed files",
    )
    values = [
        value.encode()
        for key, value in os.environ.items()
        if len(value) >= 12
        and any(part in key.upper() for part in ("TOKEN", "SECRET", "API_KEY", "PASSWORD", "CREDIT_CODE"))
    ]
    for name, path in files.items():
        require(not path.is_symlink() and path.is_file(), "Static files must be regular and unlinked")
        raw = path.read_bytes()
        require(
            len(raw) <= 1_000_000 and {"bytes": len(raw), "sha256": sha(path)} == manifest["files"][name],
            "Static source bytes differ from reviewed manifest",
        )
        require(
            not any(value in raw for value in values)
            and not re.search(
                rb"hf_[A-Za-z0-9]{20,}|sk-or-v1-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN .*PRIVATE KEY-----",
                raw,
            ),
            "Credential-shaped static content",
        )
    require(set(manifest["files"]) == set(files), "Reviewed static file roster changed")
    document = files["index.html"].read_text()
    require(
        "Research prototype" in document
        and "https://github.com/Dljdd/halo/blob/work" in document
        and "halo-private" not in document
        and "Draft preview" not in document
        and f'<meta name="source-sha256" content="{manifest["source_sha256"]}">' in document,
        "Public research writeup/source identity must remain explicit",
    )
    require(
        not re.search(r"<(?:script|iframe|form|img|link)\b", document, re.IGNORECASE),
        "Static page must not load scripts, forms or external resources",
    )
    require(
        "sdk: static" in files["README.md"].read_text() and "app_file: index.html" in files["README.md"].read_text(),
        "Space README changed SDK or entrypoint",
    )
    api = HfApi()
    require(api.whoami()["name"] == "dylowisp", "Authenticated HF owner changed")
    before = api.space_info(REPOSITORY)  # Existing-only: a 404 fails; no create_repo path exists.
    require(
        before.id == REPOSITORY
        and before.private is manifest["required_private"]
        and before.sdk == "static"
        and before.sha == manifest["prior_space_revision"],
        "Existing Space visibility/static SDK must match the reviewed state and revision",
    )
    runtime = api.get_space_runtime(REPOSITORY)
    require(
        runtime.hardware in (None, "cpu-basic") and runtime.requested_hardware in (None, "cpu-basic"),
        "Paid/GPU Space hardware is outside scope",
    )
    preserved = {name: digest for name, digest in prior["remote_file_sha256"].items() if name not in files}
    require(
        set(api.list_repo_files(REPOSITORY, repo_type="space", revision=before.sha)) == set(files) | set(preserved),
        "Existing Space has unreviewed files",
    )
    attempt = {
        "schema": 1,
        "repository": REPOSITORY,
        "status": "commit_started_not_verified",
        "revision_before": before.sha,
        "manifest_sha256": sha(args.manifest),
        "visibility_changed_by_this_updater": False,
    }
    args.receipt.write_text(json.dumps(attempt, indent=2, sort_keys=True) + "\n")
    committed = api.create_commit(
        REPOSITORY,
        repo_type="space",
        parent_commit=before.sha,
        operations=[
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name, path in sorted(files.items())
        ],
        commit_message="Publish approved LedgerPe research writeup with bound evidence",
    )
    attempt.update(status="committed_remote_verification_pending", revision=committed.oid)
    args.receipt.write_text(json.dumps(attempt, indent=2, sort_keys=True) + "\n")
    after = api.space_info(REPOSITORY)
    runtime_after = api.get_space_runtime(REPOSITORY)
    require(
        after.private is manifest["required_private"] and after.sdk == "static" and after.sha == committed.oid,
        "Space privacy or revision changed during update",
    )
    require(
        runtime_after.hardware in (None, "cpu-basic") and runtime_after.requested_hardware in (None, "cpu-basic"),
        "Unexpected Space hardware after update",
    )
    require(
        set(api.list_repo_files(REPOSITORY, repo_type="space", revision=committed.oid)) == set(files) | set(preserved),
        "Remote static file roster changed",
    )
    verified = {}
    for name in set(files) | set(preserved):
        remote = Path(hf_hub_download(REPOSITORY, name, repo_type="space", revision=committed.oid))
        expected = manifest["files"][name]["sha256"] if name in files else preserved[name]
        require(sha(remote) == expected, "Remote static file hash differs from reviewed bytes")
        verified[name] = expected
    receipt = {
        "schema": 1,
        "purpose": "approved_existing_static_writeup_release_content_update",
        "repository": REPOSITORY,
        "repo_type": "space",
        "sdk": "static",
        "private": after.private,
        "revision_before": before.sha,
        "revision": committed.oid,
        "created_repository": False,
        "visibility_changed_by_this_updater": False,
        "hardware_requested": False,
        "secrets_added": False,
        "source_sha256": manifest["source_sha256"],
        "manifest_sha256": sha(args.manifest),
        "final_review_receipt_sha256": manifest["final_review_receipt_sha256"],
        "clean_reproduction_receipt_sha256": manifest["clean_reproduction_receipt_sha256"],
        "release_verification_receipt_sha256": manifest["release_verification_receipt_sha256"],
        "remote_file_sha256": verified,
        "checked_at_utc": datetime.now(UTC).isoformat(),
    }
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "repository": REPOSITORY,
                "private": after.private,
                "revision": committed.oid,
                "created_repository": False,
                "visibility_changed_by_this_updater": False,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"Static writeup update failed: {type(exc).__name__}; inspect local reviewed inputs\n")
        raise SystemExit(1) from None
