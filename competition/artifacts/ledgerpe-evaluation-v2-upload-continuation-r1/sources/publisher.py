"""Publish only three new experimental repositories by changing private visibility, never content."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

REPOSITORIES = {
    "dylowisp/ledgerpe-gemma4-halo-contrastive-500": "model",
    "dylowisp/ledgerpe-halo-contrastive-incidents": "dataset",
    "dylowisp/ledgerpe-halo-evaluation-v2": "dataset",
}
SECRET_NAMES = (
    "HF_TOKEN",
    "GH_TOKEN",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_CREDIT_CODE",
    "WHITECIRCLE_API_KEY",
    "OPENROUTER_API_KEY",
)
BASE_KEYS = {
    "schema",
    "status",
    "repo_id",
    "repo_type",
    "private",
    "revision",
    "plan_sha256",
    "inventory_sha256",
    "files",
    "journal",
    "existing_repositories_modified",
    "public_release_performed",
    "artifact_role",
    "selection_effect",
    "checked_at_utc",
}
RECONCILIATION_KEYS = {
    "original_verifier_passed",
    "verification_method",
    "reconciliation_report_sha256",
    "original_stopped_journal",
    "server_managed_files",
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def pin(value, length):
    return (
        isinstance(value, str)
        and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None
    )


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_field")
        result[key] = value
    return result


def scan(value, secrets):
    if isinstance(value, (bytes, str)):
        raw = value.encode() if isinstance(value, str) else value
        require(
            not any(secret in raw for secret in secrets),
            "credential_in_input_or_output",
        )
    elif isinstance(value, dict):
        for key, item in value.items():
            scan(key, secrets)
            scan(item, secrets)
    elif isinstance(value, list):
        for item in value:
            scan(item, secrets)


def safe_path(path):
    require(
        path.is_absolute() and path.resolve() == path and not path.is_symlink(),
        "canonical_unlinked_path_required",
    )


def read_json(path, expected_sha, secrets):
    safe_path(path)
    require(
        path.is_file()
        and 0 < path.stat().st_size <= 4 * 1024**2
        and pin(expected_sha, 64),
        "bounded_pinned_receipt_required",
    )
    raw = path.read_bytes()
    require(sha(raw) == expected_sha, "receipt_bytes_differ_from_explicit_sha")
    scan(raw, secrets)
    value = json.loads(
        raw,
        object_pairs_hook=unique,
        parse_constant=lambda _value: require(False, "nonfinite_json"),
    )
    scan(value, secrets)
    require(isinstance(value, dict), "json_receipt_object_required")
    return value


def validate_files(files):
    require(
        isinstance(files, dict) and 0 < len(files) <= 256,
        "bounded_file_inventory_required",
    )
    for name, entry in files.items():
        require(
            isinstance(name, str) and 0 < len(name) <= 240 and "\\" not in name,
            "unsafe_inventory_path",
        )
        path = PurePosixPath(name)
        require(
            not path.is_absolute()
            and str(path) == name
            and len(path.parts) <= 8
            and all(
                part not in (".", "..") and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", part)
                for part in path.parts
            ),
            "unsafe_inventory_path",
        )
        require(
            isinstance(entry, dict)
            and set(entry) == {"bytes", "sha256", "git_blob_sha1"}
            and type(entry["bytes"]) is int
            and 0 < entry["bytes"] <= 128 * 1024**2
            and pin(entry["sha256"], 64)
            and pin(entry["git_blob_sha1"], 40),
            "typed_complete_file_identity_required",
        )
    require(
        sum(entry["bytes"] for entry in files.values()) <= 512 * 1024**2,
        "inventory_total_size_cap_exceeded",
    )


def validate_reconciliation(receipt, report):
    require(
        receipt["original_verifier_passed"] is False
        and receipt["verification_method"] == "read_only_reconciliation"
        and isinstance(receipt["original_stopped_journal"], str)
        and receipt["original_stopped_journal"]
        and Path(receipt["original_stopped_journal"]).is_absolute(),
        "explicit_original_stopped_attempt_required",
    )
    require(
        report["repo_id"] == receipt["repo_id"]
        and report["revision"] == report["main"] == receipt["revision"]
        and report["private"] is True
        and report["provider_mutations"] is False
        and report["model_calls"] == 0
        and report["missing_files"] == []
        and report["file_mismatches"] == []
        and report["extra_files"] == [".gitattributes"]
        and report["file_count"] == len(receipt["files"]) + 1,
        "read_only_reconciliation_scope_or_inventory_invalid",
    )
    attrs = report["gitattributes"]
    for key in ("initial", "uploaded"):
        item = attrs[key]
        raw = item["text"].encode()
        require(
            type(item["bytes"]) is int
            and 0 < len(raw) <= 65536
            and len(raw) == item["bytes"]
            and sha(raw) == item["sha256"],
            "reconciled_attributes_body_identity_invalid",
        )
    require(
        attrs["uploaded"]["text"]
        == attrs["initial"]["text"]
        + "tokenizer.json filter=lfs diff=lfs merge=lfs -text\n",
        "only_one_append_only_tokenizer_lfs_rule_can_be_reconciled",
    )
    raw = attrs["uploaded"]["text"].encode()
    managed = {
        ".gitattributes": {
            "bytes": len(raw),
            "sha256": sha(raw),
            "git_blob_sha1": hashlib.sha1(
                b"blob " + str(len(raw)).encode() + b"\0" + raw
            ).hexdigest(),
        }
    }
    require(
        receipt["server_managed_files"] == managed
        and not set(managed).intersection(receipt["files"]),
        "explicit_server_managed_attributes_identity_required",
    )
    return managed


def validate_inputs(receipt, repo_id, expected_head, reconciliation=None):
    require(
        repo_id in REPOSITORIES and pin(expected_head, 40),
        "only_three_new_repositories_and_exact_head_allowed",
    )
    extras = set(receipt) - BASE_KEYS
    require(
        BASE_KEYS <= set(receipt)
        and (
            not extras
            or RECONCILIATION_KEYS
            <= extras
            <= RECONCILIATION_KEYS | {"reconciliation_reason"}
        ),
        "unknown_private_receipt_schema",
    )
    require(
        type(receipt["schema"]) is int
        and receipt["schema"] == 1
        and receipt["status"] == "verified_private_experimental_backup"
        and receipt["repo_id"] == repo_id
        and receipt["repo_type"] == REPOSITORIES[repo_id]
        and receipt["private"] is True
        and receipt["revision"] == expected_head
        and receipt["existing_repositories_modified"] is False
        and receipt["public_release_performed"] is False
        and receipt["artifact_role"] == "experimental_not_selected"
        and receipt["selection_effect"] == "none"
        and pin(receipt["plan_sha256"], 64),
        "verified_private_unselected_experimental_receipt_required",
    )
    validate_files(receipt["files"])
    require(
        sha(canonical(receipt["files"])) == receipt["inventory_sha256"],
        "private_receipt_inventory_digest_invalid",
    )
    if extras:
        require(
            reconciliation is not None,
            "pinned_read_only_reconciliation_report_required",
        )
        return validate_reconciliation(receipt, reconciliation)
    require(
        reconciliation is None,
        "unexpected_reconciliation_report_for_original_verified_upload",
    )
    return {}


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class Journal:
    def __init__(self, root, repo_id, secrets):
        safe_path(root)
        require(root.parent.is_dir(), "journal_parent_must_exist")
        root.mkdir(exist_ok=True, mode=0o700)
        sync_directory(root.parent)
        self.path = root / repo_id.split("/")[1]
        self.path.mkdir(exist_ok=False, mode=0o700)
        sync_directory(root)
        self.secrets = secrets
        self.count = 0

    def write(self, phase, status, **fields):
        self.count += 1
        value = {
            "schema": 1,
            "sequence": self.count,
            "phase": phase,
            "status": status,
            "at_utc": datetime.now(UTC).isoformat(),
            **fields,
        }
        raw = json.dumps(value, sort_keys=True, indent=2).encode() + b"\n"
        scan(raw, self.secrets)
        scan(value, self.secrets)
        with (self.path / f"{self.count:03d}-{phase}-{status}.json").open(
            "xb"
        ) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        sync_directory(self.path)


def inventory(info, repo_id, head, private):
    require(
        info.id == repo_id
        and info.sha == head
        and info.private is private
        and getattr(info, "gated", None) in (False, None),
        "remote_repository_head_privacy_or_gating_differs",
    )
    rows = {}
    for item in info.siblings:
        require(item.rfilename not in rows, "duplicate_remote_file")
        lfs = getattr(item, "lfs", None)
        row = {
            "bytes": item.size,
            "git_blob_sha1": getattr(item, "blob_id", None),
            "lfs_sha256": getattr(lfs, "sha256", None) if lfs else None,
        }
        require(
            type(row["bytes"]) is int
            and 0 < row["bytes"] <= 128 * 1024**2
            and pin(row["git_blob_sha1"], 40)
            and (row["lfs_sha256"] is None or pin(row["lfs_sha256"], 64)),
            "remote_file_metadata_incomplete",
        )
        rows[item.rfilename] = row
    require(
        0 < len(rows) <= 257
        and sum(row["bytes"] for row in rows.values()) <= 512 * 1024**2 + 65536,
        "remote_inventory_size_cap_exceeded",
    )
    return rows


def match_receipt(remote, receipt, managed):
    expected = receipt["files"]
    require(
        set(remote) - set(expected) in (set(), {".gitattributes"})
        and set(expected) <= set(remote),
        "remote_payload_roster_differs_from_verified_private_receipt",
    )
    for name, entry in {**expected, **managed}.items():
        require(name in remote, "reviewed_file_missing")
        actual = remote[name]
        require(
            actual["bytes"] == entry["bytes"]
            and (
                actual["lfs_sha256"] == entry["sha256"]
                if actual["lfs_sha256"]
                else actual["git_blob_sha1"] == entry["git_blob_sha1"]
            ),
            "remote_payload_digest_or_size_differs_from_verified_private_receipt",
        )
    if managed:
        require(
            set(remote) == set(expected) | set(managed),
            "reconciled_server_file_roster_changed",
        )
    elif ".gitattributes" in remote and ".gitattributes" not in expected:
        require(
            remote[".gitattributes"]["bytes"] <= 65536
            and remote[".gitattributes"]["lfs_sha256"] is None,
            "unexpected_server_bootstrap_attributes",
        )


def publish(receipt, receipt_sha, expected_head, journal_root, secrets, api, managed):
    repo_id = receipt["repo_id"]
    kind = receipt["repo_type"]
    require(
        repo_id in REPOSITORIES
        and kind == REPOSITORIES[repo_id]
        and receipt["revision"] == expected_head
        and receipt["private"] is True
        and receipt["artifact_role"] == "experimental_not_selected"
        and receipt["selection_effect"] == "none",
        "publication_scope_must_be_new_private_experimental_only",
    )
    require(api.endpoint == "https://huggingface.co", "official_hf_endpoint_required")
    journal = Journal(journal_root, repo_id, secrets)
    mutation_requested = False
    try:
        journal.write(
            "preflight",
            "intent",
            repo_id=repo_id,
            repo_type=kind,
            expected_head=expected_head,
            source_receipt_sha256=receipt_sha,
            publisher_source_sha256=sha(Path(__file__).read_bytes()),
            artifact_role="experimental_not_selected",
            selection_effect="none",
            original_verifier_passed=receipt.get("original_verifier_passed", True),
        )
        require(api.whoami()["name"] == "dylowisp", "authenticated_account_mismatch")
        before = api.repo_info(
            repo_id, repo_type=kind, revision="main", files_metadata=True, timeout=30
        )
        original = inventory(before, repo_id, expected_head, True)
        match_receipt(original, receipt, managed)
        journal.write(
            "preflight", "verified", private=True, head=expected_head, files=original
        )
        journal.write(
            "visibility",
            "intent",
            repo_id=repo_id,
            repo_type=kind,
            from_private=True,
            visibility="public",
            content_changed=False,
            settings_changed_except_visibility=False,
            hardware_requested=False,
            created_repository=False,
        )
        mutation_requested = True
        api.update_repo_settings(repo_id=repo_id, repo_type=kind, visibility="public")
        journal.write("visibility", "returned", verification_pending=True)
        after = api.repo_info(
            repo_id, repo_type=kind, revision="main", files_metadata=True, timeout=30
        )
        require(
            inventory(after, repo_id, expected_head, False) == original,
            "public_visibility_changed_content_or_inventory",
        )
        result = {
            "schema": 1,
            "status": "published_experimental_content_unchanged_verified",
            "repo_id": repo_id,
            "repo_type": kind,
            "revision": expected_head,
            "private_before": True,
            "private_after": False,
            "source_private_receipt_sha256": receipt_sha,
            "original_verifier_passed": receipt.get("original_verifier_passed", True),
            "artifact_role": "experimental_not_selected",
            "selection_effect": "none",
            "files": original,
            "content_changed": False,
            "created_repository": False,
            "hardware_requested": False,
            "settings_changed_except_visibility": False,
            "anonymous_access_verified": False,
            "journal": str(journal.path),
        }
        journal.write("verification", "complete", result=result)
        return result
    except BaseException as error:
        journal.write(
            "attempt",
            "stopped",
            error_type=type(error).__name__,
            remote_effect_unknown=mutation_requested,
            automatic_retry_allowed=False,
            requires_read_only_reconciliation=True,
        )
        raise


def bounded_api(token):
    import httpx  # noqa: PLC0415 -- optional publication client
    from huggingface_hub import HfApi, set_client_factory  # noqa: PLC0415 -- optional publication SDK
    from huggingface_hub.utils._http import default_client_factory  # noqa: PLC0415 -- pinned HF1.33 transport owner

    def factory():
        client = default_client_factory()
        client.timeout = httpx.Timeout(30)
        client.follow_redirects = False
        return client

    set_client_factory(factory)
    return HfApi(endpoint="https://huggingface.co", token=token)


def timeout(_signal, _frame):
    raise TimeoutError("publication_process_deadline_exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--repo-id", choices=tuple(REPOSITORIES), required=True)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--expected-helper-sha256", required=True)
    parser.add_argument("--reconciliation-report", type=Path)
    parser.add_argument("--reconciliation-sha256")
    parser.add_argument("--journal-root", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    try:
        require(
            pin(args.expected_helper_sha256, 64)
            and sha(Path(__file__).read_bytes()) == args.expected_helper_sha256,
            "reviewed_publication_helper_source_required",
        )
        secrets = tuple(os.environ.get(name, "").encode() for name in SECRET_NAMES)
        require(
            all(secrets) and all(len(value) <= 8192 for value in secrets),
            "all_seven_configured_secret_values_required",
        )
        receipt = read_json(args.receipt, args.receipt_sha256, secrets)
        reconciliation = None
        if (
            args.reconciliation_report is not None
            or args.reconciliation_sha256 is not None
        ):
            require(
                args.reconciliation_report is not None
                and args.reconciliation_sha256 is not None
                and receipt.get("reconciliation_report_sha256")
                == args.reconciliation_sha256,
                "explicit_matching_reconciliation_pin_required",
            )
            reconciliation = read_json(
                args.reconciliation_report, args.reconciliation_sha256, secrets
            )
        managed = validate_inputs(
            receipt, args.repo_id, args.expected_head, reconciliation
        )
        result = {
            "schema": 1,
            "status": "local_publication_inputs_validated_not_published",
            "repo_id": args.repo_id,
            "expected_head": args.expected_head,
            "receipt_sha256": args.receipt_sha256,
            "publisher_source_sha256": args.expected_helper_sha256,
            "file_count": len(receipt["files"]),
            "server_managed_files": managed,
            "credential_values_scanned": 7,
            "credential_matches": 0,
            "provider_mutations": False,
            "artifact_role": "experimental_not_selected",
            "selection_effect": "none",
        }
        if args.publish:
            require(
                importlib.metadata.version("huggingface_hub") == "1.33.0",
                "reviewed_hf_sdk_1330_required",
            )
            signal.signal(signal.SIGALRM, timeout)
            signal.setitimer(signal.ITIMER_REAL, 180)
            try:
                result = publish(
                    receipt,
                    args.receipt_sha256,
                    args.expected_head,
                    args.journal_root,
                    secrets,
                    bounded_api(os.environ["HF_TOKEN"]),
                    managed,
                )
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        scan(result, secrets)
        scan(json.dumps(result).encode(), secrets)
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        return 0
    except BaseException as error:
        sys.stderr.write(
            "Experimental publication stopped. Error type: "
            + type(error).__name__
            + "; preserve the journal and reconcile any pending effect read-only; never retry blindly.\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
