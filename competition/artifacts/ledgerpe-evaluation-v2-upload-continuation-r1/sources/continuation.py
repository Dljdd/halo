"""Continue one reconciled empty evaluation repository with one content commit and no create request."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = "dylowisp/ledgerpe-halo-evaluation-v2"
HEAD = "7cc07d1c8707aa4c7c593e1a61f514cfb2257a7b"
INITIAL_FILES = {
    ".gitattributes": {
        "bytes": 2504,
        "git_blob_sha1": "bed0738c7eeb449bca98b5d2f33c89a1ee56349a",
        "lfs_sha256": None,
    }
}
HELPER_SHA = "987e272ccfada2da35b9ac1444f945ce3b3ffb26bfed0cd1be5ac005cc78b876"
ORIGINAL_PLAN_SHA = "e5ca9397fe1d0354b482a0753d0a182835491b6bb0d5e6997bff92447ca7ee0b"
EXISTENCE_SHA = "a0fbd5e140b7d8cc14bc3a0a2d707fbaaf8ba20844428d31f0b1831d2b4e1a56"
JOURNAL_REPORT_SHA = "9267a2fc58cc17f52dd10a5277f4502bded4ee7c1f83beeb7c8bbb55c96ca3da"
SECRET_NAMES = (
    "HF_TOKEN",
    "GH_TOKEN",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_CREDIT_CODE",
    "WHITECIRCLE_API_KEY",
    "OPENROUTER_API_KEY",
)
EVENT_NAMES = (
    "001-identity-intent.json",
    "002-identity-verified.json",
    "003-create-intent.json",
    "004-create-failed-or-unknown.json",
    "005-attempt-stopped.json",
)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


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


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate_json_field")
        result[key] = value
    return result


def safe_path(path):
    require(
        path.is_absolute() and path.resolve() == path and not path.is_symlink(),
        "canonical_unlinked_path_required",
    )


def load(path, secrets, expected=None):
    safe_path(path)
    require(
        path.is_file() and 0 < path.stat().st_size <= 4 * 1024**2,
        "bounded_regular_json_required",
    )
    raw = path.read_bytes()
    require(expected is None or digest(raw) == expected, "document_raw_sha_differed")
    scan(raw, secrets)
    value = json.loads(
        raw,
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "nonfinite_json"),
    )
    require(isinstance(value, dict), "json_object_required")
    scan(value, secrets)
    return value


def load_scanner(path):
    safe_path(path)
    require(
        path.is_file()
        and path.stat().st_size <= 131072
        and digest(path.read_bytes()) == HELPER_SHA,
        "exact_reviewed_r3_scanner_required",
    )
    spec = importlib.util.spec_from_file_location(
        "reviewed_private_artifact_scanner", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate(original, plan, new_sha, proof, report, journal, scanner, secrets):
    require(
        original.get("sha256")
        == ORIGINAL_PLAN_SHA
        == digest(canonical({k: v for k, v in original.items() if k != "sha256"})),
        "original_create_plan_changed",
    )
    require(
        plan.get("sha256")
        == new_sha
        == digest(canonical({k: v for k, v in plan.items() if k != "sha256"})),
        "new_payload_plan_changed",
    )
    for document in (original, plan):
        require(
            document.get("repo_id") == REPO
            and document.get("repo_type") == "dataset"
            and document.get("private") is True
            and document.get("helper_source_sha256") == HELPER_SHA
            and document.get("artifact_role") == "experimental_not_selected"
            and document.get("selection_effect") == "none"
            and document.get("quality_gain_asserted") is False
            and document.get("public_visibility_change_authorized") is False,
            "fixed_private_experimental_payload_required",
        )
    require(
        set(plan["files"]) == set(original["files"])
        and len(plan["files"]) == 121
        and ".gitattributes" not in plan["files"],
        "same121_payload_files_required",
    )
    changed = [
        name for name in plan["files"] if plan["files"][name] != original["files"][name]
    ]
    require(changed == ["README.md"], "only_reviewed_readme_correction_is_allowed")
    require(
        plan["journal_root"] == original["journal_root"]
        and journal == Path(original["journal_root"]) / REPO.split("/")[1],
        "original_journal_root_must_not_change",
    )
    safe_path(journal)
    require(
        journal.is_dir()
        and {x.name for x in journal.iterdir()} == set(EVENT_NAMES) | {"plan.json"}
        and all(x.is_file() and not x.is_symlink() for x in journal.iterdir()),
        "original_stopped_journal_only_no_prior_continuation",
    )
    require(
        load(journal / "plan.json", secrets) == original,
        "original_persisted_journal_plan_changed",
    )
    events = [load(journal / name, secrets) for name in EVENT_NAMES]
    require(
        report.get("journal_exists") is True
        and report.get("events") == events
        and [row.get("sequence") for row in events] == [1, 2, 3, 4, 5]
        and all(row.get("plan_sha256") == ORIGINAL_PLAN_SHA for row in events),
        "five_original_events_must_match_pinned_reconciliation_report",
    )
    require(
        [(row.get("phase"), row.get("status")) for row in events]
        == [
            ("identity", "intent"),
            ("identity", "verified"),
            ("create", "intent"),
            ("create", "failed-or-unknown"),
            ("attempt", "stopped"),
        ]
        and events[1].get("account") == "dylowisp"
        and events[2].get("repo_id") == REPO
        and events[2].get("private") is True
        and events[2].get("exist_ok") is False
        and events[3].get("remote_effect_unknown") is True
        and events[3].get("error_type") == "ReadTimeout"
        and events[4].get("requires_manual_reconciliation") is True,
        "only_unuploaded_create_timeout_may_continue",
    )
    require(
        proof.get("repo_id") == REPO
        and proof.get("exists") is True
        and proof.get("private") is True
        and proof.get("revision") == HEAD
        and proof.get("files") == INITIAL_FILES
        and proof.get("provider_mutations") is False,
        "pinned_empty_private_reconciliation_required",
    )
    snapshot, folder = Path(plan["snapshot"]), Path(plan["folder"])
    safe_path(snapshot)
    require(
        folder == snapshot / "files"
        and scanner.scan_tree(folder, secrets) == plan["files"]
        and digest(canonical(plan["files"])) == plan["inventory_sha256"],
        "new_payload_snapshot_or_inventory_changed",
    )
    for name, entry in plan["evidence_files"].items():
        scanner.safe_name(name)
        require(
            scanner.scan_file(snapshot / name, secrets) == entry,
            "new_payload_evidence_changed",
        )
    return events


def append(journal, filename, value, secrets, scanner):
    scan(value, secrets)
    scanner.durable_write(journal / filename, value)


def remote_inventory(info):
    require(
        info.id == REPO
        and info.private is True
        and getattr(info, "gated", None) in (False, None),
        "repository_must_remain_fixed_private_ungated_dataset",
    )
    result = {}
    for item in info.siblings:
        require(item.rfilename not in result, "duplicate_remote_file")
        lfs = getattr(item, "lfs", None)
        row = {
            "bytes": item.size,
            "git_blob_sha1": getattr(item, "blob_id", None),
            "lfs_sha256": getattr(lfs, "sha256", None) if lfs else None,
        }
        require(
            type(row["bytes"]) is int
            and 0 < row["bytes"] <= 128 * 1024**2
            and re.fullmatch(r"[0-9a-f]{40}", row["git_blob_sha1"] or "")
            and (
                row["lfs_sha256"] is None
                or re.fullmatch(r"[0-9a-f]{64}", row["lfs_sha256"])
            ),
            "complete_remote_file_metadata_required",
        )
        result[item.rfilename] = row
    require(0 < len(result) <= 122, "bounded_remote_roster_required")
    return result


def execute(original, plan, events, journal, scanner, secrets, api, operation):
    require(
        api.endpoint == "https://huggingface.co"
        and plan["repo_id"] == REPO
        and plan["repo_type"] == "dataset",
        "only_fixed_hf_evaluation_continuation_allowed",
    )
    require(
        [load(journal / name, secrets) for name in EVENT_NAMES] == events,
        "original_events_changed_before_continuation",
    )
    intent = {
        "schema": 1,
        "sequence": 6,
        "phase": "continuation",
        "status": "intent",
        "at_utc": datetime.now(UTC).isoformat(),
        "continuation_source_sha256": digest(Path(__file__).read_bytes()),
        "original_plan_sha256": ORIGINAL_PLAN_SHA,
        "new_payload_plan_sha256": plan["sha256"],
        "reconciliation_proof_sha256": EXISTENCE_SHA,
        "original_events_sha256": JOURNAL_REPORT_SHA,
        "original_create_timeout_retained": True,
        "create_api_will_not_be_called": True,
        "expected_private_initial_head": HEAD,
        "expected_initial_files": INITIAL_FILES,
        "changed_payload_files": ["README.md"],
    }
    append(journal, "006-continuation-intent.json", intent, secrets, scanner)
    requested = False
    try:
        require(api.whoami()["name"] == "dylowisp", "authenticated_namespace_mismatch")
        initial = api.repo_info(
            REPO, repo_type="dataset", revision="main", files_metadata=True, timeout=120
        )
        require(
            initial.sha == HEAD and remote_inventory(initial) == INITIAL_FILES,
            "existing_repository_is_no_longer_the_reconciled_empty_head",
        )
        require(
            scanner.scan_tree(Path(plan["folder"]), secrets) == plan["files"],
            "snapshot_changed_before_parent_bound_commit",
        )
        append(
            journal,
            "007-continuation-preflight-verified.json",
            {
                "schema": 1,
                "phase": "continuation",
                "status": "private_empty_head_verified",
                "head": HEAD,
                "files": INITIAL_FILES,
            },
            secrets,
            scanner,
        )
        operations = [
            operation(path_in_repo=name, path_or_fileobj=Path(plan["folder"]) / name)
            for name in sorted(plan["files"])
        ]
        append(
            journal,
            "008-continuation-upload-intent.json",
            {
                "schema": 1,
                "phase": "continuation_upload",
                "status": "intent",
                "parent_commit": HEAD,
                "payload_files": 121,
                "new_payload_plan_sha256": plan["sha256"],
                "create_requests": 0,
            },
            secrets,
            scanner,
        )
        requested = True
        commit = api.create_commit(
            repo_id=REPO,
            repo_type="dataset",
            parent_commit=HEAD,
            revision="main",
            operations=operations,
            commit_message="Upload the reconciled experimental LedgerPe evaluation package",
            num_threads=1,
        )
        require(
            isinstance(commit.oid, str) and re.fullmatch(r"[0-9a-f]{40}", commit.oid),
            "returned_commit_revision_invalid",
        )
        append(
            journal,
            "009-continuation-upload-returned.json",
            {
                "schema": 1,
                "phase": "continuation_upload",
                "status": "returned",
                "revision": commit.oid,
            },
            secrets,
            scanner,
        )
        after = api.repo_info(
            REPO, repo_type="dataset", revision="main", files_metadata=True, timeout=120
        )
        require(
            after.sha == commit.oid, "private_main_head_differs_from_returned_commit"
        )
        actual = remote_inventory(after)
        require(
            set(actual) == set(plan["files"]) | set(INITIAL_FILES)
            and actual[".gitattributes"] == INITIAL_FILES[".gitattributes"],
            "complete122_file_inventory_and_original_attributes_required",
        )
        for name, entry in plan["files"].items():
            remote = actual[name]
            require(
                remote["bytes"] == entry["bytes"]
                and (
                    remote["lfs_sha256"] == entry["sha256"]
                    if remote["lfs_sha256"]
                    else remote["git_blob_sha1"] == entry["git_blob_sha1"]
                ),
                "remote_payload_file_size_or_digest_changed",
            )
        require(
            scanner.scan_tree(Path(plan["folder"]), secrets) == plan["files"],
            "snapshot_changed_during_upload",
        )
        require(
            [load(journal / name, secrets) for name in EVENT_NAMES] == events,
            "original_events_changed_during_continuation",
        )
        receipt = {
            "schema": 1,
            "status": "verified_private_experimental_backup",
            "repo_id": REPO,
            "repo_type": "dataset",
            "private": True,
            "revision": commit.oid,
            "plan_sha256": plan["sha256"],
            "inventory_sha256": plan["inventory_sha256"],
            "files": plan["files"],
            "journal": str(journal),
            "existing_repositories_modified": False,
            "public_release_performed": False,
            "artifact_role": "experimental_not_selected",
            "selection_effect": "none",
            "checked_at_utc": datetime.now(UTC).isoformat(),
        }
        audit = {
            "schema": 1,
            "status": "reviewed_existing_empty_repository_continuation_verified",
            "repo_id": REPO,
            "original_creation_timed_out": True,
            "original_plan_sha256": ORIGINAL_PLAN_SHA,
            "original_5_events_preserved": True,
            "original_create_retried": False,
            "creation_requests_in_continuation": 0,
            "first_payload_upload_completed": True,
            "existing_empty_target_was_modified": True,
            "preexisting_baseline_repositories_modified": False,
            "new_payload_plan_sha256": plan["sha256"],
            "before_head": HEAD,
            "after_head": commit.oid,
            "private": True,
            "payload_files": 121,
            "remote_files_including_attrs": 122,
            "files": actual,
            "normal_receipt_sha256": digest(
                (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
            ),
        }
        append(journal, "010-continuation-audit.json", audit, secrets, scanner)
        append(journal, "continuation-receipt.json", receipt, secrets, scanner)
        return receipt
    except BaseException as error:
        append(
            journal,
            "continuation-stopped.json",
            {
                "schema": 1,
                "status": "continuation_stopped_manual_reconciliation_required",
                "error_type": type(error).__name__,
                "commit_effect_unknown": requested,
                "automatic_retry_allowed": False,
                "create_requests": 0,
            },
            secrets,
            scanner,
        )
        raise


def bounded_api(token):
    import httpx  # noqa: PLC0415 -- optional continuation client
    from huggingface_hub import HfApi, set_client_factory  # noqa: PLC0415 -- optional continuation SDK
    from huggingface_hub.utils._http import default_client_factory  # noqa: PLC0415 -- pinned transport owner

    def factory():
        client = default_client_factory()
        client.timeout = httpx.Timeout(120)
        client.follow_redirects = False
        return client

    set_client_factory(factory)
    return HfApi(endpoint="https://huggingface.co", token=token)


def deadline(_signal, _frame):
    raise TimeoutError("continuation_300_second_deadline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-plan", type=Path, required=True)
    parser.add_argument("--new-plan", type=Path, required=True)
    parser.add_argument("--new-plan-sha256", required=True)
    parser.add_argument("--existence-proof", type=Path, required=True)
    parser.add_argument("--original-events-report", type=Path, required=True)
    parser.add_argument("--original-journal", type=Path, required=True)
    parser.add_argument("--upload-helper", type=Path, required=True)
    parser.add_argument("--expected-helper-sha256", required=True)
    parser.add_argument("--continue-upload", action="store_true")
    args = parser.parse_args()
    try:
        require(
            digest(Path(__file__).read_bytes()) == args.expected_helper_sha256,
            "reviewed_continuation_source_required",
        )
        scanner = load_scanner(args.upload_helper)
        secrets = scanner.configured_secrets(os.environ)
        original = load(args.original_plan, secrets)
        plan = load(args.new_plan, secrets)
        proof = load(args.existence_proof, secrets, EXISTENCE_SHA)
        report = load(args.original_events_report, secrets, JOURNAL_REPORT_SHA)
        events = validate(
            original,
            plan,
            args.new_plan_sha256,
            proof,
            report,
            args.original_journal,
            scanner,
            secrets,
        )
        result = {
            "schema": 1,
            "status": "local_continuation_inputs_validated_no_upload",
            "repo_id": REPO,
            "private": True,
            "initial_head": HEAD,
            "original_events": len(events),
            "new_payload_plan_sha256": plan["sha256"],
            "changed_files": ["README.md"],
            "payload_files": 121,
            "expected_remote_files": 122,
            "provider_mutations": False,
            "create_requests": 0,
        }
        if args.continue_upload:
            require(
                importlib.metadata.version("huggingface_hub") == "1.33.0",
                "pinned_hf_sdk_1330_required",
            )
            signal.signal(signal.SIGALRM, deadline)
            signal.setitimer(signal.ITIMER_REAL, 300)
            try:
                from huggingface_hub import CommitOperationAdd  # noqa: PLC0415 -- optional content upload SDK

                result = execute(
                    original,
                    plan,
                    events,
                    args.original_journal,
                    scanner,
                    secrets,
                    bounded_api(os.environ["HF_TOKEN"]),
                    CommitOperationAdd,
                )
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        scan(result, secrets)
        scan(json.dumps(result).encode(), secrets)
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        return 0
    except BaseException as error:
        sys.stderr.write(
            "Reviewed upload continuation stopped: "
            + type(error).__name__
            + "; preserve the original journal and continuation intent; reconcile read-only before any further action.\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
