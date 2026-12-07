"""Prepare exact experimental snapshots or upload them once to one of three NEW private repositories."""

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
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
MAX_FILE = 128 * 1024**2
MAX_STAGE = 512 * 1024**2
MAX_EXPANDED = 256 * 1024**2


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def safe_root(path):
    require(
        path.is_absolute() and path.resolve() == path and not path.is_symlink(),
        "canonical_regular_path_required",
    )


def safe_name(name):
    path = PurePosixPath(name)
    require(
        isinstance(name, str)
        and 0 < len(name) <= 240
        and not path.is_absolute()
        and str(path) == name
        and len(path.parts) <= 8,
        "unsafe_relative_path",
    )
    for index, part in enumerate(path.parts):
        require(
            (part == ".gitattributes" and len(path.parts) == 1)
            or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}", part),
            "hidden_or_unsafe_path_component",
        )
    return path


def safe_archive_name(name):
    """Validate a bounded canonical archive path without interpreting hidden names or extracting files."""
    require(
        isinstance(name, str) and 0 < len(name) <= 240 and "\\" not in name,
        "unsafe_archive_member_path",
    )
    path = PurePosixPath(name)
    require(
        not path.is_absolute() and str(path) == name and len(path.parts) <= 8,
        "unsafe_archive_member_path",
    )
    require(
        all(
            part not in (".", "..") and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", part)
            for part in path.parts
        ),
        "unsafe_archive_member_component",
    )
    return path


def configured_secrets(environment):
    values = [environment.get(name, "").encode() for name in SECRET_NAMES]
    require(
        all(values) and all(len(value) <= 8192 for value in values),
        "all_seven_configured_secret_values_required",
    )
    return tuple(values)


def scan_stream(stream, secrets, cap, size=None):
    total, overlap = 0, b""
    digest = hashlib.sha256()
    git = (
        hashlib.sha1(b"blob " + str(size).encode() + b"\0")
        if size is not None
        else None
    )
    retain = max(map(len, secrets)) - 1
    while chunk := stream.read(1024 * 1024):
        total += len(chunk)
        require(total <= cap, "scan_size_cap_exceeded")
        require(
            not any(value in overlap + chunk for value in secrets),
            "credential_found_in_stage",
        )
        overlap = (overlap + chunk)[-retain:] if retain else b""
        digest.update(chunk)
        if git is not None:
            git.update(chunk)
    require(size is None or total == size, "file_size_changed_during_scan")
    return {
        "bytes": total,
        "sha256": digest.hexdigest(),
        **({"git_blob_sha1": git.hexdigest()} if git else {}),
    }


def scan_expanded(stream, name, secrets, budget, depth):
    require(depth <= 3, "archive_nesting_cap_exceeded")
    with tempfile.SpooledTemporaryFile(max_size=8 * 1024**2) as content:
        total, overlap = 0, b""
        retain = max(map(len, secrets)) - 1
        while chunk := stream.read(1024 * 1024):
            total += len(chunk)
            budget[0] += len(chunk)
            require(
                total <= MAX_EXPANDED and budget[0] <= MAX_EXPANDED,
                "shared_archive_expansion_cap_exceeded",
            )
            require(
                not any(value in overlap + chunk for value in secrets),
                "credential_found_in_expanded_archive",
            )
            overlap = (overlap + chunk)[-retain:] if retain else b""
            content.write(chunk)
        content.seek(0)
        magic = content.read(4)
        content.seek(0)
        if magic.startswith(b"\x1f\x8b") or name.endswith(".gz"):
            with gzip.GzipFile(fileobj=content, mode="rb") as decoded:
                scan_expanded(
                    decoded, name.removesuffix(".gz"), secrets, budget, depth + 1
                )
        elif zipfile.is_zipfile(content):
            with zipfile.ZipFile(content) as archive:
                members = archive.infolist()
                require(
                    len(members) <= 512
                    and len({item.filename for item in members}) == len(members)
                    and sum(item.file_size for item in members) <= MAX_EXPANDED,
                    "zip_expansion_or_duplicate_member_refused",
                )
                for item in members:
                    safe_archive_name(item.filename.removesuffix("/"))
                    require(
                        not stat.S_ISLNK(item.external_attr >> 16)
                        and not item.flag_bits & 1,
                        "zip_symlink_or_encryption_refused",
                    )
                    if item.is_dir():
                        continue
                    require(
                        0 <= item.file_size <= MAX_FILE, "zip_member_size_cap_exceeded"
                    )
                    with archive.open(item) as decoded:
                        scan_expanded(
                            decoded, item.filename, secrets, budget, depth + 1
                        )


def scan_file(path, secrets, budget=None):
    safe_root(path)
    require(
        path.is_file()
        and not path.is_symlink()
        and 0 < path.stat().st_size <= MAX_FILE,
        "unsafe_or_oversize_file",
    )
    size = path.stat().st_size
    with path.open("rb") as stream:
        magic = stream.read(4)
        stream.seek(0)
        record = scan_stream(stream, secrets, MAX_FILE, size)
        if (
            path.name.endswith(".gz")
            or magic.startswith(b"\x1f\x8b")
            or zipfile.is_zipfile(path)
        ):
            stream.seek(0)
            scan_expanded(
                stream, path.name, secrets, [0] if budget is None else budget, 0
            )
    return record


def scan_tree(folder, secrets):
    safe_root(folder)
    require(folder.is_dir(), "stage_directory_required")
    records, expansion_budget = {}, [0]
    for path in sorted(folder.rglob("*")):
        name = str(path.relative_to(folder))
        safe_name(name)
        require(
            not path.is_symlink()
            and (path.is_file() or path.is_dir())
            and path.resolve().is_relative_to(folder),
            "symlink_or_special_path_refused",
        )
        if path.is_dir():
            require(any(path.iterdir()), "empty_stage_directory_refused")
            continue
        records[name] = scan_file(path, secrets, expansion_budget)
        require(
            len(records) <= 256
            and sum(entry["bytes"] for entry in records.values()) <= MAX_STAGE,
            "stage_size_or_file_count_cap_exceeded",
        )
    require(records and "README.md" in records, "stage_readme_required")
    card = (folder / "README.md").read_text()
    require(
        "LedgerPe" in card
        and "competition" in card.lower()
        and "experimental" in card.lower(),
        "experimental_competition_card_required",
    )
    return records


def load_document(path, cap=4 * 1024**2):
    safe_root(path)
    require(
        path.is_file() and 0 < path.stat().st_size <= cap, "bounded_json_file_required"
    )
    raw = path.read_bytes()
    value = json.loads(raw)
    require(isinstance(value, dict), "json_object_required")
    return raw, value


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_write(path, value):
    raw = json.dumps(value, sort_keys=True, indent=2).encode() + b"\n"
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)


def prepare(
    repo_id,
    source,
    source_manifest,
    output,
    journal_root,
    evidence,
    checkpoint_review,
    environment,
):
    require(repo_id in REPOSITORIES, "only_three_new_experimental_repositories_allowed")
    safe_root(source)
    safe_root(output)
    safe_root(journal_root)
    require(
        not output.exists()
        and not output.is_relative_to(source)
        and not source.is_relative_to(output),
        "fresh_disjoint_snapshot_required",
    )
    require(
        all(
            not journal_root.is_relative_to(path)
            and not path.is_relative_to(journal_root)
            for path in (source, output)
        ),
        "journal_must_be_disjoint_from_source_and_snapshot",
    )
    secrets = configured_secrets(environment)
    manifest_raw, manifest = load_document(source_manifest)
    require(
        isinstance(manifest.get("files"), dict), "exact_source_file_manifest_required"
    )
    records = scan_tree(source, secrets)
    require(
        {
            name: {"bytes": entry["bytes"], "sha256": entry["sha256"]}
            for name, entry in records.items()
        }
        == manifest["files"],
        "source_differs_from_exact_manifest",
    )
    evidence_documents = {}
    for label, path in (
        ("study-review", evidence),
        ("checkpoint-review", checkpoint_review),
    ):
        if path is not None:
            raw, document = load_document(path)
            scan_stream(io.BytesIO(raw), secrets, 4 * 1024**2, len(raw))
            evidence_documents[label] = (raw, document)
    require(evidence is not None, "reviewed_study_evidence_required")
    if REPOSITORIES[repo_id] == "model":
        require(
            checkpoint_review is not None,
            "completed_model_review_and_checkpoint_inventory_required",
        )
        result = evidence_documents["study-review"][1]
        inventory = evidence_documents["checkpoint-review"][1]
        require(
            result.get("status") == "complete_review"
            and result.get("training_verified") is True
            and result.get("export_plan_inputs_ready") is True
            and result.get("run_name") == "ledgerpe-contrastive-500-v2"
            and type(result.get("global_step")) is int
            and result.get("global_step") == 500
            and type(result.get("resume_from_step")) is int
            and result.get("resume_from_step") == 499
            and type(result.get("native_runtime_proof_rows")) is int
            and result.get("native_runtime_proof_rows") == 3238
            and result.get("training_source_sha256")
            == "7b3f44905d0ac24b226edf9ab64ddfa5729940f5608ffc33340776ce64eaa5f3",
            "actual_completed_contrastive500_review_required",
        )
        require(
            inventory.get("sha256")
            == result.get("checkpoint_inventory_sha256")
            == sha(json.dumps(inventory.get("files"), sort_keys=True).encode()),
            "model_checkpoint_review_digest_changed",
        )
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            require(
                name in records
                and {key: records[name][key] for key in ("bytes", "sha256")}
                == inventory["files"].get(name),
                "model_adapter_differs_from_completed_checkpoint",
            )
    output.mkdir(parents=True, exist_ok=False)
    staged, proof = output / "files", output / "evidence"
    staged.mkdir()
    proof.mkdir()
    for name in records:
        target = staged / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target, follow_symlinks=False)
    require(
        scan_tree(source, secrets) == records and scan_tree(staged, secrets) == records,
        "source_or_snapshot_changed_during_copy",
    )
    evidence_records = {}
    for label, (raw, _document) in evidence_documents.items():
        target = proof / (label + ".json")
        target.write_bytes(raw)
        evidence_records[str(target.relative_to(output))] = scan_file(target, secrets)
    plan = {
        "schema": 1,
        "repo_id": repo_id,
        "repo_type": REPOSITORIES[repo_id],
        "private": True,
        "create_transport": "one_bounded_POST_visibility_private_no_redirect_no_retry",
        "commit_transport": "one_parent_bound_SDK_commit_attempt_LFS_transfers_may_retry",
        "existing_repo_policy": "create_new_only_exist_ok_false_no_retry",
        "artifact_role": "experimental_not_selected",
        "selection_effect": "none",
        "quality_gain_asserted": False,
        "source": str(source),
        "source_manifest_sha256": sha(manifest_raw),
        "snapshot": str(output),
        "folder": str(staged),
        "files": records,
        "inventory_sha256": sha(canonical(records)),
        "evidence_files": evidence_records,
        "journal_root": str(journal_root),
        "allowed_initial_server_files": [".gitattributes"],
        "secret_scan": {
            "configured_values_checked": 7,
            "names": list(SECRET_NAMES),
            "raw_gzip_and_zip_members_checked": True,
            "matches": 0,
        },
        "helper_source_sha256": sha(Path(__file__).read_bytes()),
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "public_visibility_change_authorized": False,
    }
    plan["sha256"] = sha(canonical(plan))
    durable_write(output / "plan.json", plan)
    return plan


class Journal:
    def __init__(self, root, plan):
        safe_root(root)
        require(root.parent.is_dir(), "journal_parent_must_already_exist")
        root.mkdir(exist_ok=True, mode=0o700)
        sync_directory(root.parent)
        self.path = root / plan["repo_id"].split("/")[1]
        self.path.mkdir(mode=0o700, exist_ok=False)
        sync_directory(root)
        self.index = 0
        self.plan_sha = plan["sha256"]
        durable_write(self.path / "plan.json", plan)

    def record(self, phase, status, **fields):
        self.index += 1
        value = {
            "schema": 1,
            "sequence": self.index,
            "plan_sha256": self.plan_sha,
            "phase": phase,
            "status": status,
            "at_utc": datetime.now(UTC).isoformat(),
            **fields,
        }
        durable_write(self.path / f"{self.index:03d}-{phase}-{status}.json", value)

    def invoke(self, phase, operation, mutation=False, **details):
        self.record(phase, "intent", mutation=mutation, **details)
        try:
            result = operation()
        except Exception as error:
            self.record(
                phase,
                "failed-or-unknown",
                mutation=mutation,
                remote_effect_unknown=mutation,
                error_type=type(error).__name__,
                automatic_retry_allowed=False,
            )
            raise
        return result


def remote_identity(item):
    lfs = getattr(item, "lfs", None)
    return {
        "bytes": item.size,
        "blob_id": getattr(item, "blob_id", None),
        "lfs_sha256": getattr(lfs, "sha256", None) if lfs is not None else None,
    }


def single_create_private_repo(
    api, repo_id, *, repo_type, private, exist_ok, post=None
):
    """One bounded create POST; never enter the SDK's unbounded conflicting-operation retry loop."""
    require(
        repo_id in REPOSITORIES
        and repo_type == REPOSITORIES[repo_id]
        and private is True
        and exist_ok is False
        and api.endpoint == "https://huggingface.co",
        "single_private_new_repo_request_required",
    )
    if post is None:
        from huggingface_hub.utils import get_session  # noqa: PLC0415 -- optional upload SDK transport

        post = get_session().post
    response = post(
        "https://huggingface.co/api/repos/create",
        headers=api._build_hf_headers(token=api.token),
        json={
            "name": repo_id.split("/")[1],
            "organization": "dylowisp",
            "visibility": "private",
            "type": repo_type,
        },
        timeout=30,
        follow_redirects=False,
    )
    require(
        response.status_code in (200, 201),
        "single_private_create_failed_or_unknown_no_retry",
    )
    return {"created_repo_id": repo_id}


def submit(plan, expected_sha, environment, api, operation_type, creator=None):
    require(
        plan.get("repo_id") in REPOSITORIES
        and plan.get("repo_type") == REPOSITORIES[plan["repo_id"]]
        and plan.get("private") is True
        and plan.get("artifact_role") == "experimental_not_selected"
        and plan.get("selection_effect") == "none"
        and plan.get("quality_gain_asserted") is False
        and plan.get("public_visibility_change_authorized") is False,
        "only_unselected_new_private_experimental_repositories_allowed",
    )
    require(
        plan.get("sha256")
        == expected_sha
        == sha(canonical({k: v for k, v in plan.items() if k != "sha256"}))
        and plan.get("helper_source_sha256") == sha(Path(__file__).read_bytes()),
        "exact_reviewed_plan_and_helper_source_required",
    )
    require(
        api.endpoint == "https://huggingface.co",
        "known_hf_endpoint_required_before_authentication",
    )
    secrets = configured_secrets(environment)
    snapshot, folder = Path(plan["snapshot"]), Path(plan["folder"])
    safe_root(snapshot)
    journal_root = Path(plan["journal_root"])
    safe_root(journal_root)
    require(
        not journal_root.is_relative_to(snapshot)
        and not snapshot.is_relative_to(journal_root),
        "journal_must_be_disjoint_from_snapshot",
    )
    require(
        folder == snapshot / "files"
        and scan_tree(folder, secrets) == plan["files"]
        and sha(canonical(plan["files"])) == plan["inventory_sha256"],
        "immutable_snapshot_changed",
    )
    for name, entry in plan["evidence_files"].items():
        safe_name(name)
        require(scan_file(snapshot / name, secrets) == entry, "review_evidence_changed")
    journal = Journal(Path(plan["journal_root"]), plan)
    try:
        identity = journal.invoke("identity", api.whoami)
        require(
            identity.get("name") == "dylowisp",
            "authenticated_participant_namespace_mismatch",
        )
        journal.record("identity", "verified", account="dylowisp")
        journal.invoke(
            "create",
            lambda: (single_create_private_repo if creator is None else creator)(
                api,
                plan["repo_id"],
                repo_type=plan["repo_type"],
                private=True,
                exist_ok=False,
            ),
            mutation=True,
            repo_id=plan["repo_id"],
            private=True,
            exist_ok=False,
        )
        journal.record(
            "create", "returned", repo_id=plan["repo_id"], private_requested=True
        )
        initial = journal.invoke(
            "initial-info",
            lambda: api.repo_info(
                plan["repo_id"], repo_type=plan["repo_type"], files_metadata=True
            ),
        )
        require(
            initial.private is True
            and isinstance(initial.sha, str)
            and re.fullmatch(r"[0-9a-f]{40}", initial.sha),
            "new_repository_privacy_or_initial_head_unverified",
        )
        bootstrap = {row.rfilename: remote_identity(row) for row in initial.siblings}
        require(
            set(bootstrap) <= {".gitattributes"},
            "new_repository_has_unexpected_initial_files",
        )
        journal.record(
            "initial-info",
            "verified",
            revision=initial.sha,
            private=True,
            initial_files=bootstrap,
        )
        require(
            scan_tree(folder, secrets) == plan["files"],
            "snapshot_changed_before_commit",
        )
        operations = [
            operation_type(path_in_repo=name, path_or_fileobj=folder / name)
            for name in sorted(plan["files"])
        ]
        commit = journal.invoke(
            "upload",
            lambda: api.create_commit(
                repo_id=plan["repo_id"],
                repo_type=plan["repo_type"],
                operations=operations,
                parent_commit=initial.sha,
                commit_message="Archive the experimental LedgerPe study privately",
            ),
            mutation=True,
            parent_commit=initial.sha,
            inventory_sha256=plan["inventory_sha256"],
            file_count=len(operations),
        )
        require(
            isinstance(commit.oid, str) and re.fullmatch(r"[0-9a-f]{40}", commit.oid),
            "uploaded_commit_oid_unverified",
        )
        journal.record("upload", "returned", revision=commit.oid)
        remote = journal.invoke(
            "verify",
            lambda: api.repo_info(
                plan["repo_id"],
                repo_type=plan["repo_type"],
                revision=commit.oid,
                files_metadata=True,
            ),
        )
        require(
            remote.private is True and remote.sha == commit.oid,
            "uploaded_revision_or_privacy_changed",
        )
        siblings = {row.rfilename: row for row in remote.siblings}
        require(
            set(siblings) == set(plan["files"]) | set(bootstrap),
            "remote_file_inventory_differs",
        )
        for name, entry in plan["files"].items():
            actual = remote_identity(siblings[name])
            require(
                actual["bytes"] == entry["bytes"]
                and (
                    (actual["lfs_sha256"] == entry["sha256"])
                    if actual["lfs_sha256"]
                    else actual["blob_id"] == entry["git_blob_sha1"]
                ),
                "remote_file_digest_or_size_differs",
            )
        for name, entry in bootstrap.items():
            if name not in plan["files"]:
                require(
                    remote_identity(siblings[name]) == entry,
                    "initial_server_file_changed",
                )
        require(
            scan_tree(folder, secrets) == plan["files"],
            "snapshot_changed_during_upload",
        )
        head = journal.invoke(
            "head", lambda: api.repo_info(plan["repo_id"], repo_type=plan["repo_type"])
        )
        require(
            head.private is True and head.sha == commit.oid,
            "private_main_head_not_equal_to_uploaded_commit",
        )
        result = {
            "schema": 1,
            "status": "verified_private_experimental_backup",
            "repo_id": plan["repo_id"],
            "repo_type": plan["repo_type"],
            "private": True,
            "revision": commit.oid,
            "plan_sha256": plan["sha256"],
            "inventory_sha256": plan["inventory_sha256"],
            "files": plan["files"],
            "journal": str(journal.path),
            "existing_repositories_modified": False,
            "public_release_performed": False,
            "artifact_role": "experimental_not_selected",
            "selection_effect": "none",
            "checked_at_utc": datetime.now(UTC).isoformat(),
        }
        journal.record(
            "verification",
            "complete",
            revision=commit.oid,
            private=True,
            selection_effect="none",
        )
        durable_write(journal.path / "receipt.json", result)
        return result
    except Exception as error:
        journal.record(
            "attempt",
            "stopped",
            error_type=type(error).__name__,
            automatic_retry_allowed=False,
            requires_manual_reconciliation=True,
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("inventory")
    inventory.add_argument("--source", type=Path, required=True)
    inventory.add_argument("--output", type=Path, required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--repo-id", choices=tuple(REPOSITORIES), required=True)
    prep.add_argument("--source", type=Path, required=True)
    prep.add_argument("--source-manifest", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--journal-root", type=Path, required=True)
    prep.add_argument("--evidence", type=Path, required=True)
    prep.add_argument("--checkpoint-review", type=Path)
    upload = commands.add_parser("submit")
    upload.add_argument("--plan", type=Path, required=True)
    upload.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.command == "inventory":
            safe_root(args.output)
            require(
                not args.output.is_relative_to(args.source),
                "inventory_must_be_outside_source",
            )
            records = scan_tree(args.source, configured_secrets(os.environ))
            result = {
                "schema": 1,
                "files": {
                    name: {"bytes": value["bytes"], "sha256": value["sha256"]}
                    for name, value in records.items()
                },
                "secret_values_scanned": 7,
                "matches": 0,
            }
            durable_write(args.output, result)
        elif args.command == "prepare":
            result = prepare(
                args.repo_id,
                args.source,
                args.source_manifest,
                args.output,
                args.journal_root,
                args.evidence,
                args.checkpoint_review,
                os.environ,
            )
        else:
            require(
                importlib.metadata.version("huggingface_hub") == "1.33.0",
                "reviewed_hf_sdk_1330_required",
            )
            from huggingface_hub import CommitOperationAdd, HfApi  # noqa: PLC0415 -- optional private upload SDK

            result = submit(
                load_document(args.plan)[1],
                args.expected_plan_sha256,
                os.environ,
                HfApi(token=os.environ["HF_TOKEN"]),
                CommitOperationAdd,
            )
        sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
        return 0
    except Exception as error:
        sys.stderr.write(
            "Experimental private staging/upload stopped. Error type: "
            + type(error).__name__
            + "; retain the journal and reconcile any pending remote effect before retrying.\n"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
