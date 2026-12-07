"""Update exactly seven reviewed content files in one existing public static Space.

Default: local validation only. --execute permits one parent-bound content commit.
Never creates repositories or changes visibility, hardware, SDK, secrets or settings.
"""

import argparse
import hashlib
import html
import json
import os
import re
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path

REPOSITORY = "dylowisp/ledgerpe-halo-writeup"
PARENT = "9a8b124ceb129cda9555921b3858d955f8b81e9d"
DEMO_URL = "https://dylowisp-ledgerpe-halo-writeup.static.hf.space/demo/index.html"
FILES = frozenset(
    {
        "index.html",
        "WRITEUP.md",
        "demo/index.html",
        "demo/examples.js",
        "demo/recorded.js",
        "demo/recorded-ui.js",
        "demo/recorded.css",
    }
)
CREDENTIALS = (
    "OPENROUTER_API_KEY",
    "WHITECIRCLE_API_KEY",
    "MODAL_CREDIT_CODE",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "HF_TOKEN",
    "GH_TOKEN",
)
MAX_FILE = 2 * 1024**2
MAX_TOTAL = 8 * 1024**2
PATTERN = re.compile(
    rb"hf_[A-Za-z0-9]{20,}|sk-or-v1-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def descriptor(raw):
    return {"bytes": len(raw), "sha256": digest(raw)}


def unique(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, "Duplicate JSON field")
        value[key] = item
    return value


def loads(raw):
    return json.loads(
        raw,
        object_pairs_hook=unique,
        parse_constant=lambda _: require(False, "Nonfinite JSON"),
    )


def read(path, limit=MAX_FILE):
    path = path.absolute()
    require(
        path.resolve() == path and path.is_file() and stat.S_ISREG(path.stat().st_mode),
        "Use regular unlinked files",
    )
    require(path.stat().st_size <= limit, "File exceeds its bound")
    return path.read_bytes()


def pin(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def safe_name(name):
    return (
        isinstance(name, str)
        and name
        and "\\" not in name
        and not Path(name).is_absolute()
        and all(part not in (".", "..") for part in name.split("/"))
    )


def credential_values():
    values = [os.environ.get(name, "") for name in CREDENTIALS]
    require(
        all(len(value) >= 8 for value in values),
        "All seven configured credential values are required for the release scan",
    )
    return [value.encode() for value in values]


def scan(value, secrets, depth=0):
    require(depth <= 20, "Nested content exceeds scan bound")
    if isinstance(value, bytes):
        require(
            not any(secret in value for secret in secrets)
            and not PATTERN.search(value),
            "Credential content found",
        )
        scan(value.decode("utf-8"), secrets, depth + 1)
    elif isinstance(value, str):
        raw = value.encode()
        require(
            not any(secret in raw for secret in secrets) and not PATTERN.search(raw),
            "Credential content found",
        )
        decoded = html.unescape(value)
        decoded = re.sub(
            r"\\+u([0-9a-fA-F]{4})", lambda match: chr(int(match.group(1), 16)), decoded
        )
        try:
            # Scan-only normalization: combine valid escaped UTF-16 surrogate pairs.
            # Publication bytes remain untouched; lone surrogates fail closed.
            decoded = decoded.encode("utf-16-le", errors="surrogatepass").decode(
                "utf-16-le"
            )
        except UnicodeError as exc:
            raise ValueError("Invalid Unicode surrogate in content scan") from exc
        if decoded != value:
            scan(decoded, secrets, depth + 1)
        try:
            nested = loads(value)
        except RecursionError as exc:
            raise ValueError("Nested JSON exceeds scan parser bound") from exc
        except (ValueError, TypeError):
            return
        if nested != value:
            scan(nested, secrets, depth + 1)
    elif isinstance(value, dict):
        for key, item in value.items():
            scan(key, secrets, depth + 1)
            scan(item, secrets, depth + 1)
    elif isinstance(value, list):
        for item in value:
            scan(item, secrets, depth + 1)


def load_receipt(path, expected, secrets):
    raw = read(path, 4 * 1024**2)
    require(descriptor(raw) == expected, "Receipt differs from its reviewed pin")
    value = loads(raw)
    scan(raw, secrets)
    scan(value, secrets)
    return value


def validate_local(
    stage,
    plan_path,
    expected_plan_sha256,
    dev_review_path,
    browser_path,
    writeup_review_path,
):
    require(pin(expected_plan_sha256), "Explicit reviewed plan SHA256 required")
    plan_raw = read(plan_path)
    require(
        digest(plan_raw) == expected_plan_sha256, "Plan differs from reviewed SHA256"
    )
    plan = loads(plan_raw)
    require(
        plan["schema"] == 1
        and plan["purpose"]
        == "approved_existing_space_writeup_and_recorded_demo_update",
        "Unknown content-update plan",
    )
    require(
        plan["repository"] == REPOSITORY and plan["parent_commit"] == PARENT,
        "Fixed existing Space or parent differs",
    )
    require(
        plan["publication_authorized"] is True
        and plan["sdk"] == "static"
        and plan["private"] is False,
        "Reviewed public/static publication required",
    )
    require(
        set(plan["files"]) == FILES, "Exactly seven reviewed content writes required"
    )
    require(
        plan["updater_sha256"] == digest(read(Path(__file__))),
        "Updater source differs from reviewed plan",
    )
    preserved = plan["preserved_files"]
    require(
        "index.html" in plan["prior_replaced_files"]
        and set(plan["prior_replaced_files"]).issubset(FILES),
        "Prior replaced-file inventory differs",
    )
    require(
        "README.md" in preserved and not set(preserved).intersection(FILES),
        "README and other configuration must be preserved",
    )
    for name, record in {
        **preserved,
        **plan["prior_replaced_files"],
        **plan["files"],
    }.items():
        require(
            safe_name(name)
            and set(record) == {"bytes", "sha256"}
            and type(record["bytes"]) is int
            and 0 <= record["bytes"] <= MAX_FILE
            and pin(record["sha256"]),
            "Invalid bounded file identity",
        )
    stage = stage.absolute()
    require(
        stage.resolve() == stage and stage.is_dir(),
        "Use a regular stage directory without linked ancestors",
    )
    actual = {}
    for item in stage.rglob("*"):
        name = item.relative_to(stage).as_posix()
        require(
            not item.is_symlink()
            and (item.is_dir() and name == "demo" or item.is_file() and name in FILES),
            "Stage contains an extra, linked or nonregular entry",
        )
        if item.is_file():
            actual[name] = read(item)
    require(
        set(actual) == FILES and sum(map(len, actual.values())) <= MAX_TOTAL,
        "Incomplete or oversized content stage",
    )
    secrets = credential_values()
    scan(plan_raw, secrets)
    for name, raw in actual.items():
        require(
            descriptor(raw) == plan["files"][name],
            "Staged file differs from reviewed plan",
        )
        scan(raw, secrets)
    dev_review = load_receipt(
        dev_review_path, plan["receipts"]["dev_independent_review"], secrets
    )
    browser = load_receipt(
        browser_path, plan["receipts"]["actual_replay_browser_check"], secrets
    )
    writeup = load_receipt(
        writeup_review_path, plan["receipts"]["writeup_review"], secrets
    )
    require(
        dev_review["status"] == "passed"
        and dev_review["split"] == "dev"
        and dev_review["all_identities_verified"] is True,
        "Completed independent actual DEV review required",
    )
    prefix = "window.ledgerPeRecorded = "
    data_text = actual["demo/recorded.js"].decode()
    require(
        data_text.startswith(prefix) and data_text.endswith(";\n"),
        "Use generated JSON-only replay data",
    )
    data = loads(data_text[len(prefix) : -2])
    scan(
        data, secrets
    )  # Includes decoded model responses, request JSON and nested escaped content.
    require(
        data["schema"] == 1
        and data["kind"] == "reviewed_recorded_development_run"
        and data["verified"] is True,
        "Actual reviewed replay required",
    )
    provenance = data["provenance"]
    require(
        "synthetic_unit_fixture" not in provenance
        and provenance["seed"] == 83001
        and provenance["new_model_calls"] == 0
        and provenance["test_or_canary_payloads_read"] is False,
        "Synthetic or incorrectly scoped replay cannot be published",
    )
    require(
        provenance["independent_review"] == plan["receipts"]["dev_independent_review"]
        and provenance["dev_manifest_sha256"] == dev_review["manifest_sha256"]
        and provenance["runtime_plan_sha256"] == dev_review["runtime_plan_sha256"],
        "Actual replay source/review/manifest bindings differ",
    )
    require(
        data["roles"] == ["base", "current", "candidate"]
        and [item["case"]["flow"] for item in data["examples"]]
        == ["onramp", "offramp", "swap"],
        "All preregistered flows and roles required",
    )
    for role in data["roles"]:
        source = provenance["sources"][role]
        for field, name in (
            ("report", f"{role}/seed83001.json"),
            ("serving_identity", f"{role}/serving-identity-base.json"),
        ):
            require(
                source[field] == dev_review["output_inventory"][name],
                "Role/source identity differs from independent review",
            )
        if role == "base":
            require(
                source["base_weight_inventory"]
                == dev_review["output_inventory"]["base/base-model-inventory.json"],
                "Base weight inventory differs",
            )
        else:
            require(
                source["model_copy"]
                == dev_review["output_inventory"][f"{role}/model-copy.json"]
                and pin(source["export_provenance_sha256"]),
                "Trained weight/export identity differs",
            )
    require(
        browser["status"] == "passed"
        and browser["recorded_sha256"] == plan["files"]["demo/recorded.js"]["sha256"]
        and browser["independent_review_sha256"]
        == provenance["independent_review"]["sha256"]
        and browser["dev_manifest_sha256"] == provenance["dev_manifest_sha256"],
        "Actual replay browser receipt differs",
    )
    require(
        browser["scope"] == "actual_recorded_development_UI_check_not_new_model_quality"
        and browser["no_model_or_provider_calls"] is True,
        "Actual browser check scope differs",
    )
    expected_points = {
        (width, flow, role)
        for width in (1440, 390)
        for flow in ("onramp", "offramp", "swap")
        for role in data["roles"]
    }
    checks = browser["checks"]
    require(
        len(checks) == 18
        and {(row["width"], row["flow"], row["role"]) for row in checks}
        == expected_points,
        "All eighteen browser combinations required",
    )
    require(
        all(
            all(
                row[key] is True
                for key in (
                    "raw_responses_preserved",
                    "canonical_audit_preserved",
                    "observed_citation_links_only",
                    "model_claims_unmodified",
                    "keyboard",
                )
            )
            for row in checks
        ),
        "A replay browser check failed",
    )
    require(
        len(browser["viewports"]) == 2
        and {row["width"] for row in browser["viewports"]} == {1440, 390}
        and all(
            row["flow_role_combinations"] == 9
            and all(
                row[key] is True
                for key in ("no_external_requests", "no_page_errors", "no_http_errors")
            )
            for row in browser["viewports"]
        ),
        "Clean desktop/mobile browser checks required",
    )
    require(
        set(browser["source_sha256"])
        == {
            "index.html",
            "examples.js",
            "recorded.js",
            "recorded-ui.js",
            "recorded.css",
        }
        and all(
            browser["source_sha256"][name] == plan["files"]["demo/" + name]["sha256"]
            for name in browser["source_sha256"]
        ),
        "Demo bytes changed since actual browser check",
    )
    require(
        writeup["status"] == "passed"
        and writeup["source_markdown_sha256"] == plan["files"]["WRITEUP.md"]["sha256"]
        and writeup["rendered_html_sha256"] == plan["files"]["index.html"]["sha256"],
        "Actual reviewed writeup/source pins differ",
    )
    document = actual["index.html"].decode()
    require(
        "LedgerPe" in document
        and "demo/index.html" in document
        and f'<meta name="source-sha256" content="{plan["files"]["WRITEUP.md"]["sha256"]}">'
        in document,
        "Writeup must bind its Markdown source and link the demo",
    )
    require(
        not re.search(
            r"<(?:script|iframe|form|img|link|object|embed)\b", document, re.IGNORECASE
        ),
        "Writeup must remain a static document without active/external assets",
    )
    return (
        plan,
        actual,
        {
            "status": "local_validation_passed",
            "repository": REPOSITORY,
            "parent_commit": PARENT,
            "plan_sha256": expected_plan_sha256,
            "file_count": 7,
            "credential_values_scanned": 7,
            "credential_matches": 0,
            "demo_url_after_publication": DEMO_URL,
        },
    )


class Journal:
    def __init__(self, path, intent):
        self.path = path.absolute()
        require(
            self.path.resolve() == self.path, "Journal may not use linked ancestors"
        )
        self.previous = None
        with self.path.open("x") as stream:
            self._write(stream, intent)
        descriptor_fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor_fd)
        finally:
            os.close(descriptor_fd)

    def _write(self, stream, event):
        row = {
            **event,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "previous_event_sha256": self.previous,
        }
        line = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())
        self.previous = digest(line.encode())

    def append(self, event):
        with self.path.open("a") as stream:
            self._write(stream, event)


def verify_remote(api, download, revision, expected):
    info = api.space_info(
        REPOSITORY, revision=revision, files_metadata=True, timeout=30
    )
    require(
        info.id == REPOSITORY
        and info.private is False
        and info.sdk == "static"
        and info.sha == revision,
        "Existing public static Space identity/revision differs",
    )
    roster = {item.rfilename: item.size for item in info.siblings}
    require(
        roster == {name: pin["bytes"] for name, pin in expected.items()},
        "Remote file roster/size differs from reviewed inventory",
    )
    for name, record in sorted(expected.items()):
        local = Path(
            download(
                REPOSITORY,
                name,
                repo_type="space",
                revision=revision,
                token=False,
                endpoint="https://huggingface.co",
            )
        )
        require(
            descriptor(read(local.resolve())) == record,
            "Remote file bytes differ from reviewed inventory",
        )
    return info


def free_static_runtime(api):
    runtime = api.get_space_runtime(REPOSITORY)
    require(
        runtime.hardware in (None, "cpu-basic")
        and runtime.requested_hardware in (None, "cpu-basic"),
        "Only existing free/static hardware is in scope",
    )


def execute(plan, contents, local_receipt, journal_path):
    require(
        not journal_path.exists(),
        "Existing intent requires read-only reconciliation; never retry blindly",
    )
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi(endpoint="https://huggingface.co")
    require(api.whoami()["name"] == "dylowisp", "Authenticated account differs")
    before = api.space_info(REPOSITORY, timeout=30)
    require(
        before.sha == PARENT and before.private is False and before.sdk == "static",
        "Reviewed parent/public/static state changed",
    )
    free_static_runtime(api)
    before_files = {**plan["preserved_files"], **plan["prior_replaced_files"]}
    require(
        set(plan["prior_replaced_files"]).issubset(FILES), "Unknown prior replaced file"
    )
    verify_remote(api, hf_hub_download, PARENT, before_files)
    journal = Journal(
        journal_path,
        {
            **local_receipt,
            "status": "commit_intent_before_provider_effect",
            "changed_files": plan["files"],
            "preserved_files": plan["preserved_files"],
            "visibility_settings_hardware_secrets_unchanged": True,
        },
    )
    revision = None
    try:
        committed = api.create_commit(
            REPOSITORY,
            repo_type="space",
            revision="main",
            parent_commit=PARENT,
            operations=[
                CommitOperationAdd(path_in_repo=name, path_or_fileobj=raw)
                for name, raw in sorted(contents.items())
            ],
            commit_message="Update reviewed LedgerPe writeup and recorded DEV investigation demo",
            num_threads=1,
        )
        revision = committed.oid
        journal.append(
            {
                "status": "commit_returned_remote_verification_pending",
                "revision": revision,
            }
        )
        require(
            isinstance(revision, str)
            and re.fullmatch(r"[0-9a-f]{40}", revision) is not None,
            "Unexpected commit revision",
        )
        current = api.space_info(REPOSITORY, timeout=30)
        require(current.sha == revision, "Space main advanced during verification")
        free_static_runtime(api)
        verify_remote(
            api, hf_hub_download, revision, {**plan["preserved_files"], **plan["files"]}
        )
        journal.append(
            {
                "status": "remote_content_verified",
                "revision": revision,
                "demo_url": DEMO_URL,
                "anonymous_live_route_verified": False,
                "preserved_readme_sha256": plan["preserved_files"]["README.md"][
                    "sha256"
                ],
            }
        )
        return {
            **local_receipt,
            "status": "remote_content_verified",
            "revision": revision,
            "anonymous_live_route_verified": False,
        }
    except BaseException as exc:
        journal.append(
            {
                "status": "needs_readonly_reconciliation_no_retry",
                "revision_if_returned": revision,
                "failure_type": type(exc).__name__,
            }
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--dev-review", type=Path, required=True)
    parser.add_argument("--browser-check", type=Path, required=True)
    parser.add_argument("--writeup-review", type=Path, required=True)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    plan, contents, receipt = validate_local(
        args.stage,
        args.plan,
        args.plan_sha256,
        args.dev_review,
        args.browser_check,
        args.writeup_review,
    )
    if args.execute:
        require(
            args.journal is not None,
            "Execution requires a fresh append-only intent journal",
        )
        receipt = execute(plan, contents, receipt, args.journal)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(
            "Reviewed Space update failed: "
            + type(exc).__name__
            + "; inspect local inputs or append-only journal; no automatic retry\n"
        )
        raise SystemExit(1) from None
