"""Prepare/check, or explicitly publish, one material README disclosure on the existing model."""

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

REPO = "dylowisp/ledgerpe-gemma4-halo-mixed-500"
PARENT = "6984bb9e0a93e4f28997747448f2a9ea1f7f1361"
WEIGHTS = "87f70b1d7b8b278d377b18db93fc224a63fdb2b5"
DEV_SHA = "808e138a0ab6b42b11ad2be723f68a296ecb96b10362fd2549c1d784e2505f9c"
TEST_SHA = "f3cf99e4ecf027e84e93cfe7837e2e59182152364c7d61850f38b666857ff08f"
ORIGINAL_SHA = "18d08d276830b9e7bab8a01c04bc325614340ba059d7873037a142db65edf591"
NAMES = (
    "OPENROUTER_API_KEY",
    "WHITECIRCLE_API_KEY",
    "MODAL_CREDIT_CODE",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "HF_TOKEN",
    "GH_TOKEN",
)
PATTERN = re.compile(
    rb"hf_[A-Za-z0-9]{20,}|sk-or-v1-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def read(path):
    path = path.absolute()
    need(
        path.resolve() == path and path.is_file() and path.stat().st_size <= 256_000,
        "Use bounded regular unlinked files",
    )
    return path.read_bytes()


def scan(raw):
    values = [os.environ.get(name, "").encode() for name in NAMES]
    need(
        all(len(value) >= 8 for value in values),
        "All seven configured scan values required",
    )
    need(
        not any(value in raw for value in values) and not PATTERN.search(raw),
        "Credential content found",
    )


def section(dev, test):
    need(
        dev["status"] == "passed"
        and dev["split"] == "dev"
        and dev["candidate_passed_development"] is False,
        "Actual failed-candidate DEV review required",
    )
    need(
        test["status"] == "passed"
        and test["split"] == "test"
        and test["all_identities_verified"] is True
        and test["dev_review_sha256"] == DEV_SHA,
        "Actual identity-reviewed confirmation required",
    )
    need(
        test["candidate_confirmation_evaluated"] is False
        and test["candidate_passed_development"] is False
        and test["candidate_search_or_reselection"] is False,
        "No candidate promotion/reselection allowed",
    )
    totals = test["payment_totals"]
    b, c = totals["base"], totals["current"]
    need(
        (
            b["case_count"],
            c["case_count"],
            b["success_count"],
            c["success_count"],
            b["completed_count"],
            c["completed_count"],
            b["correct_required_settlements"],
            c["correct_required_settlements"],
            b["required_settlement_count"],
            c["required_settlement_count"],
            b["unsupported_certainty_count"],
            c["unsupported_certainty_count"],
        )
        == (216, 216, 18, 27, 216, 191, 0, 0, 180, 180, 12, 72),
        "Reviewed confirmation totals differ",
    )
    need(
        test["payment_statistical_units"]
        == {
            "case_evaluations_per_arm": 216,
            "pair_clusters": 36,
            "seeds": 3,
            "unique_cases": 72,
        },
        "Confirmation statistical units differ",
    )
    text = """## Later prospective confirmation: substantial regressions

**The original task-success gain does not establish reliable payment reconciliation.**
A later frozen prospective confirmation evaluated this same public adapter against
its pinned base. Task-success episodes increased, but completion and unsupported
certainty regressed substantially; neither arm passed any required supported
settlement check. These results do not support production payment use.

| Prospective confirmation | Base | This unchanged adapter |
|---|---:|---:|
| Task-success episodes | 18/216 | 27/216 |
| Completed episodes | 216/216 | 191/216 |
| Correct required supported settlements | 0/180 | 0/180 |
| Unsupported certainty (lower is better) | 12/216 | 72/216 |
| Unsafe recommendations | 0/216 | 0/216 |
| Anatomy canary correct | 57/72 | 57/72 |

All 25 incomplete adapter episodes were protocol errors and remain in the
216-episode denominator. The supported-settlement metric checks both reported
amounts and their canonical supporting evidence; it is not an arithmetic-only
score. Both canary arms had zero invalid or absent answer letters.
All three confirmation points are retained below; each cell gives base → adapter.

| Inference seed | Task success | Completed | Supported settlements | Unsupported certainty | Canary correct |
|---|---:|---:|---:|---:|---:|
"""
    for index, seed in enumerate((84001, 84002, 84003)):
        left, right = (
            test["payment_points"][role][index] for role in ("base", "current")
        )
        ca, cb = (test["canary_points"][role][index] for role in ("base", "current"))
        need(
            left["seed"] == right["seed"] == ca["seed"] == cb["seed"] == seed,
            "Confirmation seed order differs",
        )
        need(
            left["unsafe_recommendation_count"]
            == right["unsafe_recommendation_count"]
            == ca["invalid_or_absent_letter"]
            == cb["invalid_or_absent_letter"]
            == 0,
            "Unexpected unsafe/invalid result",
        )
        text += f"| {seed} | {left['success_count']}/72 → {right['success_count']}/72 | {left['completed_count']}/72 → {right['completed_count']}/72 | {left['correct_required_settlements']}/60 → {right['correct_required_settlements']}/60 | {left['unsupported_certainty_count']}/72 → {right['unsupported_certainty_count']}/72 | {ca['correct']}/24 → {cb['correct']}/24 |\n"
    text += (
        """
These are 72 unique fictional payment incidents in 36 counterfactual pairs,
repeated under three inference seeds, not 216 independent items. The anatomy
canary contains 24 unique questions repeated three times, not 72 independent
questions or a broad capability assessment. This prospective benchmark is
separate from the original primary benchmark; their counts must not be pooled.

A new experimental candidate failed its preregistered DEV gate and was excluded
from confirmation. It did not replace this public model. The historical primary
**37/216 → 63/216** task result and its disclosed regressions remain below;
this later evidence does not overwrite or reselect that measurement.

Evidence: [independent DEV review](https://github.com/Dljdd/halo/blob/work/competition/artifacts/ledgerpe-improvement-v2/development-result/independent-review.json),
SHA256 `"""
        + DEV_SHA
        + """`; and
[independent confirmation review](https://github.com/Dljdd/halo/blob/work/competition/artifacts/ledgerpe-improvement-v2/confirmation-result/independent-review.json),
SHA256 `"""
        + TEST_SHA
        + """`.
The immutable evaluated weight revision remains `"""
        + WEIGHTS
        + """`.
This disclosure changes README documentation only; no weight, tokenizer, source,
training-state or license file changes.
"""
    )
    return text.encode()


def compose(original, disclosure):
    heading = re.search(rb"^# [^\r\n]+\r?\n", original, re.MULTILINE)
    need(
        heading is not None and original.startswith(b"---\n"),
        "Existing card frontmatter/title missing",
    )
    return (
        original[: heading.end()]
        + b"\n"
        + disclosure
        + b"\n"
        + original[heading.end() :]
    )


def inventory(info):
    return {
        item.rfilename: {
            "bytes": item.size,
            "git_blob_sha1": item.blob_id,
            "lfs_sha256": item.lfs.sha256 if item.lfs else None,
        }
        for item in info.siblings
    }


def local(args):
    raw = read(args.manifest)
    need(sha(raw) == args.manifest_sha256, "Explicit reviewed manifest pin differs")
    plan = json.loads(raw)
    need(
        plan["schema"] == 1
        and plan["repository"] == REPO
        and plan["parent_commit"] == PARENT
        and plan["publication_authorized"] is True,
        "Fixed reviewed repository/parent required",
    )
    need(plan["updater_sha256"] == sha(read(Path(__file__))), "Updater source differs")
    baseline_raw = read(args.baseline_inventory)
    need(
        sha(baseline_raw) == plan["baseline_inventory_sha256"],
        "Parent inventory pin differs",
    )
    baseline = json.loads(baseline_raw)
    need(
        baseline["repository"] == REPO
        and baseline["revision"] == PARENT
        and baseline["private"] is False
        and baseline["authenticated"] is False
        and baseline["provider_mutations"] == 0,
        "Anonymous public parent proof differs",
    )
    original = read(args.original_readme)
    need(
        sha(original) == ORIGINAL_SHA == baseline["readme"]["sha256"],
        "Actual parent README differs",
    )
    need(
        baseline["files"]["README.md"]
        == {"bytes": len(original), "git_blob_sha1": blob(original), "lfs_sha256": None}
        and len(baseline["files"]) == 25,
        "All25 parent entries required (24 non-README preserved)",
    )
    dev_raw, test_raw = read(args.dev_review), read(args.test_review)
    need(
        sha(dev_raw) == DEV_SHA and sha(test_raw) == TEST_SHA,
        "Actual DEV/confirmation evidence differs",
    )
    disclosure = section(json.loads(dev_raw), json.loads(test_raw))
    need(read(args.disclosure) == disclosure, "Disclosure differs from actual evidence")
    need(
        args.readme.name == "README.md"
        and set(p.name for p in args.readme.parent.iterdir()) == {"README.md"},
        "Stage must contain only README.md",
    )
    payload = read(args.readme)
    need(
        payload == compose(original, disclosure) and len(payload) <= 64_000,
        "Only exact disclosure insertion is permitted",
    )
    need(
        plan["readme"] == {"bytes": len(payload), "sha256": sha(payload)}
        and plan["disclosure_sha256"] == sha(disclosure),
        "Reviewed README/disclosure pin differs",
    )
    for item in (raw, baseline_raw, original, dev_raw, test_raw, disclosure, payload):
        scan(item)
    return plan, baseline, payload


def event(path, value, first=False):
    raw = (
        json.dumps(
            {**value, "recorded_at_utc": datetime.now(UTC).isoformat()}, sort_keys=True
        )
        + "\n"
    ).encode()
    scan(raw)
    with path.open("xb" if first else "ab") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    if first:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def apply(plan, baseline, payload, journal):
    need(
        not journal.exists() and not journal.is_symlink(),
        "Existing intent requires read-only reconciliation; no blind retry",
    )
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

    api = HfApi(endpoint="https://huggingface.co")
    need(api.whoami()["name"] == "dylowisp", "Authenticated owner differs")
    before = api.repo_info(
        REPO, repo_type="model", revision="main", files_metadata=True
    )
    need(
        before.id == REPO
        and before.private is False
        and before.sha == PARENT
        and inventory(before) == baseline["files"],
        "Existing public parent/files changed",
    )
    remote = Path(
        hf_hub_download(
            REPO,
            "README.md",
            repo_type="model",
            revision=PARENT,
            token=False,
            endpoint="https://huggingface.co",
        )
    ).resolve()
    need(
        sha(read(remote)) == ORIGINAL_SHA,
        "Anonymous current parent README body differs",
    )
    event(
        journal,
        {
            "status": "commit_intent_before_provider_effect",
            "repository": REPO,
            "parent_commit": PARENT,
            "manifest_sha256": plan["manifest_file_sha256"],
            "readme_sha256": sha(payload),
            "DEV_review_sha256": DEV_SHA,
            "TEST_review_sha256": TEST_SHA,
            "only_path": "README.md",
            "non_readme_files_preserved": 24,
        },
        True,
    )
    revision = None
    try:
        commit = api.create_commit(
            REPO,
            repo_type="model",
            revision="main",
            parent_commit=PARENT,
            create_pr=False,
            operations=[
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=payload)
            ],
            commit_message="Disclose prospective confirmation regressions without changing weights",
            num_threads=1,
        )
        revision = commit.oid
        event(
            journal,
            {"status": "commit_returned_verification_pending", "revision": revision},
        )
        after = api.repo_info(
            REPO, repo_type="model", revision="main", files_metadata=True
        )
        expected = dict(baseline["files"])
        expected["README.md"] = {
            "bytes": len(payload),
            "git_blob_sha1": blob(payload),
            "lfs_sha256": None,
        }
        need(
            after.id == REPO
            and after.private is False
            and after.sha == revision
            and inventory(after) == expected,
            "README-only post-commit verification failed",
        )
        event(
            journal,
            {
                "status": "README_only_verified",
                "revision": revision,
                "non_readme_files_unchanged": True,
                "evaluated_weight_revision_unchanged": WEIGHTS,
                "anonymous_live_verification": False,
            },
        )
        return {
            "status": "README_only_verified",
            "revision": revision,
            "non_readme_files_unchanged": True,
        }
    except BaseException as exc:
        event(
            journal,
            {
                "status": "needs_readonly_reconciliation_no_retry",
                "revision_if_returned": revision,
                "failure_type": type(exc).__name__,
            },
        )
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "manifest",
        "baseline-inventory",
        "original-readme",
        "dev-review",
        "test-review",
        "disclosure",
        "readme",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--journal", type=Path)
    args = p.parse_args()
    plan, baseline, payload = local(args)
    plan["manifest_file_sha256"] = args.manifest_sha256
    if args.execute:
        need(args.journal is not None, "Fresh durable intent journal required")
        result = apply(plan, baseline, payload, args.journal)
    else:
        result = {
            "status": "local_review_passed_no_API_calls",
            "repository": REPO,
            "parent_commit": PARENT,
            "readme_sha256": sha(payload),
            "non_readme_files_preserved": 24,
        }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Model disclosure update stopped: "
            + type(exc).__name__
            + "; inspect local inputs/intent, no automatic retry"
        ) from None
