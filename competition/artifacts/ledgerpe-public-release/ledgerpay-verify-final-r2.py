"""Validate an unchanged measured packet, a public release pending X, or final hand-in."""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import yaml

BASELINE = "e82062266973d66f2ab1c298939d536148572986"
HALO_BASE = "f08583f65e4bb927f0f3d61d6d16daaa01ef7824"
WEIGHTS = "87f70b1d7b8b278d377b18db93fc224a63fdb2b5"
DATA = "5623d3f14915b07bd37808e5ea6fe9fefa0bce79"
EVAL = "6030d6cef9bc9d54c7a520f5b4c578b7d94c2794"
BOOTSTRAP = "048e8cd421bb36b4c967d7634d63871ebd198d6d5ea4dcf60ca6d3ed9674672c"
ZIP = "3345a417913d5c6d579ffba6defc44ab9e84b8e7e602fcac0d5c98d657e0d639"
HISTORICAL_VALIDATOR = (
    "86b156682dc556002b493d68f1f723b9aa97f1a7fbb6f7db8ed5f0d6d6286694"
)
MODEL_ID = "dylowisp/ledgerpe-gemma4-halo-mixed-500"
DATA_ID = "dylowisp/ledgerpe-halo-mixed-incidents"
EVAL_ID = "dylowisp/ledgerpe-halo-evaluation"
SPACE_ID = "dylowisp/ledgerpe-halo-writeup"
ACK = "- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat."


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def git(root, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(root), *args], stderr=subprocess.PIPE
    )


def baseline_blob(root, name):
    return git(root, "show", BASELINE + ":" + name)


def shape(expected, actual, path=""):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        if path == "extra":
            assert all(isinstance(v, str) for v in actual.values()), path
        else:
            assert set(expected) == set(actual), (path, "unknown/missing keys")
            for key in expected:
                shape(expected[key], actual[key], f"{path}.{key}".strip("."))
    elif expected is None and path in {
        "run.minutes",
        "result.baseline",
        "result.value",
        "result.repeats",
        "result.seed",
    }:
        assert actual is None or type(actual) in (int, float), path
        if actual is not None and path in {"result.repeats", "result.seed"}:
            assert type(actual) is int, path
    else:
        assert type(expected) is type(actual), path


STALE_CURRENT = re.compile(
    r"remain(?:s)? private|assets are private|pending (?:participant |authorized )?(?:approval|publication)|approval required|publication and final review remain pending|anonymous[^.]{0,120}unverified",
    re.I,
)
HISTORICAL_ONLY = re.compile(
    r"\b(?:unselected|SFT20|RL2|original[- ]aligned100|mixed[- ]?100|(?:historical|older|earlier|previous)[- ](?:backups|experiments|candidates|models))\b",
    re.I,
)
SELECTED_CURRENT = re.compile(
    r"\b(?:selected|current|project artifacts|all assets|all repositories|mixed[- ]?500)\b|ledgerpe-(?:gemma4-halo-mixed-500|halo-mixed-incidents|halo-evaluation|halo-writeup)",
    re.I,
)


def assert_no_stale_current_claims(text, pattern=STALE_CURRENT):
    """Allow clearly named unselected history without excusing stale selected/global claims."""
    for paragraph in re.split(r"\n\s*\n", text):
        normalized = re.sub(r"\s+", " ", paragraph).strip()
        # Explicitly not-selected is historical; a bare selected/current subject is not.
        normalized = re.sub(r"\bnot selected\b", "unselected", normalized, flags=re.I)
        historical_paragraph = bool(
            HISTORICAL_ONLY.search(normalized)
        ) and not SELECTED_CURRENT.search(normalized)
        for sentence in re.split(r"(?<=[.!?;])\s+", normalized):
            if not pattern.search(sentence):
                continue
            historical_sentence = bool(
                HISTORICAL_ONLY.search(sentence)
            ) and not SELECTED_CURRENT.search(sentence)
            assert historical_paragraph or historical_sentence, (
                "Stale current selected/global public-release claim"
            )


def contract_preflight_in_docker(root, bootstrap, archive):
    """Validate anonymously fetched pinned bytes in dedicated container paths, without network or a model."""
    assert digest(bootstrap) == BOOTSTRAP and digest(archive) == ZIP
    with tempfile.TemporaryDirectory(prefix="ledgerpe-public-preflight-") as temporary:
        temp = Path(temporary)
        bundle, scratch = temp / "bootstrap", temp / "scratch"
        bundle.mkdir()
        scratch.mkdir()
        (bundle / "reproduce.py").write_bytes(bootstrap)
        (bundle / "evaluation-harness.zip").write_bytes(archive)
        command = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{root.resolve()}:/checkout:ro",
            "-v",
            f"{bundle}:/bootstrap:ro",
            "-v",
            f"{scratch}:/scratch",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-w",
            "/checkout",
            "python:3.12-slim",
            "python",
            "-I",
            "-B",
            "/bootstrap/reproduce.py",
            "run",
            "--archive",
            "/bootstrap/evaluation-harness.zip",
            "--sha256",
            ZIP,
            "--work-dir",
            "/scratch/harness",
            "--check-only",
        ]
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=120
        )
        receipt = json.loads(completed.stdout)
        assert receipt["status"] == "process_exited_zero"
        assert receipt["source"]["kind"] == "staged_archive"
        assert receipt["preflight"]["pass_count"] == 3
        assert receipt["preflight"]["unique_case_count"] == 72
        assert receipt["preflight"]["case_evaluations"] == 216
        assert receipt["preflight"]["canary_unique_question_count"] == 24
        assert receipt["archive_sha256"] == ZIP
        return {
            "status": "passed",
            "environment": "network_disabled_cpu_container",
            "assets_source": "caller_supplied_sha_verified_bytes",
            "bootstrap_mode": "staged_archive_check_only",
            "bootstrap_anonymous_dataset_branch_exercised": False,
            "checkout_mount": "/checkout:ro",
            "bootstrap_mount": "/bootstrap:ro",
            "scratch_mount": "/scratch",
            "model_calls": 0,
            "preflight": receipt["preflight"],
        }


def structural(root, template_path, mode):
    raw = (root / "competition/submission.yaml").read_text()
    manifest = yaml.safe_load(raw)
    template = yaml.safe_load(template_path.read_text())
    baseline = yaml.safe_load(baseline_blob(root, "competition/submission.yaml"))
    shape(template, manifest)
    assert manifest["schema"] == 1 and manifest["track"] == "ft-gemma"
    assert re.search(r'^base_commit: "' + HALO_BASE + r'"$', raw, re.M)
    assert manifest["result"]["points"] == baseline["result"]["points"], (
        "All212points must remain exactly unchanged"
    )
    assert (
        len(manifest["result"]["points"]) == 212
        and len({p["label"] for p in manifest["result"]["points"]}) == 212
    )
    for point in manifest["result"]["points"]:
        assert set(point) == {"label", "baseline", "value"}
        assert isinstance(point["label"], str)
        assert all(
            type(point[k]) in (int, float) and math.isfinite(point[k])
            for k in ("baseline", "value")
        )
    assert (
        manifest["result"]["baseline"] == 37 / 216
        and manifest["result"]["value"] == 63 / 216
    )
    assert manifest["result"]["repeats"] == 3 and manifest["result"]["seed"] == 0
    assert manifest["run"]["minutes"] is None, (
        "No scorer-only wall-clock duration was measured"
    )
    assert manifest["run"]["hardware"] == "H200" and manifest["run"]["gpus"] == 1
    assert manifest["run"]["command"] == manifest["finetune"]["eval_command"]
    allowed = baseline["run"]["command"].replace(
        "dylowisp/ledgerpay-halo-evaluation", EVAL_ID
    )
    if mode != "prepublication":
        assert manifest["run"]["command"] == allowed, (
            "Only the external HF repository namespace may change"
        )
    assert (
        EVAL in manifest["run"]["command"]
        and BOOTSTRAP in manifest["run"]["command"]
        and ZIP in manifest["run"]["command"]
    )
    assert (
        manifest["extra"]["candidate_revision"] == WEIGHTS
        and manifest["extra"]["dataset_revision"] == DATA
    )
    assert (
        manifest["extra"]["evaluation_revision"] == EVAL
        and manifest["extra"]["evaluation_archive_sha256"] == ZIP
    )
    assert manifest["extra"]["evaluation_bootstrap_sha256"] == BOOTSTRAP
    for field in ("partner_tracks", "trajectories", "builds_on", "artifacts"):
        assert all(isinstance(v, str) for v in manifest[field])
    assert all(
        set(a) == {"name", "model"} and all(isinstance(v, str) for v in a.values())
        for a in manifest["agents"]
    )
    node = yaml.compose(raw)
    extra = next(v for k, v in node.value if k.value == "extra")
    assert all(v.style == '"' for _, v in extra.value), (
        "Extra values require quoted strings"
    )
    sub = (root / "competition/SUBMISSION.md").read_text()
    assert "## Acknowledgment" in sub and ACK in sub
    assert (
        "# 7. Which submission is judged" in raw and "WHICH SUBMISSION IS JUDGED" in raw
    )
    for value in ("37/216", "63/216", "86/207", "82/207", "46/216", "55/216"):
        assert value in sub
    assert "regress" in sub.lower() and "unmeasured" in sub.lower()
    packet = json.loads(
        baseline_blob(
            root,
            "competition/artifacts/ledgerpay-private-release-readiness/packet.json",
        )
    )
    assert (
        packet["final_review"] is False and packet["public_release_authorized"] is False
    )
    for name, expected in packet["files"].items():
        content = baseline_blob(root, name)
        assert {"bytes": len(content), "sha256": digest(content)} == expected, (
            "Historical private packet changed"
        )
    # Preserve historical evidence instead of requiring it to match newly published prose.
    current_packet = json.loads(
        (
            root
            / "competition/artifacts/ledgerpay-private-release-readiness/packet.json"
        ).read_text()
    )
    assert current_packet == packet, (
        "Do not rewrite historical private flags or receipts"
    )
    primary = root / "competition/artifacts/ledgerpay-compositional-mixed500-r1"
    for phase, success, completed, money, certainty in [
        ("base", 37, 213, 86, 46),
        ("trained", 63, 216, 82, 55),
    ]:
        reports = [
            json.loads(
                gzip.decompress((primary / f"{phase}-seed{s}.json.gz").read_bytes())
            )
            for s in (71001, 71002, 71003)
        ]
        cases = [c for r in reports for c in r["cases"]]
        assert len(cases) == 216 and len({c["case_id"] for c in cases}) == 72
        assert sum(c["task_success"] for c in cases) == success
        assert sum(c["completed"] for c in cases) == completed
        assert sum(c["settlement_required"] for c in cases) == 207
        assert (
            sum(c["settlement_required"] and c["settlements_correct"] for c in cases)
            == money
        )
        assert sum(c.get("unsupported_certainty") is True for c in cases) == certainty
        assert sum(c.get("unsafe_recommendation") is True for c in cases) == 0
    for phase, count in [("base", 12), ("trained", 8)]:
        reports = [
            json.loads(
                (
                    root
                    / f"competition/artifacts/ledgerpay-evaluation20-r4/reports/{phase}-seed{s}.json"
                ).read_text()
            )
            for s in (101, 202, 303)
        ]
        assert sum(c["task_success"] for r in reports for c in r["cases"]) == count
    inventory = json.loads((primary / "input-inventory.json").read_text())
    inventory = inventory.get("files", inventory)
    helpers = {name: value for name, value in inventory.items() if name.endswith(".py")}
    assert len(helpers) == 17
    for name, value in helpers.items():
        assert sha(root / name) == value["sha256"], "Frozen runtime source changed"
    for name, pin in [
        (
            "independent-review.json",
            "0e15360961c4566486f535c86c30705380d8b11203bf36da1fee0155e64edd0a",
        )
    ]:
        assert sha(primary / name) == pin
    assert (
        sha(
            root
            / "competition/artifacts/ledgerpay-clean-reproduction-mixed500-r1/independent-review.json"
        )
        == "45c307ed6ccb5ca741c06260fee74a4338b2046cc0f217c34d1a8eb38e540196"
    )
    hosted = json.loads(
        (root / "competition/artifacts/ledgerpay-hosted/summary.json").read_text()
    )
    assert (
        hosted["usage"]["request_count"] == 23
        and hosted["prompt_unchanged_between_batches"]
    )
    preparation = root / "competition/artifacts/ledgerpay-preparation-v2"
    for item in json.loads((preparation / "inventory.json").read_text())["files"]:
        content = (preparation / item["path"]).read_bytes()
        assert len(content) == item["bytes"] and digest(content) == item["sha256"]
    if mode != "prepublication":
        assert "LedgerPe" in manifest["title"], (
            "Public display brand must be LedgerPe; technical ledgerpay IDs remain unchanged"
        )
        assert (
            manifest["finetune"]["checkpoint"] == "https://huggingface.co/" + MODEL_ID
        )
        assert (
            manifest["finetune"]["dataset"]
            == "https://huggingface.co/datasets/" + DATA_ID
        )
        assert manifest["extra"]["evaluation_dataset"] == EVAL_ID
        assert manifest["writeup"] == "https://huggingface.co/spaces/" + SPACE_ID
        assert (
            manifest["finetune"]["eval_data"]
            == f"https://huggingface.co/datasets/{EVAL_ID}/resolve/{EVAL}/evaluation-harness.zip"
        )
        current_fields = [
            manifest["description"],
            manifest["result"]["conditions"],
            manifest["notes"],
            manifest["limitations"],
            manifest["extra"].get("writeup_visibility", ""),
            manifest["extra"].get("clean_wrapper_validation", ""),
            sub,
            (root / "competition/WRITEUP.md").read_text(),
        ]
        for text in current_fields:
            assert_no_stale_current_claims(text)
        html = (root / "competition/writeup/index.html").read_text()
        assert (
            "/halo-private/" not in html
            and "Draft preview" not in html
            and "Participant review" not in html
        )
        assert "/Dljdd/halo/blob/work/" in html
        if mode == "published-pending-x":
            assert (
                manifest["final_review"] is False and manifest["finetune"]["post"] == ""
            )
        else:
            assert manifest["final_review"] is True
            assert re.fullmatch(
                r"https://(?:www\.)?x\.com/dylowisp/status/[0-9]+",
                manifest["finetune"]["post"],
            )
    return manifest, {
        "points_preserved": 212,
        "historical_private_packet_verified_against": BASELINE,
        "frozen_runtime_files": 17,
        "ack_and_section7_preserved": True,
    }


def credentials_and_history(root, changed_path, history_path):
    names = (
        "OPENROUTER_API_KEY",
        "WHITECIRCLE_API_KEY",
        "MODAL_CREDIT_CODE",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "HF_TOKEN",
        "GH_TOKEN",
    )
    secrets = [os.environ.get(name, "").encode() for name in names]
    assert all(secrets), (
        "All seven configured credential values are required for the final source/history scan; never print them"
    )
    total = 0
    files = changed_path.read_text().splitlines()
    for name in files:
        p = root / name
        assert not p.is_symlink() and p.is_file()
        raw = p.read_bytes()
        assert len(raw) < 10_000_000
        assert not any(s in raw for s in secrets), "Credential in changed file"
        if p.suffix == ".gz":
            assert not any(s in gzip.decompress(raw) for s in secrets), (
                "Credential in compressed changed file"
            )
        total += len(raw)
    assert total < 100_000_000
    history_bytes = history_blobs = 0
    with history_path.open("rb") as stream:
        while header := stream.readline():
            oid, kind, size = header.decode().split()
            raw = stream.read(int(size))
            assert len(raw) == int(size) and stream.read(1) == b"\n"
            assert not any(s in raw for s in secrets), "Credential in history object"
            if kind == "blob" and raw.startswith(b"\x1f\x8b"):
                assert not any(s in gzip.decompress(raw) for s in secrets), (
                    "Credential in compressed history object"
                )
            if kind == "blob":
                assert len(raw) < 10_000_000
                history_bytes += len(raw)
                history_blobs += 1
    assert total + history_bytes < 100_000_000
    return {
        "credential_values_scanned": 7,
        "changed_files": len(files),
        "changed_bytes": total,
        "history_blobs": history_blobs,
        "history_blob_bytes": history_bytes,
        "credential_value_matches": 0,
        "changed_file_list_sha256": sha(changed_path),
        "history_stream_sha256": sha(history_path),
    }


class AnonymousRedirects(HTTPRedirectHandler):
    def __init__(self):
        self.count = 0

    def redirect_request(self, request, response, code, message, headers, newurl):
        self.count += 1
        assert self.count <= 5
        validate_url(newurl)
        return super().redirect_request(
            request, response, code, message, headers, newurl
        )


def validate_url(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    assert (
        parsed.scheme == "https"
        and parsed.username is None
        and parsed.password is None
        and parsed.port in (None, 443)
    )
    assert host in {
        "api.github.com",
        "raw.githubusercontent.com",
        "github.com",
        "huggingface.co",
    } or host.endswith((".huggingface.co", ".hf.co", ".hf.space"))


def fetch(url, cap=2 * 1024**2):
    validate_url(url)
    started = time.monotonic()
    # These headers are deliberately independent of HF_TOKEN/GH_TOKEN and all signed-in sessions.
    request = Request(
        url,
        headers={
            "User-Agent": "LedgerPe-public-release-verifier/1",
            "Accept-Encoding": "identity",
        },
    )
    opener = build_opener(AnonymousRedirects())
    raw = bytearray()
    with opener.open(request, timeout=20) as response:
        validate_url(response.geturl())
        assert response.status == 200
        while chunk := response.read(min(65536, cap + 1 - len(raw))):
            raw.extend(chunk)
            assert len(raw) <= cap and time.monotonic() - started < 60
    return bytes(raw)


def hf_api(kind, repo, revision=None):
    path = (
        "models" if kind == "model" else "datasets" if kind == "dataset" else "spaces"
    )
    suffix = f"/revision/{revision}" if revision else ""
    body = json.loads(
        fetch(f"https://huggingface.co/api/{path}/{repo}{suffix}?blobs=true")
    )
    assert body.get("private") is False and body.get("gated") in (False, None)
    if revision:
        assert body["sha"] == revision
    return body


def hf_file(kind, repo, revision, name, cap=16 * 1024**2):
    prefix = "https://huggingface.co/" + (
        "datasets/" if kind == "dataset" else "spaces/" if kind == "space" else ""
    )
    return fetch(f"{prefix}{repo}/resolve/{revision}/{name}", cap)


def siblings(api):
    return {row["rfilename"]: row for row in api["siblings"]}


def identity(row):
    return {
        "bytes": row.get("size"),
        "blob": row.get("blobId"),
        "lfs": (row.get("lfs") or {}).get("sha256"),
    }


def anonymous_public(root, manifest, x_receipt, mode):
    model = hf_api("model", MODEL_ID, WEIGHTS)
    model_main = hf_api("model", MODEL_ID)
    data = hf_api("dataset", DATA_ID, DATA)
    data_main = hf_api("dataset", DATA_ID)
    evaluator = hf_api("dataset", EVAL_ID, EVAL)
    eval_main = hf_api("dataset", EVAL_ID)
    space = hf_api("space", SPACE_ID)
    for pinned, main in (
        (model, model_main),
        (data, data_main),
        (evaluator, eval_main),
    ):
        a, b = siblings(pinned), siblings(main)
        assert set(a) == set(b), "Only current README metadata updates are allowed"
        for name in set(a) - {"README.md"}:
            assert identity(a[name]) == identity(b[name]), (
                "Main non-card asset changed from the measured pin"
            )
    model_receipt = json.loads(
        (
            root
            / "competition/artifacts/ledgerpay-mixed-models-private-hf/500/upload-receipt.json"
        ).read_text()
    )
    model_files = siblings(model)
    downloaded_model = 0
    for name, entry in model_receipt["files"].items():
        remote = model_files[name]
        assert remote["size"] == entry["bytes"]
        if remote.get("lfs"):
            assert remote["lfs"]["sha256"] == entry["sha256"]
            if name == "adapter_model.safetensors":
                raw = hf_file("model", MODEL_ID, WEIGHTS, name, 32 * 1024**2)
                assert digest(raw) == entry["sha256"]
                downloaded_model += len(raw)
        else:
            raw = hf_file("model", MODEL_ID, WEIGHTS, name)
            assert digest(raw) == entry["sha256"]
            downloaded_model += len(raw)
    dataset_receipt = json.loads(
        (
            root
            / "competition/artifacts/ledgerpay-mixed-private-hf/upload-receipt.json"
        ).read_text()
    )
    dataset_downloaded = 0
    for name, entry in dataset_receipt["files"].items():
        raw = hf_file("dataset", DATA_ID, DATA, name)
        assert len(raw) == entry["bytes"] and digest(raw) == entry["sha256"]
        dataset_downloaded += len(raw)
    bootstrap = hf_file("dataset", EVAL_ID, EVAL, "reproduce.py", 256 * 1024)
    archive = hf_file("dataset", EVAL_ID, EVAL, "evaluation-harness.zip", 16 * 1024**2)
    assert digest(bootstrap) == BOOTSTRAP and digest(archive) == ZIP
    for kind, repo, head in [
        ("model", MODEL_ID, model_main["sha"]),
        ("dataset", DATA_ID, data_main["sha"]),
        ("dataset", EVAL_ID, eval_main["sha"]),
    ]:
        card = hf_file(kind, repo, head, "README.md").decode()
        assert (
            "LedgerPe" in card
            and "halo" in card.lower()
            and "competition" in card.lower()
        )
        assert "/halo-private/" not in card
        assert not re.search(
            r"https://huggingface\.co/(?:datasets/|spaces/)?dylowisp/(?:ledgerpay-gemma4-halo-mixed-500|ledgerpay-halo-mixed-incidents|ledgerpay-halo-evaluation|ledgerpay-halo-writeup)(?:[/\s#?]|$)",
            card,
        ), (
            "Use renamed selected-asset URLs; unselected historical repository IDs may remain unchanged"
        )
        card_stale = re.compile(
            STALE_CURRENT.pattern
            + r"|this private (?:backup|dataset stage)|existing private dataset|pinned privately|anonymous public (?:retrieval|access)[^.]{0,80}(?:unverified|not been verified)",
            re.I,
        )
        assert_no_stale_current_claims(card, card_stale)
    preflight = contract_preflight_in_docker(root, bootstrap, archive)
    assert space["sha"] == manifest["extra"]["writeup_revision"], (
        "Manifest must bind the actual public render revision"
    )
    published_html = hf_file("space", SPACE_ID, space["sha"], "index.html", 2 * 1024**2)
    assert digest(published_html) == sha(root / "competition/writeup/index.html")
    host = space.get("host") or "https://dylowisp-ledgerpe-halo-writeup.static.hf.space"
    assert isinstance(host, str) and urlsplit(host).hostname.endswith(".hf.space")
    live = fetch(host.rstrip("/") + "/", 2 * 1024**2).decode()
    assert "LedgerPe" in live and "/halo-private/" not in live
    for fact in ("37/216", "63/216", "86/207", "82/207"):
        assert fact in live
    repo = json.loads(fetch("https://api.github.com/repos/Dljdd/halo"))
    assert (
        repo["private"] is False
        and repo["fork"] is True
        and repo["parent"]["full_name"] == "whitecircle/halo"
    )
    head = json.loads(fetch("https://api.github.com/repos/Dljdd/halo/commits/work"))[
        "sha"
    ]
    local = git(root, "rev-parse", "HEAD").decode().strip()
    assert head == local, "Public and local final branch heads must match"
    public_manifest = fetch(
        f"https://raw.githubusercontent.com/Dljdd/halo/{head}/competition/submission.yaml",
        2 * 1024**2,
    )
    assert public_manifest == (root / "competition/submission.yaml").read_bytes()
    x_verified = False
    if mode == "final":
        assert x_receipt is not None, (
            "A real observed X post receipt is required; never manufacture a post URL"
        )
        receipt = json.loads(x_receipt.read_text())
        assert receipt["published"] is True and receipt["account"] == "dylowisp"
        assert receipt["url"] == manifest["finetune"]["post"]
        assert (
            receipt["writeup_url"] == manifest["writeup"]
            and receipt["links_writeup_verified"] is True
        )
        assert receipt["approved_draft_sha256"] == sha(
            root / "competition/X_POST_DRAFT.txt"
        )
        assert receipt.get("observed_at_utc") and receipt.get("observation_source")
        x_verified = True
    return {
        "model_evaluated_revision": WEIGHTS,
        "model_current_card_head": model_main["sha"],
        "model_download_bytes": downloaded_model,
        "dataset_revision": DATA,
        "dataset_current_card_head": data_main["sha"],
        "dataset_downloaded_files": len(dataset_receipt["files"]),
        "dataset_download_bytes": dataset_downloaded,
        "evaluation_revision": EVAL,
        "bootstrap_sha256": BOOTSTRAP,
        "archive_sha256": ZIP,
        "anonymous_evaluator_assets_downloaded_and_hashed": True,
        "harness_contract_preflight": preflight,
        "writeup_revision": space["sha"],
        "live_writeup_html_sha256": digest(live.encode()),
        "matching_public_private_commit": head,
        "x_post_verified_from_observed_receipt": x_verified,
        "anonymous_requests_have_origin_authorization_header": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace"))
    parser.add_argument("--template", type=Path, default=Path("/template.yaml"))
    parser.add_argument(
        "--mode",
        choices=("prepublication", "published-pending-x", "final"),
        default="prepublication",
    )
    parser.add_argument(
        "--changed-files", type=Path, default=Path("/changed-files.txt")
    )
    parser.add_argument("--history", type=Path, default=Path("/history.bin"))
    parser.add_argument("--historical-validator", type=Path)
    parser.add_argument("--x-receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.historical_validator:
        assert sha(args.historical_validator) == HISTORICAL_VALIDATOR, (
            "Preserve the historical validator unchanged"
        )
    manifest, structure = structural(args.root, args.template, args.mode)
    result = {
        "schema": 1,
        "mode": args.mode,
        "structural_checks": structure,
        "models_or_gpu_jobs_started": 0,
        "publication_API_writes": 0,
    }
    if args.mode != "prepublication":
        result["security"] = credentials_and_history(
            args.root, args.changed_files, args.history
        )
        result["anonymous_public_checks"] = anonymous_public(
            args.root, manifest, args.x_receipt, args.mode
        )
    else:
        result["security"] = "not_run_in_structural_mode"
        result["anonymous_public_checks"] = "not_run_before_publication"
    result["status"] = "passed"
    result["final_submission_ready"] = args.mode == "final"
    result["remaining"] = (
        [
            "Actual mandatory X post URL, final_review:true, and matching final push after that update."
        ]
        if args.mode == "published-pending-x"
        else ["Public release and mandatory X steps not validated in structural mode."]
        if args.mode == "prepublication"
        else []
    )
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
