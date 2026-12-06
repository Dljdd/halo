"""Validate captured anonymous Space responses with exactly two reviewed HF head insertions."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

SOURCE = Path("/tmp/ledgerpe-public-anonymous-writeup-r1")
OUT = Path("/tmp/ledgerpe-public-anonymous-writeup-r2")
HTML_SHA = "4ec049b7f9119743c812d7e6709734bad8c76b76f02887fe1489300101155d95"
LIVE_SHA = "20aa1ee8fdf5e383c2a35b8f6727dc5d0ac6b907824649fe249dbbc5a9be809c"
SOURCE_SHA = "ef4e1ba41d051ad70232cddec485d8955bd22b862de0d225734520453ebf387d"
REPO = "dylowisp/ledgerpe-halo-writeup"
REVISION = "682721d9bdabff2d2dd9cac2c9fbaf7078aa47b7"
HEAD_SCRIPT = b'<script>window.huggingface={variables:{"SPACE_CREATOR_USER_ID":"6b12cbe08f9fd9997dd37215"}};</script>'
SOCIAL_META = b'<meta property="og:title" content="LedgerPe competition writeup"><meta property="og:image" content="https://cdn-thumbnails.huggingface.co/social-thumbnails/spaces/dylowisp/ledgerpe-halo-writeup.png"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="https://cdn-thumbnails.huggingface.co/social-thumbnails/spaces/dylowisp/ledgerpe-halo-writeup.png">'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_sha(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def checked(path, pin):
    raw = path.read_bytes()
    if sha(raw) != pin:
        raise ValueError("Evidence identity differs from reviewed capture")
    return raw


def main():
    if OUT.exists():
        raise ValueError("Preserve prior results")
    assert not any(
        os.environ.get(name)
        for name in (
            "HF_TOKEN",
            "GH_TOKEN",
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "MODAL_CREDIT_CODE",
            "OPENROUTER_API_KEY",
            "WHITECIRCLE_API_KEY",
        )
    )
    prior = json.loads(
        checked(
            SOURCE / "receipt.json",
            "96ddc209b887d56bb6cd7eaa31fe14355eacdc5fed6b1adfea1207f2a1f730dd",
        )
    )
    update = json.loads(
        checked(
            Path("/tmp/ledgerpe-writeup-release-content-update-receipt.json"),
            "5148e3edfdcc03e6c9403bcf037df498a95763f8e987fa47d77a8b275fd3ebdb",
        )
    )
    publish = json.loads(
        checked(
            Path("/tmp/ledgerpe-public-writeup-visibility-receipt.json"),
            "b896541c30c7e37b58aa9f588782bc42bc4444968039120a7f6d5b24bcdae247",
        )
    )
    assert (
        prior["revision"] == REVISION
        and publish["revision"] == REVISION
        and publish["repo_id"] == REPO
        and publish["private_after"] is False
    )
    assert (
        update["source_sha256"] == SOURCE_SHA
        and sha(
            Path(
                "/workspace/ledgerpay-public-verification-tools/verify_anonymous_space.py"
            ).read_bytes()
        )
        == prior["method_source_sha256"]
    )
    assert (
        prior["authorization_headers_sent"] is False
        and prior["credential_environment_names_present"] == []
    )
    responses = prior["responses"]
    assert len(responses) == 6 and all(r["HTTP_status"] == 200 for r in responses)
    metadata = (SOURCE / "anonymous-api-metadata.json").read_bytes()
    assert (
        sha(metadata) == responses[0]["sha256"]
        and len(metadata) == responses[0]["bytes"]
    )
    info = json.loads(metadata)
    assert (
        info["private"] is False and info["sdk"] == "static" and info["sha"] == REVISION
    )
    entries = {r["rfilename"]: r for r in info["siblings"]}
    expected = update["remote_file_sha256"]
    assert (
        set(entries)
        == set(expected)
        == {".gitattributes", "README.md", "index.html", "style.css"}
    )
    files = {}
    for name, pin in expected.items():
        raw = (SOURCE / "files" / name).read_bytes()
        assert sha(raw) == pin
        entry, old = entries[name], publish["files"][name]
        assert (
            len(raw) == entry["size"] == old["bytes"]
            and not entry.get("lfs")
            and git_sha(raw) == entry["blobId"] == old["git_blob_sha1"]
        )
        matching = [r for r in responses if r["requested"].endswith("/" + name)]
        assert (
            len(matching) == 1
            and matching[0]["sha256"] == pin
            and matching[0]["bytes"] == len(raw)
        )
        files[name] = {
            "bytes": len(raw),
            "sha256": sha(raw),
            "git_blob_sha1": git_sha(raw),
            "captured_anonymous_HTTP_status": 200,
        }
    live = checked(SOURCE / "live-index.html", LIVE_SHA)
    canonical = checked(SOURCE / "files/index.html", HTML_SHA)
    assert responses[-1]["sha256"] == LIVE_SHA and len(live) == responses[-1]["bytes"]
    assert (
        info["host"].rstrip("/") + "/" == responses[-1]["requested"]
        and responses[-1]["final"]
        == "https://dylowisp-ledgerpe-halo-writeup.static.hf.space/index.html"
    )
    assert live.count(HEAD_SCRIPT) == live.count(SOCIAL_META) == 1
    normalized = live.replace(b"<head>" + HEAD_SCRIPT, b"<head>", 1).replace(
        SOCIAL_META + b"</head>", b"</head>", 1
    )
    assert normalized == canonical and sha(normalized) == HTML_SHA
    body = lambda value: value.split(b"<body>", 1)[1].split(b"</body>", 1)[0]
    assert (
        body(live) == body(canonical)
        and f'<meta name="source-sha256" content="{SOURCE_SHA}">'.encode() in live
    )
    OUT.mkdir()
    receipt = {
        "schema": 1,
        "status": "passed",
        "verification_mode": "root_approved_prospective_r2_whitelist_applied_offline_to_preserved_actual_r1_anonymous_HTTP200_responses",
        "new_network_requests_this_method": 0,
        "actual_captured_logical_HTTP_GETs": 6,
        "captured_response_time_remains_original": True,
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "repo_id": REPO,
        "revision": REVISION,
        "private": False,
        "sdk": "static",
        "live_url": responses[-1]["final"],
        "static_host_from_API": info["host"],
        "files": files,
        "source_sha256": SOURCE_SHA,
        "repository_HTML_sha256": HTML_SHA,
        "raw_live_HTML_sha256": LIVE_SHA,
        "raw_live_HTML_equals_repository_HTML": False,
        "normalized_live_HTML_sha256": sha(normalized),
        "served_body_sha256": sha(body(live)),
        "served_body_exact_match": True,
        "source_meta_exact_match": True,
        "HF_platform_head_insertions": [
            {"bytes": len(raw), "sha256": sha(raw), "occurrences_removed": 1}
            for raw in (HEAD_SCRIPT, SOCIAL_META)
        ],
        "other_normalization": False,
        "original_strict_failure_receipt_sha256": "96ddc209b887d56bb6cd7eaa31fe14355eacdc5fed6b1adfea1207f2a1f730dd",
        "anonymous_api_metadata_sha256": sha(metadata),
        "method_source_sha256": sha(Path(__file__).read_bytes()),
        "three_asset_anonymous_receipt_sha256": "736f0d5adf238880d85a3cb6cef012175daacdb7cf4c4123c9b62b87d1d41f8c",
        "authorization_headers_sent": False,
        "credential_environment_names_present": [],
        "API_writes": 0,
        "GPU_jobs": 0,
        "model_quality_calls": 0,
        "primary_results_replaced": False,
    }
    raw = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    (OUT / "receipt.json").write_bytes(raw)
    print(
        json.dumps(
            {
                "status": "passed",
                "receipt": str(OUT / "receipt.json"),
                "receipt_sha256": sha(raw),
                "live": receipt["live_url"],
            }
        )
    )


if __name__ == "__main__":
    main()
