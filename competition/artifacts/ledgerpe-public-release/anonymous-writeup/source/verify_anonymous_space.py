"""Verify the exact published LedgerPe static Space anonymously; perform no mutations."""

import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = "dylowisp/ledgerpe-halo-writeup"
REVISION = "682721d9bdabff2d2dd9cac2c9fbaf7078aa47b7"
HTML_SHA = "4ec049b7f9119743c812d7e6709734bad8c76b76f02887fe1489300101155d95"
SOURCE_SHA = "ef4e1ba41d051ad70232cddec485d8955bd22b862de0d225734520453ebf387d"
OUTPUT = Path("/tmp/ledgerpe-public-anonymous-writeup-r1")
RECEIPTS = {
    "content-update": (
        "/tmp/ledgerpe-writeup-release-content-update-receipt.json",
        "5148e3edfdcc03e6c9403bcf037df498a95763f8e987fa47d77a8b275fd3ebdb",
    ),
    "rename": (
        "/tmp/ledgerpe-writeup-repository-rename.json",
        "7f0782f4de8b0f83b8e0fd583412b6bd0e0c6404c7bf6dd2ddf874dbd6bce9a9",
    ),
    "visibility": (
        "/tmp/ledgerpe-public-writeup-visibility-receipt.json",
        "b896541c30c7e37b58aa9f588782bc42bc4444968039120a7f6d5b24bcdae247",
    ),
}
ALLOWED_ENV = frozenset(
    (
        "PATH",
        "LANG",
        "LC_ALL",
        "TZ",
        "HOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_HUB_DISABLE_TELEMETRY",
        "PYTHONDONTWRITEBYTECODE",
    )
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_sha(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def check_url(url, static_hosts):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
        or parsed.fragment
    ):
        raise ValueError("Untrusted URL")
    if not (
        host == "huggingface.co"
        or host.endswith(".huggingface.co")
        or host.endswith(".hf.co")
        or host in static_hosts
    ):
        raise ValueError("Unexpected HTTP host")


class Redirects(HTTPRedirectHandler):
    def __init__(self, static_hosts):
        self.static_hosts = static_hosts

    def redirect_request(self, request, response, code, message, headers, newurl):
        check_url(newurl, self.static_hosts)
        if request.has_header("Authorization"):
            raise ValueError("Authorization header forbidden")
        return super().redirect_request(
            request, response, code, message, headers, newurl
        )


class Reader:
    def __init__(self):
        self.hosts = set()
        self.total = 0
        self.requests = 0
        self.urls = []
        self.opener = build_opener(Redirects(self.hosts))

    def get(self, url, limit=1024 * 1024):
        check_url(url, self.hosts)
        self.requests += 1
        started = time.monotonic()
        raw = bytearray()
        request = Request(
            url,
            headers={
                "Accept-Encoding": "identity",
                "User-Agent": "ledgerpe-anonymous-static-check/1",
            },
        )
        with self.opener.open(request, timeout=30) as response:
            check_url(response.geturl(), self.hosts)
            if response.status != 200:
                raise ValueError("HTTP 200 required")
            while chunk := response.read(min(65536, limit + 1 - len(raw))):
                raw.extend(chunk)
                self.total += len(chunk)
                if (
                    len(raw) > limit
                    or self.total > 2 * 1024 * 1024
                    or time.monotonic() - started > 120
                ):
                    raise ValueError("Read bound exceeded")
            final = response.geturl()
        self.urls.append(
            {
                "requested": url,
                "final": final,
                "HTTP_status": 200,
                "bytes": len(raw),
                "sha256": sha(raw),
            }
        )
        return bytes(raw)


def main():
    if set(os.environ) - ALLOWED_ENV:
        raise ValueError("Unexpected environment variable")
    if OUTPUT.exists():
        raise ValueError("Preserve existing output")
    loaded = {}
    for name, (path, pin) in RECEIPTS.items():
        raw = Path(path).read_bytes()
        if sha(raw) != pin:
            raise ValueError("Root receipt identity changed")
        loaded[name] = json.loads(raw)
    update, move, published = (
        loaded[n] for n in ("content-update", "rename", "visibility")
    )
    if (
        update["revision"] != REVISION
        or published["repo_id"] != REPO
        or published["revision"] != REVISION
        or published["private_after"] is not False
        or move["moves"][0]["to_id"] != REPO
        or move["moves"][0]["revision"] != REVISION
    ):
        raise ValueError("Release identity or public state receipt mismatch")
    if (
        update["source_sha256"] != SOURCE_SHA
        or update["remote_file_sha256"]["index.html"] != HTML_SHA
    ):
        raise ValueError("Source or HTML expected hash mismatch")
    OUTPUT.mkdir()
    reader = Reader()
    report = {
        "schema": 1,
        "status": "running",
        "repo_id": REPO,
        "revision": REVISION,
        "credential_environment_names_present": [],
        "authorization_headers_sent": False,
        "API_writes": 0,
        "GPU_jobs": 0,
        "model_calls": 0,
        "primary_results_replaced": False,
        "source_sha256": SOURCE_SHA,
        "expected_HTML_sha256": HTML_SHA,
        "method_source_sha256": sha(Path(__file__).read_bytes()),
        "root_receipt_sha256": {n: p for n, (_, p) in RECEIPTS.items()},
    }
    try:
        api = reader.get(
            f"https://huggingface.co/api/spaces/{REPO}/revision/{REVISION}?blobs=true"
        )
        (OUTPUT / "anonymous-api-metadata.json").write_bytes(api)
        info = json.loads(api)
        if (
            info.get("private") is not False
            or info.get("sha") != REVISION
            or info.get("sdk") != "static"
        ):
            raise ValueError("Public pinned static API state mismatch")
        entries = {row["rfilename"]: row for row in info["siblings"]}
        expected = update["remote_file_sha256"]
        if set(entries) != set(expected) or set(expected) != {
            ".gitattributes",
            "README.md",
            "index.html",
            "style.css",
        }:
            raise ValueError("Unexpected static file roster")
        report["files"] = {}
        for name, pin in expected.items():
            raw = reader.get(
                f"https://huggingface.co/spaces/{REPO}/resolve/{REVISION}/{quote(name, safe='/')}"
            )
            dest = OUTPUT / "files" / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(raw)
            entry = entries[name]
            old = published["files"][name]
            if (
                sha(raw) != pin
                or len(raw) != entry["size"]
                or len(raw) != old["bytes"]
                or entry.get("lfs")
                or git_sha(raw) != entry["blobId"]
                or git_sha(raw) != old["git_blob_sha1"]
            ):
                raise ValueError(
                    "Anonymous static content hash or Git identity mismatch"
                )
            report["files"][name] = {
                "bytes": len(raw),
                "sha256": sha(raw),
                "git_blob_sha1": git_sha(raw),
                "HTTP_status": 200,
                "matches_reviewed_content_update": True,
            }
        host = info.get("host")
        if not isinstance(host, str):
            raise ValueError("API must advertise the static host")
        parsed = urlsplit(host)
        if (
            parsed.scheme != "https"
            or not (parsed.hostname or "").endswith(".hf.space")
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Unexpected static host from API")
        reader.hosts.add(parsed.hostname)
        # A static endpoint can redirect between the app's ordinary and static HF hosts.
        for suffix in (".hf.space", ".static.hf.space"):
            reader.hosts.add("dylowisp-ledgerpe-halo-writeup" + suffix)
        live = reader.get(host.rstrip("/") + "/")
        (OUTPUT / "live-index.html").write_bytes(live)
        if (
            sha(live) != HTML_SHA
            or f'<meta name="source-sha256" content="{SOURCE_SHA}">'.encode()
            not in live
        ):
            raise ValueError("Live page differs from exact reviewed source/HTML")
        report.update(
            status="passed",
            checked_at_utc=datetime.now(UTC).isoformat(),
            private=False,
            sdk="static",
            static_host_from_API=host,
            live_HTML_sha256=sha(live),
            source_meta_matches=True,
            anonymous_API_metadata_sha256=sha(api),
            logical_HTTP_GETs=reader.requests,
            downloaded_bytes=reader.total,
            responses=reader.urls,
        )
    except BaseException as exc:
        report.update(
            status="failed",
            failure_type=type(exc).__name__,
            logical_HTTP_GETs=reader.requests,
            downloaded_bytes=reader.total,
            responses=reader.urls,
        )
        raise
    finally:
        (OUTPUT / "receipt.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
    print(
        json.dumps(
            {
                "status": "passed",
                "receipt": str(OUTPUT / "receipt.json"),
                "receipt_sha256": sha((OUTPUT / "receipt.json").read_bytes()),
                "public_space": f"https://huggingface.co/spaces/{REPO}",
                "live": report["static_host_from_API"],
            }
        )
    )


if __name__ == "__main__":
    main()
