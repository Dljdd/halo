"""Package and verify the shared evaluator without installing it or changing a checkout."""

import argparse
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

SOURCE_MODULES = (
    "__init__",
    "domain",
    "scenarios",
    "investigation",
    "baseline",
    "evaluation",
    "protocol",
    "policy",
    "hosted",
    "datasets",
    "model_reference",
    "training_preflight",
    "training_diagnostic",
    "serve_evaluate",
    "compositional",
    "compositional_freeze",
    "merge_report",
)
INPUT_FILES = (
    "frozen_eval_manifest.json",
    "frozen_eval_cases.jsonl",
    "frozen_eval_fixtures.jsonl",
    "execution_protocol.json",
    "regression/questions.jsonl",
    "regression/manifest.json",
)
FILES = frozenset({*(f"competition/ledgerpay/{name}.py" for name in SOURCE_MODULES), *INPUT_FILES})
MANIFEST = "harness-manifest.json"
BENCHMARK = "ledgerpay-compositional-v1"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
ENTRYPOINT = "competition.ledgerpay.serve_evaluate"
# -I excludes the checkout, PYTHONPATH and user site. Bind our namespace to scratch explicitly.
ISOLATE = (
    "import runpy,sys,types; root=sys.argv.pop(1); "
    "package=types.ModuleType('competition'); package.__path__=[root+'/competition']; "
    "sys.modules['competition']=package; sys.path.insert(0,root); "
)
RUNNER = ISOLATE + f"runpy.run_module('{ENTRYPOINT}',run_name='__main__')"
PREFLIGHT = (
    ISOLATE
    + """
import hashlib,json
from pathlib import Path
from competition.ledgerpay.serve_evaluate import compositional_batches,verify_compositional_canary
root=Path(root)
_,_,batches=compositional_batches(root/'frozen_eval_manifest.json',root/'execution_protocol.json')
canary,_=verify_compositional_canary(root/'regression/questions.jsonl')
pools=[tuple(scenario.case.case_id for scenario in cases) for _,cases in batches]
if (len(pools)!=3 or any(len(pool)!=72 or len(set(pool))!=72 for pool in pools)
    or any(pool!=pools[0] for pool in pools) or len(canary)!=24):
    raise ValueError('Frozen preflight requires three identical ordered72 pools and24 canary questions')
sys.stdout.write(json.dumps({
    'pass_count':len(pools),'cases_per_pass':72,'unique_case_count':72,'case_evaluations':216,
    'canary_unique_question_count':len(canary),
    'ordered_case_ids_sha256':hashlib.sha256(json.dumps(pools[0],separators=(',',':')).encode()).hexdigest(),
    'input_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
        ('frozen_eval_manifest.json','execution_protocol.json','regression/questions.jsonl')},
},sort_keys=True)+'\\n')
"""
)


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _digest(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("An explicit lowercase SHA256 is required")
    return value


def _plain(path: Path) -> Path:
    path = path.absolute()
    if path.resolve() != path:
        raise ValueError("Paths must have no symlinks or parent traversals")
    return path


def _outside_checkout(path: Path) -> Path:
    path = _plain(path)
    for start in (Path.cwd(), Path(__file__).absolute().parent):
        for parent in (start, *start.parents):
            if (parent / ".git").exists() and path.is_relative_to(parent):
                raise ValueError("Scratch and outputs must be outside the checkout")
    return path


def _inventory(contents: dict[str, bytes]) -> dict:
    return {name: {"bytes": len(content), "sha256": _sha(content)} for name, content in sorted(contents.items())}


def _validate_contents(contents: dict[str, bytes]) -> None:
    if set(contents) != FILES or any(len(content) > MAX_FILE_BYTES for content in contents.values()):
        raise ValueError("Harness requires exactly the bounded, allowlisted source and input files")
    if sum(map(len, contents.values())) > MAX_TOTAL_BYTES:
        raise ValueError("Harness contents exceed the total size limit")


def pack(input_bundle: Path, archive: Path) -> dict:
    """Copy only a caller-staged complete bundle; inputs remain opaque to the packager."""
    root, archive = _plain(input_bundle), _outside_checkout(archive)
    if not root.is_dir() or archive.is_relative_to(root):
        raise ValueError("Use a regular input directory and an archive outside that directory")
    parents = {str(parent) for name in FILES for parent in Path(name).parents if str(parent) != "."}
    contents = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink() or not (path.is_dir() and name in parents or path.is_file() and name in FILES):
            raise ValueError("Input bundle has an unknown or nonregular entry")
        if path.is_file():
            if not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("Input bundle has an oversized or nonregular file")
            contents[name] = path.read_bytes()
    _validate_contents(contents)
    manifest = {"schema": 1, "entrypoint": ENTRYPOINT, "files": _inventory(contents)}
    contents[MANIFEST] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
        for name, content in sorted(contents.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zipped.writestr(info, content)
    payload = buffer.getvalue()
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise ValueError("Archive exceeds the download size limit")
    with archive.open("xb") as stream:
        stream.write(payload)
    return {"archive_sha256": _sha(payload), "archive_bytes": len(payload), "manifest": manifest}


def hf_url(dataset: str, revision: str, filename: str) -> str:
    if (
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", dataset) is None
        or re.fullmatch(r"[0-9a-f]{40}", revision) is None
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*\.zip", filename) is None
    ):
        raise ValueError("Use an explicit HF dataset, immutable revision and simple ZIP filename")
    return f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{filename}"


def _hf_https(url: str) -> None:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in (None, 443)
        or parsed.fragment
        or not (host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co"))
    ):
        raise ValueError("Downloads and redirects must stay on Hugging Face HTTPS hosts")


class _HFRedirects(HTTPRedirectHandler):
    def __init__(self):
        self.redirects = 0

    def redirect_request(self, request, response, code, message, headers, newurl):
        _hf_https(newurl)
        self.redirects += 1
        if self.redirects > 4:
            raise ValueError("Too many download redirects")
        return super().redirect_request(request, response, code, message, headers, newurl)


def download(dataset: str, revision: str, filename: str) -> bytes:
    url = hf_url(dataset, revision, filename)
    opener = build_opener(ProxyHandler({}), _HFRedirects())
    request = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "ledgerpay-public-harness/1"})
    started, payload = time.monotonic(), bytearray()
    with opener.open(request, timeout=15) as response:
        _hf_https(response.geturl())
        while chunk := response.read(min(65536, MAX_ARCHIVE_BYTES + 1 - len(payload))):
            payload.extend(chunk)
            if len(payload) > MAX_ARCHIVE_BYTES or time.monotonic() - started > 60:
                raise ValueError("Download exceeds its byte or time limit")
    return bytes(payload)


def unpack(payload: bytes, sha256: str, destination: Path) -> dict:
    """Verify all bytes and names before creating or executing extracted source."""
    if len(payload) > MAX_ARCHIVE_BYTES or _sha(payload) != _digest(sha256):
        raise ValueError("Archive size or SHA256 differs from the explicit pin")
    destination = _outside_checkout(destination)
    contents = {}
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zipped:
            entries = zipped.infolist()
            names = [entry.filename for entry in entries]
            if len(names) != len(set(names)) or set(names) != FILES | {MANIFEST}:
                raise ValueError("Archive has missing, duplicate or unknown paths")
            if sum(entry.file_size for entry in entries) > MAX_TOTAL_BYTES + 65536:
                raise ValueError("Archive expands beyond the total size limit")
            for entry in entries:
                if (
                    entry.is_dir()
                    or stat.S_IFMT(entry.external_attr >> 16) != stat.S_IFREG
                    or entry.flag_bits & 1
                    or entry.file_size > MAX_FILE_BYTES
                    or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                ):
                    raise ValueError("Archive contains an unsafe or oversized entry")
                contents[entry.filename] = zipped.read(entry)
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid harness ZIP") from exc
    if len(contents[MANIFEST]) > 65536:
        raise ValueError("Harness manifest is oversized")
    manifest_bytes = contents.pop(MANIFEST)
    _validate_contents(contents)
    manifest = {"schema": 1, "entrypoint": ENTRYPOINT, "files": _inventory(contents)}
    if manifest_bytes != (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode():
        raise ValueError("Harness inventory differs from its canonical contents")
    destination.mkdir()  # Never overwrite or merge with a previous extraction.
    for name, content in {
        **contents,
        MANIFEST: (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode(),
    }.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    return manifest


def execute(
    payload: bytes,
    sha256: str,
    work_dir: Path,
    *,
    output: Path | None = None,
    base_url: str = "",
    model: str = "",
    check_only: bool = False,
    deadline: int = 3300,
    source: dict | None = None,
) -> dict:
    """Execute the existing score interface, or validate its frozen inputs without model requests."""
    work_dir = _outside_checkout(work_dir)
    if isinstance(deadline, bool) or not isinstance(deadline, int) or not 1 <= deadline <= 3300:
        raise ValueError("Deadline must be between 1 and 3300 seconds")
    if check_only:
        arguments = []
    else:
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path.rstrip("/") != "/v1"
            or parsed.port is None
            or not model
            or len(model) > 512
            or any(ord(character) < 32 for character in model)
            or output is None
        ):
            raise ValueError("Scoring requires an unauthenticated loopback /v1 endpoint, model and output")
        output = _outside_checkout(output)
        if output.exists() or output.is_relative_to(work_dir) or work_dir.is_relative_to(output):
            raise ValueError("Use a fresh output directory separate from harness scratch")
        arguments = [
            "score",
            "--benchmark",
            BENCHMARK,
            "--frozen-eval-manifest",
            str(work_dir / "frozen_eval_manifest.json"),
            "--execution-protocol",
            str(work_dir / "execution_protocol.json"),
            "--regression-jsonl",
            str(work_dir / "regression/questions.jsonl"),
            "--base-url",
            base_url,
            "--model",
            model,
            "--output",
            str(output),
            "--global-deadline-seconds",
            str(deadline),
        ]
    manifest = unpack(payload, sha256, work_dir)
    command = [sys.executable, "-I", "-B", "-c", PREFLIGHT if check_only else RUNNER, str(work_dir), *arguments]
    receipt = {
        "archive_sha256": sha256,
        "source": source or {"kind": "staged_archive"},
        "manifest": manifest,
        "scope": "offline_frozen_contract_preflight"
        if check_only
        else "one_already_served_model_72_cases_three_passes_plus_canary",
        "serving_identity_verified": False,
        "comparison_complete": False,
        "command": command,
        "status": "running",
    }
    receipt_path = work_dir / "bootstrap-receipt.json"
    environment = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "TZ") if name in os.environ}
    environment.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
    try:
        completed = subprocess.run(
            command,
            cwd=work_dir,
            env=environment,
            check=True,
            capture_output=check_only,
            text=check_only,
            timeout=120 if check_only else deadline + 10,
        )
        if check_only:
            receipt["preflight"] = json.loads(completed.stdout)
        receipt["status"] = "process_exited_zero"
    except BaseException as exc:
        receipt.update(status="failed", failure_type=type(exc).__name__)
        raise
    finally:
        receipt_path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("pack", help="Package an explicit complete input bundle without running it")
    builder.add_argument("--input-bundle", type=Path, required=True)
    builder.add_argument("--archive", type=Path, required=True)
    runner = commands.add_parser("run", help="Verify and run an anonymous or locally staged archive")
    origin = runner.add_mutually_exclusive_group(required=True)
    origin.add_argument("--archive", type=Path)
    origin.add_argument("--dataset")
    runner.add_argument("--revision")
    runner.add_argument("--filename", default="evaluation-harness.zip")
    runner.add_argument("--sha256", required=True)
    runner.add_argument("--work-dir", type=Path, required=True)
    runner.add_argument("--output", type=Path)
    runner.add_argument("--base-url", default="")
    runner.add_argument("--model", default="")
    runner.add_argument("--check-only", action="store_true")
    runner.add_argument("--global-deadline-seconds", type=int, default=3300)
    args = parser.parse_args(argv)
    if args.command == "pack":
        result = pack(args.input_bundle, args.archive)
    else:
        _digest(args.sha256)
        if args.archive is not None:
            if args.revision is not None:
                parser.error("A staged archive does not use a remote revision")
            archive = _plain(args.archive)
            if not archive.is_file() or archive.stat().st_size > MAX_ARCHIVE_BYTES:
                raise ValueError("Staged archive is not a bounded regular file")
            payload, source = archive.read_bytes(), {"kind": "staged_archive"}
        else:
            if args.revision is None:
                parser.error("Anonymous download requires an immutable --revision")
            payload = download(args.dataset, args.revision, args.filename)
            source = {
                "kind": "anonymous_huggingface",
                "dataset": args.dataset,
                "revision": args.revision,
                "filename": args.filename,
            }
        result = execute(
            payload,
            args.sha256,
            args.work_dir,
            output=args.output,
            base_url=args.base_url,
            model=args.model,
            check_only=args.check_only,
            deadline=args.global_deadline_seconds,
            source=source,
        )
    sys.stdout.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
