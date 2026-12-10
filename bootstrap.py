"""Anonymous, pinned source bootstrap usable outside either Halo checkout."""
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
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BUNDLE = 16 * 1024**2


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def relative(name):
    require(type(name) is str and name and not Path(name).is_absolute()
            and Path(name).as_posix() == name
            and all(p not in (".", "..") and not p.startswith(".") for p in name.split("/")), "Plain relative public filename required")
    return name


def reference(repo, revision):
    require(type(repo) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repo), "Public owner/repository required")
    require(type(revision) is str and re.fullmatch(r"[0-9a-f]{40}", revision), "Immutable public commit required")


def physical(value):
    path = Path(value)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink(), "Canonical absolute physical path required")
    # Judge outputs must be outside either source checkout, including the initial
    # clean base directory from which the bootstrap was invoked.
    for parent in (Path.cwd(), *Path.cwd().parents):
        if (parent / ".git").exists():
            require(not path.is_relative_to(parent), "Bootstrap outputs must be outside the checkout")
    return path


def public_url(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    require(parsed.scheme == "https" and parsed.username is None and parsed.password is None
            and parsed.port in (None, 443) and not parsed.fragment
            and (host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")), "Only anonymous Hugging Face HTTPS downloads allowed")


class Redirects(HTTPRedirectHandler):
    def __init__(self):
        super().__init__()
        self.count = 0

    def redirect_request(self, request, response, code, message, headers, newurl):
        public_url(newurl)
        self.count += 1
        require(self.count <= 6, "Too many public download redirects")
        return super().redirect_request(request, response, code, message, headers, newurl)


def download(repo, revision, name, output, sha256, max_bytes, *, expected_bytes=None, model=False, seconds=600):
    """Stream one immutable public file, enforce length/hash, then atomically name it."""
    reference(repo, revision)
    relative(name)
    require(type(sha256) is str and re.fullmatch(r"[0-9a-f]{64}", sha256), "Actual SHA256 required")
    require(type(max_bytes) is int and max_bytes > 0 and seconds > 0, "Bounded public download required")
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir(), "Fresh public download destination required")
    temporary = output.with_name(output.name + ".part")
    require(not temporary.exists() and not temporary.is_symlink(), "Fresh partial destination required")
    prefix = "" if model else "datasets/"
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{quote(name, safe='/')}"
    public_url(url)
    start, count, hashed = time.monotonic(), 0, hashlib.sha256()
    try:
        with build_opener(Redirects()).open(Request(url, headers={"Accept-Encoding": "identity"}), timeout=min(30, seconds)) as response, temporary.open("xb") as stream:
            public_url(response.geturl())
            while True:
                require(time.monotonic() - start < seconds, "Public download deadline exceeded")
                raw = response.read(min(8 * 1024**2, max_bytes - count + 1))
                if not raw:
                    break
                count += len(raw)
                require(count <= max_bytes, "Public download exceeds bound")
                stream.write(raw)
                hashed.update(raw)
        require(expected_bytes is None or count == expected_bytes, "Public download size differs")
        require(hashed.hexdigest() == sha256, "Public download SHA256 differs")
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return {"bytes": count, "sha256": hashed.hexdigest()}


def extract_source(raw, destination):
    """Admit a closed source-only archive before writing any extracted file."""
    require(len(raw) <= MAX_BUNDLE and not destination.exists(), "Fresh bounded source bundle required")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        require(0 < len(entries) <= 512, "Bounded source file count required")
        names = [relative(info.filename) for info in entries]
        require(len(names) == len(set(names)), "Duplicate archive names")
        require(sum(info.file_size for info in entries) <= MAX_BUNDLE, "Expanded source bundle exceeds bound")
        for info in entries:
            mode = info.external_attr >> 16
            require(not info.is_dir() and stat.S_IFMT(mode) in (0, stat.S_IFREG) and info.file_size < 10_000_000, "Only small regular source files allowed")
            require(not info.flag_bits & 1, "Encrypted archive forbidden")
            require(Path(info.filename).suffix not in (".jsonl", ".safetensors", ".bin", ".pt", ".pyc"), "Payload or bytecode in source archive")
        require("source-allowlist.json" in names, "Source inventory required")
        inventory = json.loads(archive.read("source-allowlist.json"))
        require(set(names) == set(inventory["files"]) | {"source-allowlist.json"}, "Closed source archive roster differs")
        contents = {name: archive.read(name) for name in names}
        for name, expected in inventory["files"].items():
            require(digest(contents[name]) == expected, "Source archive hash differs: " + name)
    destination.mkdir()
    for name, content in contents.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return digest(contents["source-allowlist.json"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-repo", required=True, help="Public HF dataset holding bootstrap and source bundle")
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--bundle", default="ledgerpe-source.zip")
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--assets-repo", required=True, help="Public HF dataset holding the later release asset manifest")
    parser.add_argument("--assets-revision", required=True)
    parser.add_argument("--assets-name", default="release-assets.json")
    parser.add_argument("--assets-sha256", required=True)
    parser.add_argument("--work-dir", required=True, help="Fresh external bootstrap directory")
    parser.add_argument("--scratch", help="Fresh external evaluator scratch")
    parser.add_argument("--output", help="Fresh external evaluation reports")
    parser.add_argument("--seconds", type=int, default=3300, help="Per-model evaluator lifecycle deadline")
    parser.add_argument("--model", choices=("base", "candidate"), default="candidate",
                        help="Official eval scores exactly one selected model")
    parser.add_argument("--inputs", help="Fresh external K input materialization directory")
    parser.add_argument("--training-work-dir", help="Fresh external K training work")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("command", choices=("eval", "compare", "train"))
    args = parser.parse_args(argv)
    reference(args.code_repo, args.code_revision)
    reference(args.assets_repo, args.assets_revision)
    work = physical(args.work_dir)
    require(not work.exists() and work.parent.is_dir(), "Fresh bootstrap work directory required")
    paths = [work]
    required = ("scratch", "output") if args.command in ("eval", "compare") else ("inputs", "training_work_dir")
    for name in required:
        require(getattr(args, name) is not None, "Missing --" + name.replace("_", "-"))
        paths.append(physical(getattr(args, name)))
    require(all(not a.is_relative_to(b) for a in paths for b in paths if a != b)
            and len(set(paths)) == len(paths), "Bootstrap, inputs, scratch and outputs must be disjoint")
    work.mkdir()
    bundle, assets = work / "source.zip", work / "release-assets.json"
    download(args.code_repo, args.code_revision, args.bundle, bundle, args.bundle_sha256, MAX_BUNDLE)
    source_pin = extract_source(bundle.read_bytes(), work / "source")
    download(args.assets_repo, args.assets_revision, args.assets_name, assets, args.assets_sha256, 256 * 1024)
    record = json.loads(assets.read_bytes())
    require(record.get("code", {}).get("repo_id") == args.code_repo and record["code"].get("revision") == args.code_revision, "Asset manifest source-bundle revision differs")
    source = work / "source"
    common = ["--assets", str(assets), "--assets-sha256", args.assets_sha256]
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(source))
    if args.command in ("eval", "compare"):
        command = [sys.executable, "-B", str(source / "release.py"), args.command, *common,
                   "--scratch", args.scratch, "--output", args.output, "--seconds", str(args.seconds)]
        if args.command == "eval":
            command += ["--model", args.model]
    else:
        subprocess.run([sys.executable, "-B", str(source / "materialize.py"), *common, "--inputs", args.inputs], cwd=source, env=environment, check=True)
        path_map = Path(args.inputs) / "k-paths.json"
        command = [sys.executable, "-B", str(source / "release.py"), "train", *common,
                   "--paths", str(path_map), "--paths-sha256", digest(path_map.read_bytes())["sha256"], "--work-dir", args.training_work_dir]
        if args.execute:
            command.append("--execute")
    subprocess.run(command, cwd=source, env=environment, check=True)
    sys.stdout.write(json.dumps({"status": "BOOTSTRAP_COMMAND_COMPLETED", "source_allowlist": source_pin, "command": args.command}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
