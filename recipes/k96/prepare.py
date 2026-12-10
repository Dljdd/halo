"""Check explicit immutable local K inputs without native imports or provider access."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pin(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def file_pin(path):
    require(
        path.is_file() and not path.is_symlink() and path.resolve() == path,
        "Use physical regular local inputs with no symlink ancestry",
    )
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for raw in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(raw)
            size += len(raw)
        after = os.fstat(stream.fileno())
    require(
        all(
            getattr(before, key) == getattr(after, key)
            for key in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        ),
        "Local input changed while hashing",
    )
    return {"bytes": size, "sha256": digest.hexdigest()}


def physical(value):
    path = Path(value)
    require(
        path.is_absolute() and path.resolve() == path and not path.is_symlink(),
        "Canonical physical local path required",
    )
    require(not path.is_relative_to(ROOT.parent), "Inputs and outputs must be outside the source checkout")
    return path


def verify_files(root, inventory):
    require(
        root.is_dir() and root.resolve() == root and not root.is_symlink(), "Physical local input directory required"
    )
    require({path.name for path in root.iterdir()} == set(inventory), "Exact declared local file roster required")
    result = {}
    for name, row in inventory.items():
        require(Path(name).name == name, "Direct flat local input names required")
        result[name] = file_pin(root / name)
        require(
            result[name] == {key: row[key] for key in ("bytes", "sha256")}, "Immutable input hash differs: " + name
        )
    return result


def verify_sources():
    path = ROOT / "source-allowlist.json"
    record = json.loads(path.read_bytes())
    actual = {entry.relative_to(ROOT).as_posix() for entry in ROOT.rglob("*") if entry.is_file()}
    require(
        actual == set(record["files"]) | {"source-allowlist.json", "source-validation.json"}
        or actual == set(record["files"]) | {"source-allowlist.json"},
        "Exact release source roster required",
    )
    require(not any(entry.is_symlink() for entry in ROOT.rglob("*")), "No linked release entries allowed")
    for name, expected in record["files"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "Contained release source name required")
        require(file_pin(ROOT / relative) == expected, "Release source bytes differ: " + name)
    return file_pin(path)


def verified_paths(path, expected_sha256):
    require(file_pin(path)["sha256"] == expected_sha256, "Explicit local path-map SHA differs")
    values = json.loads(path.read_bytes())
    require(
        set(values) == {"base_cache", "e500_adapter", "corpus", "merge_output"},
        "Exact four-key local path map required",
    )
    return {name: physical(value) for name, value in values.items()}


def build(paths, work, requirements):
    base = (
        paths["base_cache"]
        / ("models--" + requirements["model"].replace("/", "--"))
        / "snapshots"
        / requirements["revision"]
    )
    observed = {
        "base_files": verify_files(base, requirements["base_files"]),
        "adapter_files": verify_files(paths["e500_adapter"], requirements["adapter_files"]),
        "corpus_files": verify_files(paths["corpus"], requirements["corpus_files"]),
    }
    for name, path in paths.items():
        for other, value in paths.items():
            if name != other:
                require(not path.is_relative_to(value), "All local inputs and final output must be disjoint")
    require(not paths["merge_output"].exists(), "Fresh final full-model output directory required")
    for name in ("training.jinja", "processor_config.json"):
        expected = requirements["training_template"] if name == "training.jinja" else requirements["processor"]
        require(file_pin(ROOT / "native/assets" / name) == expected, "Pinned source asset differs")
    source = file_pin(ROOT / "native/source-inventory.json")
    paths = dict(paths, training_output=work / "training")
    return {
        "schema": 1,
        "status": "K_IMMUTABLE_LOCAL_INPUTS_VERIFIED_NATIVE_GATE_NOT_EXECUTED",
        "paths": {name: str(path) for name, path in paths.items()},
        "base_snapshot": str(base),
        "observed_input_files": observed,
        "source_inventory": source,
        "data_files": observed["corpus_files"],
        "counts": {"train": 768, "internal_ce": 384},
        "steps": 96,
        "stock_merge_command": [
            "halo",
            "run",
            "merge-peft-adapters",
            "--adapter_dir",
            str(work / "training/checkpoint-96"),
            "--output_dir",
            str(work / "stock-merged"),
            "--streaming",
            "--base_revision",
            requirements["revision"],
            "--no-trust_remote_code",
        ],
        "quality_claimed": False,
        "publication_authorized": False,
    }
