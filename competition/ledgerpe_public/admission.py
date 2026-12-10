"""Admit explicitly public fixtures and immutable model identities."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from competition.ledgerpe_evaluation.data import decode_scenario, scenario_contract

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
BENCHMARK = "ledgerpe-executor-topology-v1"
SOURCE_ROOT = Path(__file__).resolve().parents[2]
MAX_FILE_BYTES = 64 * 1024**2
PROCESSOR = {"name": "processor_config.json", "bytes": 1689,
             "sha256": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate JSON field")
            result[key] = value
        return result

    def invalid(_value):
        raise ValueError("Nonfinite JSON number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def relative_name(name):
    require(
        type(name) is str
        and name
        and Path(name).as_posix() == name
        and not Path(name).is_absolute()
        and all(part not in (".", "..") and not part.startswith(".") for part in name.split("/")),
        "Public file names must be plain relative descendants",
    )
    return name


def descriptor(entry):
    require(type(entry) is dict and set(entry) == {"name", "bytes", "sha256"}, "Invalid public file descriptor")
    relative_name(entry["name"])
    require(type(entry["bytes"]) is int and 0 < entry["bytes"] <= MAX_FILE_BYTES, "Public file exceeds its bound")
    require(type(entry["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), "Invalid SHA256")
    return entry


def read_file(root, entry):
    descriptor(entry)
    root = Path(root)
    require(root.is_absolute() and root.resolve() == root, "Canonical absolute public fixture directory required")
    path = root
    for part in Path(entry["name"]).parts:
        path /= part
        require(not path.is_symlink(), "Public fixture descendants cannot be links")
    require(path.is_file() and path.stat().st_size == entry["bytes"], "Public fixture missing or resized")
    raw = path.read_bytes()
    require(len(raw) == entry["bytes"] and sha256(raw) == entry["sha256"], "Public fixture bytes differ")
    return raw


def read_manifest_file(root, name):
    relative_name(name)
    path = root
    for part in Path(name).parts:
        path /= part
        require(not path.is_symlink(), "Public manifest descendants cannot be links")
    require(path.is_file() and 0 < path.stat().st_size <= 256 * 1024, "Bounded public manifest required")
    return path.read_bytes()


def verify_processor(directory):
    """Require the original public combined processor in every published merged model."""
    read_file(directory, PROCESSOR)
    return dict(PROCESSOR)


def manifest(raw, expected_sha256):
    require(0 < len(raw) <= 256 * 1024 and sha256(raw) == expected_sha256, "Public manifest pin differs")
    value = read_json(raw)
    require(
        type(value) is dict
        and set(value) == {
            "schema", "benchmark", "image", "public", "case_count", "fixtures", "evaluation_contract",
            "native_attestation", "native_image_id", "tokenizer_files", "canary",
        }
        and type(value["schema"]) is int and value["schema"] == 1
        and value["benchmark"] == BENCHMARK and value["image"] == IMAGE
        and value["public"] is True,
        "Explicit public LedgerPe manifest required",
    )
    require(type(value["case_count"]) is int and 0 < value["case_count"] <= 4096, "Invalid public case count")
    require(type(value["native_image_id"]) is str and value["native_image_id"], "Original native proof image ID required")
    descriptor(value["fixtures"])
    descriptor(value["native_attestation"])
    require(
        type(value["tokenizer_files"]) is dict
        and set(value["tokenizer_files"]) == {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"},
        "All four original BASE renderer assets required",
    )
    for entry in value["tokenizer_files"].values():
        descriptor(entry)
    if value["canary"] is not None:
        descriptor(value["canary"])
    return value


def load_cases(root, record):
    raw = read_file(root, record["fixtures"])
    rows = tuple(decode_scenario(read_json(line)) for line in raw.splitlines() if line)
    require(len(rows) == record["case_count"] and len({row.case.case_id for row in rows}) == len(rows), "Case denominator differs")
    require(scenario_contract(rows) == record["evaluation_contract"], "Canonical public evaluation contract differs")
    return rows


def load_canary(root, record):
    if record["canary"] is None:
        return None
    rows = [read_json(line) for line in read_file(root, record["canary"]).splitlines() if line]
    require(
        len(rows) == 48 and all(type(row) is dict and set(row) == {"id", "question", "choices", "answer"} for row in rows)
        and len({row["id"] for row in rows}) == 48,
        "Public canary requires 48 unique questions",
    )
    for row in rows:
        require(
            all(type(row[name]) is str and row[name] for name in ("id", "question"))
            and type(row["choices"]) is list and len(row["choices"]) == 4
            and all(type(choice) is str and choice for choice in row["choices"])
            and type(row["answer"]) is int and 0 <= row["answer"] <= 3,
            "Public canary question shape differs",
        )
    return rows


def verify_sources():
    record = read_json((SOURCE_ROOT / "competition/frozen-source.json").read_bytes())
    for name, pin in record["files"].items():
        read_file(SOURCE_ROOT, {"name": name, **pin})
    return sha256((SOURCE_ROOT / "competition/frozen-source.json").read_bytes())


def external_path(value):
    path = Path(value)
    require(path.is_absolute() and path.resolve() == path, "Use a canonical absolute path")
    require(not path.is_relative_to(SOURCE_ROOT), "Scratch, fixture and output paths must be outside the source checkout")
    # The portable interface consumes a released copy, never original private study custody.
    require(not path.is_relative_to(Path("/workspace/ledgerpe-recovery")), "Original private study directories are not public inputs")
    return path


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="Score one public model with the frozen LedgerPe executor and decoder.")
    parser.add_argument("--model", required=True, help="Public Hugging Face model repo ID (merged checkpoint, not an adapter)")
    parser.add_argument("--model-revision", required=True, help="Immutable 40-character HF commit")
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--data", help="Public Hugging Face dataset repo ID")
    origin.add_argument("--public-fixture-dir", type=external_path, help="Explicitly released local fixture copy")
    parser.add_argument("--data-revision")
    parser.add_argument("--manifest", default="public-eval.json")
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--public-native-envelope", type=external_path, help="Separately executed native proof for the actual public image")
    parser.add_argument("--public-native-envelope-sha256")
    parser.add_argument("--public-native-image-id")
    parser.add_argument("--seeds", nargs=3, type=int, default=[501001, 501002, 501003])
    parser.add_argument("--scratch", type=external_path, required=True)
    parser.add_argument("--output", type=external_path, required=True)
    parser.add_argument("--seconds", type=int, default=3300, help="Total deadline, including public downloads and server lifecycle")
    args = parser.parse_args(argv)
    for name in ("model", "data"):
        value = getattr(args, name)
        if value is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            parser.error(f"--{name} must be an owner/repository ID")
    for name in ("model_revision", "manifest_sha256"):
        if not re.fullmatch(r"[0-9a-f]{40}" if name.endswith("revision") else r"[0-9a-f]{64}", getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} needs an immutable lowercase hex pin")
    if (args.data is None) != (args.data_revision is None) or (args.data_revision and not re.fullmatch(r"[0-9a-f]{40}", args.data_revision)):
        parser.error("--data requires --data-revision; local fixtures do not use it")
    native = (args.public_native_envelope, args.public_native_envelope_sha256, args.public_native_image_id)
    if any(item is not None for item in native) and not all(item is not None for item in native):
        parser.error("Public native override requires envelope, SHA256 and actual proof image ID together")
    if args.public_native_envelope_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", args.public_native_envelope_sha256):
        parser.error("Public native envelope needs an immutable lowercase SHA256")
    relative_name(args.manifest)
    require(len(set(args.seeds)) == 3, "Exactly three distinct inference seeds required")
    require(all(0 <= seed < 2**32 for seed in args.seeds), "Inference seeds must fit unsigned 32-bit integers")
    require(1 <= args.seconds <= 3300, "Total deadline must be between one and 3300 seconds")
    require(args.scratch != args.output and not args.scratch.is_relative_to(args.output) and not args.output.is_relative_to(args.scratch), "Scratch and output must be disjoint")
    return args
