"""Portable release entrypoints. Importing this file performs no external operation."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [501001, 501002, 501003]
HISTORICAL_ARCHIVE = {
    "bytes": 132788,
    "sha256": "1109cc98f5230e1e6ad95d2cbb4567beec2b34890e49c7cec5f9566370ff0abd",
}
HISTORICAL_INVENTORY = {
    "bytes": 7279,
    "sha256": "6a760119167aa29b66a8084aca8c485c67b0ab434f4e3f3c57bf7b7b371735fc",
}
# The maintained loader lives beside the native source checks. Load that module,
# never any code from the historical archive or its unused grader snapshot.
_ARCHIVE_SPEC = importlib.util.spec_from_file_location(
    "ledgerpe_archival_sources", ROOT / "native-public/archives.py"
)
_ARCHIVE_MODULE = importlib.util.module_from_spec(_ARCHIVE_SPEC)
sys.modules[_ARCHIVE_SPEC.name] = _ARCHIVE_MODULE
_ARCHIVE_SPEC.loader.exec_module(_ARCHIVE_MODULE)


def require(value, message):
    if not value:
        raise ValueError(message)


def pin(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def physical(value):
    path = Path(value)
    require(path.is_absolute() and path.resolve() == path and not path.is_symlink(), "Canonical absolute physical path required")
    require(not path.is_relative_to(ROOT), "Inputs and outputs must be outside the source checkout")
    return path


def verify_historical_snapshot():
    archive = ROOT / "historical-public42.zip"
    inventory = ROOT / "historical-public42.inventory.json"
    require(not (ROOT / "historical-public42").exists(), "Historical source must stay archived, not active code")
    for path, expected in ((archive, HISTORICAL_ARCHIVE), (inventory, HISTORICAL_INVENTORY)):
        require(path.is_file() and not path.is_symlink() and path.resolve() == path, "Physical archival source required")
        require(path.stat().st_size == expected["bytes"], "Historical archive or inventory size differs")
        with path.open("rb") as stream:
            raw = stream.read(expected["bytes"] + 1)
        require(pin(raw) == expected, "Historical archive or inventory independent pin differs")
    source = _ARCHIVE_MODULE.SourceArchive(
        archive, inventory, HISTORICAL_INVENTORY["bytes"], HISTORICAL_INVENTORY["sha256"]
    )
    # The closed loader enforces each member's hash/size, canonical plain path,
    # regular-file type, duplicate rejection and archive/expanded-byte caps.
    files = source.verified_files()
    require(len(files) == 43 and sum(len(raw) for raw in files.values()) == 443284,
            "Exact original42 plus inventory archival roster required")
    return {"archive": HISTORICAL_ARCHIVE, "inventory": HISTORICAL_INVENTORY,
            "file_count": 43, "total_uncompressed_bytes": 443284, "active_runtime_code": False}


def verify_source():
    verify_historical_snapshot()
    inventory = json.loads((ROOT / "source-allowlist.json").read_bytes())
    # This is an overlay on a full Halo checkout. Baseline files and .git are not
    # part of this release, while owned package trees retain a closed roster.
    owned = {"recipes", "native-public"}
    owned.update("/".join(Path(name).parts[:2]) for name in inventory["files"]
                 if name.startswith("competition/") and len(Path(name).parts) > 2)
    for directory in owned:
        actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / directory).rglob("*") if p.is_file()}
        expected = {name for name in inventory["files"] if name.startswith(directory + "/")}
        require(actual == expected, "Owned source roster differs: " + directory)
        require(not any(p.is_symlink() for p in (ROOT / directory).rglob("*")), "Linked source entry")
    for name, expected in inventory["files"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Invalid source inventory name")
        require(not any(parent.is_symlink() for parent in [ROOT / name, *(ROOT / name).parents]), "Linked source path")
        require(pin((ROOT / name).read_bytes()) == expected, "Source bytes differ: " + name)
    return pin((ROOT / "source-allowlist.json").read_bytes())


def reference(record, label):
    require(type(record) is dict, "Missing " + label + " reference")
    require(type(record.get("repo_id")) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", record["repo_id"]), "Missing or invalid " + label + " repo_id")
    require(type(record.get("revision")) is str and re.fullmatch(r"[0-9a-f]{40}", record["revision"]), "Missing or invalid immutable " + label + " revision")


def sha(value, label):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "Missing or invalid " + label + " SHA256")


def relative(value):
    require(type(value) is str and value and Path(value).as_posix() == value and not Path(value).is_absolute()
            and all(part not in (".", "..") and not part.startswith(".") for part in value.split("/")), "Plain relative public file name required")


def load_assets(path, expected, command):
    require(path.is_file() and not path.is_symlink(), "Explicit regular asset manifest required")
    raw = path.read_bytes()
    sha(expected, "asset manifest")
    require(pin(raw)["sha256"] == expected, "Asset manifest SHA256 differs")
    record = json.loads(raw)
    require(record.get("schema") == 1 and record.get("status") == "RELEASED_IMMUTABLE_REFS", "Asset release remains pending")
    for label in (["code", "base", "candidate", "evaluation"] if command in ("eval", "compare") else ["code", "base", "parent_e500", "k_corpus"]):
        reference(record.get(label), label)
        require(record[label].get("private") is not True, "Public command cannot use a known private " + label + " revision")
    require(record["base"] == {"repo_id": "google/gemma-4-26B-A4B-it", "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"}, "Frozen BASE identity differs")
    if command in ("eval", "compare"):
        evaluation = record["evaluation"]
        relative(evaluation["manifest"]["name"])
        sha(evaluation["manifest"]["sha256"], "evaluation manifest")
        native = evaluation["public_native"]
        relative(native["name"])
        sha(native["sha256"], "fresh public native envelope")
        require(type(native["bytes"]) is int and 0 < native["bytes"] <= 2 * 1024**2, "Bounded native envelope required")
        require(type(native["image_id"]) is str and native["image_id"], "Actual public native proof image ID required")
    return record


def environment(source):
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true", VLLM_SERVER_DEV_MODE="1",
               PYTHONPATH=os.pathsep.join(["/opt/vllm_patches", "/opt/nccl_compat", str(source)]))
    return env


def evaluate(args, assets, source_pin):
    scratch, output = physical(args.scratch), physical(args.output)
    require(not scratch.is_relative_to(output) and not output.is_relative_to(scratch), "Scratch and output must be disjoint")
    for path in (scratch, output):
        require(not path.exists() and path.parent.is_dir(), "Fresh directory with existing parent required: " + str(path))
    require(1 <= args.seconds <= 3300, "Per-model lifecycle deadline must be between one and 3300 seconds")
    # Validation above precedes all network activity. The original evaluator performs
    # both original/new native validation, full runtime/source checks and server cleanup.
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 -- optional eval backend.
    scratch.mkdir()
    output.mkdir()
    comparison = args.command == "compare"
    roles = ("base", "candidate") if comparison else (args.model,)
    report_path = output / ("comparison.json" if comparison else "evaluation.json")
    summary = {"schema": 1, "status": "running", "comparison_complete": False,
               "source_allowlist": source_pin, "asset_manifest_sha256": args.assets_sha256,
               "seeds": SEEDS, "arms": {}, "selected_models": list(roles),
               "scope": "optional_public_base_K_comparison" if comparison else "one_public_model_all96_payment_full48_canary_three_seeds"}
    save(report_path, summary)
    try:
        dataset, native = assets["evaluation"], assets["evaluation"]["public_native"]
        downloaded = Path(hf_hub_download(dataset["repo_id"], native["name"], repo_type="dataset", revision=dataset["revision"],
                                          token=False, cache_dir=scratch / "native-cache"))
        raw = downloaded.read_bytes()
        require(pin(raw) == {k: native[k] for k in ("bytes", "sha256")}, "Downloaded public native envelope differs")
        envelope = scratch / "public-native-envelope.json"
        envelope.write_bytes(raw)
        for label in roles:
            model = assets[label]
            command = [sys.executable, "-B", "-m", "competition.ledgerpe_public.evaluate",
                       "--model", model["repo_id"], "--model-revision", model["revision"],
                       "--data", dataset["repo_id"], "--data-revision", dataset["revision"],
                       "--manifest", dataset["manifest"]["name"], "--manifest-sha256", dataset["manifest"]["sha256"],
                       "--public-native-envelope", str(envelope), "--public-native-envelope-sha256", native["sha256"],
                       "--public-native-image-id", native["image_id"], "--seeds", *map(str, SEEDS),
                       "--seconds", str(args.seconds), "--scratch", str(scratch / label), "--output", str(output / label)]
            subprocess.run(command, cwd=ROOT, env=environment(ROOT), check=True)
            report = json.loads((output / label / "summary.json").read_bytes())
            require(report["status"] == "complete" and report["seeds"] == SEEDS, "Incomplete arm")
            require(report["case_count"] == 96 and report["case_evaluations"] == 288
                    and report["canary_count"] == 48 and len(report["payment"]) == len(report["canary"]) == 3,
                    "Official reproduction requires full96 payment/full48 canary at all three seeds")
            summary["arms"][label] = report
            save(report_path, summary)
        if comparison:
            base, candidate = (summary["arms"][name] for name in ("base", "candidate"))
            for key in ("case_count", "case_evaluations", "canary_count", "manifest_sha256", "native_attestation_sha256", "frozen_source_manifest_sha256"):
                require(base[key] == candidate[key], "Matched comparison differs: " + key)
            summary.update(comparison_complete=True,
                           task_success_count_delta=candidate["success_count"] - base["success_count"],
                           task_success_rate_delta=candidate["task_success_rate"] - base["task_success_rate"])
        summary.update(status="complete", completed_model_count=len(roles))
        # Per-case and canary reports remain available for paired analyses; a rate
        # difference alone is neither a significance test nor a release gate.
    except BaseException as exc:
        summary.update(status="failed", failure_type=type(exc).__name__)
        raise
    finally:
        save(report_path, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("eval", "compare", "train"):
        command = commands.add_parser(name)
        command.add_argument("--assets", type=Path, required=True)
        command.add_argument("--assets-sha256", required=True)
        if name in ("eval", "compare"):
            command.add_argument("--scratch", required=True)
            command.add_argument("--output", required=True)
            command.add_argument("--seconds", type=int, default=3300)
            if name == "eval":
                command.add_argument("--model", choices=("base", "candidate"), default="candidate",
                                     help="Score exactly one asset-index model; never inferred from checkout")
        else:
            command.add_argument("--paths", required=True)
            command.add_argument("--paths-sha256", required=True)
            command.add_argument("--work-dir", required=True)
            command.add_argument("--execute", action="store_true")
    commands.add_parser("check-source")
    args = parser.parse_args(argv)
    source_pin = verify_source()
    if args.command == "check-source":
        sys.stdout.write(json.dumps({"status": "SOURCE_BYTES_VERIFIED_NOT_NATIVE_PROOF", "source_allowlist": source_pin}, sort_keys=True) + "\n")
        return
    assets = load_assets(args.assets, args.assets_sha256, args.command)
    if args.command in ("eval", "compare"):
        evaluate(args, assets, source_pin)
    else:
        physical(args.work_dir)
        path_map = physical(args.paths)
        sha(args.paths_sha256, "local path map")
        require(pin(path_map.read_bytes())["sha256"] == args.paths_sha256, "Local path map SHA256 differs")
        for value in json.loads(path_map.read_bytes()).values():
            physical(value)
        recipe = ROOT / "recipes/k96"
        command = [sys.executable, "-B", str(recipe / "run_local.py"), "--public-local-inputs", "--paths", args.paths,
                   "--paths-sha256", args.paths_sha256, "--work-dir", args.work_dir]
        if args.execute:
            command.append("--execute")
        subprocess.run(command, cwd=recipe, env=environment(recipe / "source"), check=True)


if __name__ == "__main__":
    main()
