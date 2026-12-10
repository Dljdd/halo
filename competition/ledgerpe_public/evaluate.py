"""Score one public checkpoint with the frozen executor, native decoder and canonical graders."""

import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.serve_evaluate import URL, bounded_runtime, server_environment
from competition.ledgerpe_aggregation.scoring import score_canary, verify_trace_models, write_report
from competition.ledgerpe_executor.claims import EXECUTOR_CONTRACT_VERSION
from competition.ledgerpe_executor.policy import ExecutorChatPolicy
from competition.ledgerpe_executor.server import (
    TEMPLATE_PATH,
    capacity_prefix_record,
    capacity_prefixes,
    load_capacity_tokenizer,
    running_server,
    verify_decoder_attestation,
    verify_installed_packages,
    verify_model_config,
    verify_served_assets,
    verify_served_prefixes,
)

from .admission import (
    BENCHMARK,
    IMAGE,
    SOURCE_ROOT,
    arguments,
    descriptor,
    load_canary,
    load_cases,
    manifest,
    read_file,
    read_manifest_file,
    require,
    sha256,
    verify_processor,
    verify_sources,
)

ALIAS = "ledgerpe-public-model"


def fresh_directory(path):
    path.mkdir(parents=True, exist_ok=True)
    require(not any(path.iterdir()), "Use fresh empty scratch and output directories")


def stage_public_data(args):
    if args.public_fixture_dir is not None:
        root = args.public_fixture_dir
        raw = read_manifest_file(root, args.manifest)
    else:
        root = args.scratch / "public-data"
        root.mkdir()
        path = Path(hf_hub_download(args.data, args.manifest, repo_type="dataset", revision=args.data_revision,
                                    token=False, cache_dir=args.scratch / "cache/hub"))
        raw = path.read_bytes()
    record = manifest(raw, args.manifest_sha256)
    if args.data is not None:
        entries = [record["fixtures"], record["native_attestation"], *record["tokenizer_files"].values()]
        if record["canary"] is not None:
            entries.append(record["canary"])
        for entry in entries:
            descriptor(entry)
            source = Path(hf_hub_download(args.data, entry["name"], repo_type="dataset", revision=args.data_revision,
                                         token=False, cache_dir=args.scratch / "cache/hub"))
            require(source.stat().st_size == entry["bytes"], "Public download size differs")
            destination = root / entry["name"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            require(not destination.exists(), "Public manifest file names must be distinct")
            shutil.copyfile(source, destination)
            read_file(root, entry)
    return root, record


def stage_renderer(root, record, attestation):
    directory = TEMPLATE_PATH.parent
    require(directory.resolve() == directory, "Fixed BASE renderer directory must be canonical")
    directory.mkdir(parents=True, exist_ok=True)
    require({path.name for path in directory.iterdir()} <= set(record["tokenizer_files"]), "Use a dedicated BASE renderer directory")
    for name, entry in record["tokenizer_files"].items():
        raw = read_file(root, entry)
        path = directory / name
        if path.exists():
            require(not path.is_symlink() and path.is_file() and path.read_bytes() == raw, "Existing BASE renderer differs")
        else:
            path.write_bytes(raw)
    return verify_served_assets(directory, attestation)


def select_native_proof(root, record, args):
    raw = read_file(root, record["native_attestation"])
    pin, image_id = record["native_attestation"]["sha256"], record["native_image_id"]
    original = verify_decoder_attestation(raw, pin, image_id)
    if args.public_native_envelope is None:
        return raw, pin, image_id, original
    path = args.public_native_envelope
    require(not path.is_symlink() and path.is_file(), "Actual public native envelope file required")
    raw = read_file(path.parent, {"name": path.name, "bytes": path.stat().st_size,
                                 "sha256": args.public_native_envelope_sha256})
    pin, image_id = args.public_native_envelope_sha256, args.public_native_image_id
    public = verify_decoder_attestation(raw, pin, image_id)
    # Cross-proof equivalence excludes only the deployment SDK. The selected proof's
    # own package/source assertions remain fully enforced by running_server.
    for key in ("installed_versions", "installed_source_files"):
        previous = {name: value for name, value in original[key].items() if name.split("/")[0] != "modal"}
        current = {name: value for name, value in public[key].items() if name.split("/")[0] != "modal"}
        require(current == previous, "Public native proof changed scientific package versions or source files")
    for key in ("served_assets", "config_tokenizer_signature", "frontend_source_files", "tokenization_kwargs"):
        require(public[key] == original[key], "Public native proof changed frozen renderer or frontend identity")
    return raw, pin, image_id, public


def score_payment(cases, seed, contract, path):
    policy = ExecutorChatPolicy(URL + "/v1", ALIAS, seed=seed, request_limit=len(cases))
    try:
        report = evaluate_model(cases, policy)
    except BaseException as exc:
        write_report(path.with_name(path.stem + "-interrupted.json"), {
            "status": "interrupted", "complete": False, "planned_case_count": len(cases),
            "seed": seed, "failure_type": type(exc).__name__, "case_traces": list(policy.case_traces),
            "request_traces": list(policy.request_traces), "usage": policy.usage, "evaluation_contract": contract,
        })
        raise
    report.update(seed=seed, split="public", benchmark=BENCHMARK, executor_contract_version=EXECUTOR_CONTRACT_VERSION,
                  case_traces=list(policy.case_traces))
    write_report(path, report)
    require(report["evaluation_contract"] == contract and report["case_count"] == len(cases), "Canonical grader denominator or contract differs")
    verify_trace_models(report, ALIAS)
    return report


def run(args):
    source_pin = verify_sources()
    fresh_directory(args.output)
    fresh_directory(args.scratch)
    summary = {
        "schema": 1, "status": "running", "benchmark": BENCHMARK, "comparison_complete": False,
        "scope": "one_public_model; public fixture admission; not a private-study custody or training-lineage attestation",
        "model": args.model, "model_revision": args.model_revision, "image": IMAGE,
        "public_data": {"repo": args.data, "revision": args.data_revision,
                        "local_released_fixture": str(args.public_fixture_dir) if args.public_fixture_dir else None},
        "manifest_sha256": args.manifest_sha256, "frozen_source_manifest_sha256": source_pin,
        "seeds": args.seeds, "payment": [], "canary": [],
    }
    write_report(args.output / "summary.json", summary)
    try:
        with bounded_runtime(args.seconds):
            root, record = stage_public_data(args)
            cases, canary = load_cases(root, record), load_canary(root, record)
            native_raw, native_pin, native_image_id, native = select_native_proof(root, record, args)
            for name, expected in native["frontend_source_files"].items():
                read_file(SOURCE_ROOT, {"name": name, **expected})
            summary["installed_package_verification"] = {}
            verify_installed_packages(native, observations=summary["installed_package_verification"])
            assets = stage_renderer(root, record, native)
            summary.update(case_count=len(cases), canary_count=len(canary) if canary is not None else 0,
                           original_native_attestation_sha256=record["native_attestation"]["sha256"],
                           native_attestation_sha256=native_pin, native_proof_image_id=native_image_id,
                           separately_executed_public_native_override=args.public_native_envelope is not None,
                           served_assets=assets)
            write_report(args.output / "summary.json", summary)
            model = Path(snapshot_download(args.model, revision=args.model_revision, token=False,
                                          cache_dir=args.scratch / "cache/hub", local_dir=args.scratch / "model",
                                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja"]))
            config_raw = (model / "config.json").read_bytes()
            config = verify_model_config(model, native, {"bytes": len(config_raw), "sha256": sha256(config_raw)})
            processor = verify_processor(model)
            prefixes = list(capacity_prefixes(cases, canary))
            tokenizer = load_capacity_tokenizer(TEMPLATE_PATH.parent, native)
            capacity = {"schema": 1, "scope": "public_explicit_fixture", "prefixes": [
                capacity_prefix_record(tokenizer, *prefix) for prefix in prefixes
            ]}
            require(all(row["fits"] for row in capacity["prefixes"]), "Public fixture exceeds frozen context/output capacity")
            write_report(args.output / "capacity.json", capacity)
            environment = server_environment(args.scratch)
            environment.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
            with running_server(str(model), ALIAS, args.output, environment, native_image_id,
                                attestation_raw=native_raw, attestation_sha256=native_pin) as identity:
                identity["public_model_config"] = config
                identity["public_model_processor"] = processor
                identity["public_ecr_image_required"] = IMAGE
                identity["served_prefix_verification"] = {}
                verify_served_prefixes(ALIAS, prefixes, capacity, observations=identity["served_prefix_verification"])
                write_report(args.output / "serving-identity-base.json", identity)
                for seed in args.seeds:
                    report = score_payment(cases, seed, record["evaluation_contract"], args.output / f"seed{seed}.json")
                    summary["payment"].append({"seed": seed, "aggregate": report["aggregate"],
                                               "success_count": sum(row["task_success"] for row in report["cases"])})
                    write_report(args.output / "summary.json", summary)
                if canary is not None:
                    for seed in args.seeds:
                        report = score_canary(canary, ALIAS, seed, args.output / f"canary-seed{seed}.json")
                        summary["canary"].append({"seed": seed, "correct": report["correct_count"], "failures": report["failure_count"]})
                        write_report(args.output / "summary.json", summary)
            summary.update(status="complete", case_evaluations=len(cases) * len(args.seeds),
                           success_count=sum(row["success_count"] for row in summary["payment"]))
            summary["task_success_rate"] = summary["success_count"] / summary["case_evaluations"]
    except BaseException as exc:
        summary.update(status="failed", failure_type=type(exc).__name__)
        raise
    finally:
        write_report(args.output / "summary.json", summary)
    return summary


def main():
    args = arguments()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_DISABLED="true")
    sys.stdout.write(json.dumps(run(args), sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
