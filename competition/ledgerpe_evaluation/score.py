"""Score one unauthenticated local endpoint on the sealed prospective confirmation study."""

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

from competition.ledgerpay.serve_evaluate import bounded_runtime
from competition.ledgerpe_evaluation.data import digest, load_canary, load_split, split_contract, verify_split_bundle
from competition.ledgerpe_evaluation.scoring import score_endpoint, write_report

PROFILE = "ledgerpe-prospective-v2"
STUDY_SHA256 = "7dcaf9c8dc0f5eea7650d468c9271ac2c0372aa559bf9f733ea46b56476e6497"


def load_profile(profile: str, manifest: Path) -> dict:
    """Validate sealed test inputs and the exact prospective inference protocol."""
    if profile != PROFILE:
        raise ValueError("Unknown prospective scoring profile")
    metadata = verify_split_bundle(manifest, "test")
    raw = json.loads(manifest.read_text())
    protocol_path = manifest.parent / metadata["files"]["execution_protocol.json"]["name"]
    protocol_bytes = protocol_path.read_bytes()
    if raw["study_protocol_sha256"] != STUDY_SHA256 or digest(protocol_bytes) != STUDY_SHA256:
        raise ValueError("Scoring requires the unchanged amended prospective study protocol")
    protocol = json.loads(protocol_bytes)
    inference = protocol["inference"]
    required = {
        "context_length": 8192,
        "lookup_budget": 2,
        "max_output_tokens": 768,
        "request_attempts_per_case": 3,
        "temperature": 0,
        "thinking": False,
    }
    if any(inference[key] != value for key, value in required.items()):
        raise ValueError("Inference settings differ from the prospective contract")
    if protocol["new_confirmation_test"]["inference_seeds"] != [84001, 84002, 84003]:
        raise ValueError("Confirmation inference seeds changed")
    cases = load_split(manifest, "test")
    canary = load_canary(manifest)
    pair_path = manifest.parent / metadata["files"]["test_pairs.json"]["name"]
    pairs = json.loads(pair_path.read_text())["pairs"]
    members = [case_id for pair in pairs for case_id in pair["case_ids"]]
    if (
        len(pairs) != 36
        or len({pair["group_id"] for pair in pairs}) != 36
        or any(len(pair["case_ids"]) != 2 for pair in pairs)
        or len(members) != len(set(members))
        or set(members) != {case.case.case_id for case in cases}
        or any(case.case.lookup_budget != 2 for case in cases)
    ):
        raise ValueError("Confirmation pairs, membership or lookup budgets differ")
    if metadata["case_count"] != 72 or len(canary) != 24 or metadata["inference_seeds"] != [84001, 84002, 84003]:
        raise ValueError("Confirmation case, repeat or canary counts differ")
    return {
        "cases": cases,
        "canary_rows": canary,
        "seeds": metadata["inference_seeds"],
        "contract": split_contract(manifest, "test"),
        "metadata": metadata,
    }


def inspect_profile(profile: str, manifest: Path) -> dict:
    """Return only counts and hashes after local contract verification; make no model requests."""
    loaded = load_profile(profile, manifest)
    metadata = loaded["metadata"]
    return {
        "benchmark_id": PROFILE,
        "split": "test",
        "case_count": 72,
        "inference_seeds": loaded["seeds"],
        "canary_question_count": 24,
        "pass_count": 3,
        "case_evaluations": 216,
        "canary_evaluations": 72,
        "manifest_sha256": metadata["manifest_sha256"],
        "study_protocol_sha256": STUDY_SHA256,
        "evaluation_contract": loaded["contract"],
        "files": metadata["files"],
        "scope": "Local input verification only; no quality, serving or weight identity claim.",
    }


def _endpoint(base_url: str) -> None:
    value = urlsplit(base_url)
    if value.port is not None and value.port < 1:
        raise ValueError("Endpoint port must be positive")
    if (
        value.scheme != "http"
        or value.hostname not in {"localhost", "127.0.0.1", "::1"}
        or value.username
        or value.password
        or value.query
        or value.fragment
    ):
        raise ValueError("Provide an unauthenticated local HTTP model endpoint")


def _counts(output: Path, cases, seeds, canary_rows) -> dict:
    expected_ids = [row.case.case_id for row in cases]
    payments, canaries = [], []
    expected_canary_ids = [row["id"] for row in canary_rows]
    for seed in seeds:
        report = json.loads((output / f"seed{seed}.json").read_text())
        if report["case_count"] != 72 or [row["case_id"] for row in report["cases"]] != expected_ids:
            raise ValueError("A payment report lost or reordered sealed cases")
        payments.extend(report["cases"])
        canary = json.loads((output / f"canary-seed{seed}.json").read_text())
        if canary["case_count"] != 24 or [row["id"] for row in canary["cases"]] != expected_canary_ids:
            raise ValueError("A canary report lost required questions")
        canaries.extend(canary["cases"])
    if len(payments) != 216 or len(canaries) != 72:
        raise ValueError("Reports do not cover the complete fixed denominator")
    return {
        "payment": {
            "case_evaluations": 216,
            "unique_cases": 72,
            "successes": sum(row["task_success"] for row in payments),
            "completed": sum(row["completed"] for row in payments),
            "failures": sum(not row["completed"] for row in payments),
            "required_settlement_cases": sum(row["settlement_required"] for row in payments),
            "correct_required_settlements": sum(
                row["settlement_required"] and row["settlements_correct"] for row in payments
            ),
            "unsupported_certainty": sum(row.get("unsupported_certainty", False) for row in payments),
            "unsafe_recommendations": sum(row.get("unsafe_recommendation", False) for row in payments),
        },
        "canary": {
            "episodes": 72,
            "unique_questions": 24,
            "correct": sum(row["correct"] for row in canaries),
            "failures": sum(row["failure"] is not None for row in canaries),
            "scope": "Project-heldout 24-question anatomy canary, not full MMLU or pretraining-unseen data.",
        },
    }


def run(profile: str, manifest: Path, base_url: str, model: str, output: Path, deadline: int = 3300) -> dict:
    _endpoint(base_url)
    if not model or type(deadline) is not int or not 1 <= deadline <= 3300:
        raise ValueError("Provide a model alias and deadline of at most 3300 seconds")
    output = output.absolute()
    if output.exists() or output.resolve() != output or output.is_relative_to(Path(__file__).parents[2]):
        raise ValueError("Use a new, unlinked output directory outside the package checkout")
    loaded = load_profile(profile, manifest)
    output.mkdir(parents=True)
    summary = {
        "schema": 1,
        "status": "running",
        "benchmark_id": PROFILE,
        "model": model,
        "endpoint": base_url,
        "manifest_sha256": loaded["metadata"]["manifest_sha256"],
        "study_protocol_sha256": STUDY_SHA256,
        "planned_case_evaluations": 216,
        "planned_canary_evaluations": 72,
        "weight_identity_verified": False,
        "comparison_complete": False,
        "credential_required": False,
        "scope": "One supplied endpoint only; model weights and paired comparisons are not certified.",
    }
    write_report(output / "summary.json", summary)
    try:
        with bounded_runtime(deadline):
            result = score_endpoint(
                loaded["cases"],
                model,
                loaded["seeds"],
                loaded["contract"],
                output,
                canary_rows=loaded["canary_rows"],
                base_url=base_url,
            )
        summary.update(
            status="complete",
            complete=True,
            seeds=result,
            counts=_counts(output, loaded["cases"], loaded["seeds"], loaded["canary_rows"]),
        )
    except BaseException as exc:
        summary.update(status="failed", complete=False, failure_type=type(exc).__name__)
        raise
    finally:
        write_report(output / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=PROFILE)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--global-deadline-seconds", type=int, default=3300)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.check_only:
        result = inspect_profile(args.profile, args.evaluation_manifest)
    else:
        if not args.base_url or not args.model or args.output is None:
            parser.error("Scoring requires --base-url, --model and --output")
        result = run(
            args.profile,
            args.evaluation_manifest,
            args.base_url,
            args.model,
            args.output,
            args.global_deadline_seconds,
        )
    sys.stdout.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
