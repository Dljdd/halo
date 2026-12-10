"""Score one served alias with the unchanged canonical graders and retain complete raw evidence."""

import json
from pathlib import Path

from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.serve_evaluate import URL, evaluate_regression


def write_report(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def verify_trace_models(report: dict, alias: str) -> None:
    for trace in report["request_traces"]:
        if trace["error_type"] is None and trace["returned_model"] != alias:
            raise ValueError("A response identifies a different served model")


def score_payment(cases, alias: str, seed: int, contract: dict, path: Path, *, base_url: str | None = None) -> dict:
    policy = ChatPolicy(base_url or URL + "/v1", alias, seed=seed, request_limit=3 * len(cases), max_output_tokens=768)
    try:
        report = evaluate_model(cases, policy)
    except BaseException as exc:
        write_report(
            path.with_name(path.stem + "-interrupted.json"),
            {
                "status": "interrupted",
                "complete": False,
                "planned_case_count": len(cases),
                "seed": seed,
                "failure_type": type(exc).__name__,
                "request_traces": list(policy.request_traces),
                "usage": policy.usage,
                "evaluation_contract": contract,
            },
        )
        raise
    report.update(seed=seed, split="aggregation", benchmark="ledgerpe-aggregation-v3")
    write_report(path, report)
    if report["evaluation_contract"] != contract or report["case_count"] != len(cases):
        raise ValueError("Scored payment report differs from its sealed contract")
    verify_trace_models(report, alias)
    return report


def _canary_snapshot(parts, alias: str, seed: int, *, complete: bool) -> dict:
    cases = [case for part in parts for case in part["cases"]]
    traces = [
        {
            **trace,
            "chunk_index": index + 1,
            "chunk_request_index": trace["request_index"],
            "request_index": offset + local + 1,
        }
        for index, part in enumerate(parts)
        for offset in [sum(len(previous["request_traces"]) for previous in parts[:index])]
        for local, trace in enumerate(part["request_traces"])
    ]
    return {
        "scope": "48_project_heldout_questions_in_two_ordered_24_question_chunks_not_full_MMLU",
        "model": alias,
        "seed": seed,
        "complete": complete,
        "planned_case_count": 48,
        "case_count": len(cases),
        "unscored_case_count": 48 - len(cases),
        "correct_count": sum(case["correct"] for case in cases),
        "accuracy": sum(case["correct"] for case in cases) / 48 if complete else None,
        "failure_count": sum(case["failure"] is not None for case in cases),
        "grading": "unchanged_exact_single_ABCD_letter_after_whitespace_strip;all_failures_in_denominator",
        "cases": cases,
        "request_traces": traces,
        "usage": {"request_count": len(traces), "request_limit": 48},
        "chunk_count": len(parts),
        "trace_index_note": "Rawpartfiles preserve each grader trace. Combined request_index is sequential; chunk_request_index retains the original.",
    }


def score_canary(rows, alias: str, seed: int, path: Path, *, base_url: str | None = None) -> dict:
    """Use the frozen 24-request grader twice; never silently exhaust its limit at question25."""
    if len(rows) != 48:
        raise ValueError("The aggregation canary requires exactly48 sealed questions")
    part_paths = [path.with_name(path.stem + f"-part{index}.json") for index in (1, 2)]
    if any(p.exists() for p in [path, *part_paths, path.with_name(path.stem + "-interrupted.json")]):
        raise ValueError("Use fresh canary report paths")
    parts = []
    for index, part_path in enumerate(part_paths):

        def interrupted(partial, part_path=part_path):
            partial["scope"] = "interrupted_24_question_subset_of48_project_heldout_canary"
            write_report(part_path.with_name(part_path.stem + "-interrupted.json"), partial)
            write_report(
                path.with_name(path.stem + "-interrupted.json"),
                _canary_snapshot([*parts, partial], alias, seed, complete=False),
            )

        part = evaluate_regression(
            rows[index * 24 : (index + 1) * 24],
            alias,
            seed,
            base_url=base_url,
            verify_alias=False,
            on_interrupted=interrupted,
        )
        # Only descriptive scope changes: raw responses, exact-letter grades and failed outcomes are untouched.
        part["scope"] = "24_question_subset_of48_project_heldout_canary_not_full_MMLU"
        write_report(part_path, part)
        verify_trace_models(part, alias)
        if part["case_count"] != 24 or len(part["cases"]) != 24:
            raise ValueError("Frozen canary grader returned an incomplete chunk")
        parts.append(part)
    report = _canary_snapshot(parts, alias, seed, complete=True)
    write_report(path, report)
    return report


def score_endpoint(
    cases, alias: str, seeds, contract: dict, output: Path, *, canary_rows=None, base_url: str | None = None
) -> dict:
    """Retain unchanged canonical scores and raw traces for one already served alias; weights remain unverified."""
    reports, canaries = [], []
    if canary_rows is not None and len(canary_rows) != 48:
        raise ValueError("The prospective canary requires 48 sealed questions")
    for seed in seeds:
        path = output / f"seed{seed}.json"
        if path.exists():
            raise ValueError("Use fresh report paths")
        report = score_payment(cases, alias, seed, contract, path, base_url=base_url)
        reports.append({"seed": seed, "aggregate": report["aggregate"]})
    if canary_rows is not None:
        for seed in seeds:
            path = output / f"canary-seed{seed}.json"
            if path.exists():
                raise ValueError("Use fresh canary report paths")
            report = score_canary(canary_rows, alias, seed, path, base_url=base_url)
            canaries.append({"seed": seed, "correct": report["correct_count"], "failures": report["failure_count"]})
    return {"payment": reports, "canary": canaries}
