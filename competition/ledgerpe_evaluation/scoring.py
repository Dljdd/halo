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
    report.update(seed=seed, split="prospective", benchmark="ledgerpe-prospective-v2")
    write_report(path, report)
    if report["evaluation_contract"] != contract or report["case_count"] != len(cases):
        raise ValueError("Scored payment report differs from its sealed contract")
    verify_trace_models(report, alias)
    return report


def score_endpoint(
    cases, alias: str, seeds, contract: dict, output: Path, *, canary_rows=None, base_url: str | None = None
) -> dict:
    """Retain unchanged canonical scores and raw traces for one already served alias; weights remain unverified."""
    reports, canaries = [], []
    if canary_rows is not None and len(canary_rows) != 24:
        raise ValueError("The prospective canary requires 24 sealed questions")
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
            report = evaluate_regression(
                canary_rows,
                alias,
                seed,
                base_url=base_url,
                verify_alias=False,
                on_interrupted=lambda partial, path=path: write_report(
                    path.with_name(path.stem + "-interrupted.json"), partial
                ),
            )
            write_report(path, report)
            verify_trace_models(report, alias)
            canaries.append({"seed": seed, "correct": report["correct_count"], "failures": report["failure_count"]})
    return {"payment": reports, "canary": canaries}
