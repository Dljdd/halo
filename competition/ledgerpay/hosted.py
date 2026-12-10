"""Bounded model evaluation retaining protocol and transport failures in the denominator."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from .domain import Scenario
from .evaluation import evaluate_investigations
from .investigation import InvestigationSession
from .policy import ChatPolicy, PolicyFailure
from .protocol import PROTOCOL_VERSION


def _summary(rows: Sequence[dict]) -> dict:
    if not rows:
        return {"case_count": 0}
    numeric = [row for row in rows if row["settlement_required"]]
    return {
        "case_count": len(rows),
        "completed_case_count": sum(row["completed"] for row in rows),
        "failure_count": sum(not row["completed"] for row in rows),
        "completion_rate": fmean(row["completed"] for row in rows),
        "task_success_rate": fmean(row["task_success"] for row in rows),
        "mean_lookup_count": fmean(row["lookup_count"] for row in rows),
        "settlement_required_cases": len(numeric),
        "required_settlement_accuracy": fmean(row["settlements_correct"] for row in numeric) if numeric else None,
    }


def _contract(scenarios: Sequence[Scenario]) -> dict:
    serialized = json.dumps([asdict(row) for row in scenarios], sort_keys=True, default=sorted)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "scenarios_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
        **{
            f"{name}_sha256": hashlib.sha256(Path(__file__).with_name(f"{name}.py").read_bytes()).hexdigest()
            for name in ("evaluation", "protocol", "domain", "investigation")
        },
    }


def evaluate_model(scenarios: Sequence[Scenario], policy: ChatPolicy) -> dict:
    """Score completed diagnoses canonically and count every unfinished case as unsuccessful."""
    completed_scenarios = []
    investigations = []
    rows = []
    for scenario in scenarios:
        session = InvestigationSession(scenario)
        first_request = len(policy.request_traces)
        try:
            investigation = policy.investigate(session)
        except (ValueError, OSError) as exc:
            rows.append(
                {
                    "case_id": scenario.case.case_id,
                    "completed": False,
                    "task_success": False,
                    "settlement_required": bool(scenario.expected.settlements),
                    "settlements_correct": False,
                    "lookup_count": session.lookup_count,
                    "budget_violations": session.budget_violations,
                    "observations": [asdict(observation) for observation in session.observations],
                    "failure": {
                        "kind": exc.kind if isinstance(exc, PolicyFailure) else type(exc).__name__,
                        "message": str(exc) if isinstance(exc, PolicyFailure) else "Model request failed",
                    },
                    "request_indices": list(range(first_request + 1, len(policy.request_traces) + 1)),
                }
            )
        else:
            completed_scenarios.append(scenario)
            investigations.append(investigation)
            rows.append(
                {
                    "case_id": scenario.case.case_id,
                    "completed": True,
                    "lookup_count": investigation.lookup_count,
                    "failure": None,
                    "request_indices": list(range(first_request + 1, len(policy.request_traces) + 1)),
                }
            )
    completed = evaluate_investigations(completed_scenarios, investigations, policy="model")
    scores = iter(completed["cases"])
    for row in rows:
        if row["completed"]:
            row.update(next(scores))
    return {
        "policy": "model",
        "model": policy.model,
        "endpoint": policy.endpoint,
        "request_parameters": policy.parameters,
        "evaluation_contract": _contract(scenarios),
        "case_count": len(scenarios),
        "aggregate": _summary(rows),
        "by_family": {
            family: _summary([row for scenario, row in zip(scenarios, rows, strict=True) if scenario.family == family])
            for family in sorted({scenario.family for scenario in scenarios})
        },
        "cases": rows,
        "completed_evaluation": completed,
        "investigations": [asdict(investigation) for investigation in investigations],
        "request_traces": list(policy.request_traces),
        "usage": policy.usage,
    }
