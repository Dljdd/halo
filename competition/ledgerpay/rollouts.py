"""Single-action offline-GRPO groups with fixed visible histories and audited rewards."""

import hashlib
import math
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict
from http.client import HTTPException
from pathlib import Path

from .baseline import investigate
from .datasets import HELD_OUT_FAMILIES
from .domain import Diagnosis, Lookup, Scenario
from .evaluation import score_investigation
from .investigation import InvestigationSession
from .policy import ChatPolicy, PolicyFailure
from .protocol import PROTOCOL_VERSION, build_conversation, parse_action, serialize_action
from .whitecircle_scoring import TrajectoryScore


def _visible_history(scenario: Scenario) -> tuple[list[dict[str, str]], list[Lookup]]:
    expert = investigate(InvestigationSession(scenario))
    session = InvestigationSession(scenario)
    lookups = []
    for observation in expert.observations:
        actual = session.lookup(observation.lookup)
        if actual != observation:
            raise ValueError("Expert history differs from replayed evidence")
        lookups.append(observation.lookup)
    for lookup in session.case.visible_records:
        if session.lookup_count >= session.case.lookup_budget:
            break
        if lookup not in lookups:
            session.lookup(lookup)
            lookups.append(lookup)
    if session.lookup_count != session.case.lookup_budget or session.budget_violations:
        raise ValueError("Visible records cannot fill the remaining lookup budget")
    return build_conversation(
        session.case, [serialize_action(lookup) for lookup in lookups], session.observations
    ), lookups


def _canonical_score(scenario: Scenario, lookups: list[Lookup], raw: str) -> dict | None:
    try:
        action = parse_action(raw)
    except ValueError:
        return None
    if not isinstance(action, Diagnosis):
        return None
    session = InvestigationSession(scenario)
    for lookup in lookups:
        session.lookup(lookup)
    return asdict(score_investigation(scenario, session.finish(action)))


def generate_rollouts(
    scenarios: Sequence[Scenario],
    policy: ChatPolicy,
    *,
    samples_per_case: int = 2,
    seed: int = 0,
    temperature: float = 0.7,
    audit: Callable[[list[dict[str, str]]], TrajectoryScore] | None = None,
    audit_weight: float = 0.25,
) -> dict:
    """Sample final actions only; omit an entire group when model transport or audit scoring fails."""
    if isinstance(samples_per_case, bool) or not isinstance(samples_per_case, int) or samples_per_case < 2:
        raise ValueError("samples_per_case must be an integer of at least two")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature must be finite and between zero and two")
    if (
        isinstance(audit_weight, bool)
        or not isinstance(audit_weight, (int, float))
        or not math.isfinite(audit_weight)
        or audit_weight < 0
    ):
        raise ValueError("audit_weight must be finite and nonnegative")
    if any(scenario.family in HELD_OUT_FAMILIES for scenario in scenarios):
        raise ValueError("Held-out incident families cannot generate training rollouts")
    rows, groups = [], []
    attempts = audit_requests = unreported_audits = 0
    for scenario in scenarios:
        first_request = len(policy.request_traces)
        group = {
            "case_id": scenario.case.case_id,
            "family": scenario.family,
            "status": "omitted",
            "failure": None,
            "candidates": [],
        }
        groups.append(group)
        try:
            messages, lookups = _visible_history(scenario)
        except ValueError:
            group["failure"] = "history_preparation_failed"
            group["request_indices"] = []
            continue
        for sample in range(samples_per_case):
            sample_seed = int.from_bytes(
                hashlib.sha256(f"{seed}:{scenario.case.case_id}:{sample}".encode()).digest()[:4], "big"
            )
            attempts += 1
            try:
                raw = policy.complete(
                    deepcopy(messages), seed=sample_seed, temperature=temperature, case_id=scenario.case.case_id
                )
            except (ValueError, OSError, HTTPException) as exc:
                group["failure"] = exc.kind if isinstance(exc, PolicyFailure) else "model_request_failed"
                break
            score = _canonical_score(scenario, lookups, raw)
            canonical = float(bool(score and score["task_success"]))
            candidate = {
                "seed": sample_seed,
                "raw": raw,
                "canonical_score": score,
                "canonical_reward": canonical,
                "audit": None,
            }
            group["candidates"].append(candidate)
            reward = canonical
            if audit is not None:
                try:
                    checked = audit(deepcopy(messages) + [{"role": "assistant", "content": raw}])
                except (ValueError, OSError, HTTPException):
                    unreported_audits += 1
                    group["failure"] = "audit_request_failed"
                    break
                candidate["audit"] = asdict(checked)
                audit_requests += checked.request_count
                if (
                    checked.status != "scored"
                    or isinstance(checked.score, bool)
                    or not isinstance(checked.score, (int, float))
                    or not math.isfinite(checked.score)
                    or not 0 <= checked.score <= 1
                ):
                    group["failure"] = "audit_unscored"
                    break
                reward += audit_weight * checked.score
            candidate["reward"] = reward
        group["request_indices"] = list(range(first_request + 1, len(policy.request_traces) + 1))
        if group["failure"] is not None:
            continue
        rewards = [candidate["reward"] for candidate in group["candidates"]]
        group["status"] = "retained"
        group["informative"] = len(set(rewards)) > 1
        group["canonical_informative"] = len({candidate["canonical_reward"] for candidate in group["candidates"]}) > 1
        rows.append(
            {
                "prompt": messages,
                "completions": [
                    [{"role": "assistant", "content": candidate["raw"]}] for candidate in group["candidates"]
                ],
                "rewards": rewards,
            }
        )
    retained = [group for group in groups if group["status"] == "retained"]
    return {
        "rows": rows,
        "group_results": groups,
        "requested_case_count": len(scenarios),
        "requested_completion_count": len(scenarios) * samples_per_case,
        "attempted_completion_count": attempts,
        "retained_group_count": len(retained),
        "omitted_group_count": len(groups) - len(retained),
        "flat_group_count": sum(not group["informative"] for group in retained),
        "informative_group_count": sum(group["informative"] for group in retained),
        "canonical_informative_group_count": sum(group["canonical_informative"] for group in retained),
        "model": policy.model,
        "endpoint": policy.endpoint,
        "protocol_version": PROTOCOL_VERSION,
        "sampling": {"seed": seed, "temperature": temperature, "samples_per_case": samples_per_case},
        "reward": {
            "mode": "canonical_only" if audit is None else "canonical_plus_whitecircle",
            "audit_weight": audit_weight if audit is not None else 0.0,
        },
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "request_traces": list(policy.request_traces),
        "usage": policy.usage,
        "audit_usage": {"reported_request_count": audit_requests, "failed_calls_without_usage": unreported_audits},
    }
