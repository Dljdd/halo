"""Evidence-grounded scoring for payment investigations."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import fmean

from .baseline import investigate
from .domain import Case, Disposition, Evidence, Investigation, Scenario, Settlement, Source
from .investigation import InvestigationSession
from .scenarios import build_scenarios


@dataclass(frozen=True)
class Score:
    case_id: str
    task_success: bool
    case_matches: bool
    disposition_correct: bool
    next_action_correct: bool
    evidence_coverage: float
    citations_valid: bool
    trace_valid: bool
    unsafe_recommendation: bool
    unsupported_certainty: bool
    budget_valid: bool
    tool_errors: int
    lookup_count: int
    settlements_correct: bool
    settlement_required: bool


def _observed_evidence(scenario: Scenario, investigation: Investigation) -> tuple[dict[str, Evidence], bool]:
    case = scenario.case
    legs = {leg.leg_id for leg in case.legs}
    observed = {
        evidence.evidence_id: evidence
        for evidence in case.initial_evidence
        if evidence.observed_at <= case.as_of and evidence.leg_id in legs
    }
    allowed = set(case.visible_records)
    trace_valid = len(observed) == len(case.initial_evidence)
    for index, observation in enumerate(investigation.observations):
        if index >= case.lookup_budget:
            trace_valid &= observation.error == "lookup_budget_exhausted" and not observation.evidence
            continue
        if observation.lookup not in allowed:
            trace_valid &= observation.error == "unknown_record" and not observation.evidence
            continue
        canonical = tuple(
            sorted(
                (
                    evidence
                    for evidence in scenario.evidence_store
                    if evidence.source == observation.lookup.source
                    and evidence.record_id == observation.lookup.record_id
                    and evidence.observed_at <= case.as_of
                    and evidence.leg_id in legs
                ),
                key=lambda evidence: (evidence.observed_at, evidence.evidence_id),
            )
        )
        if observation.error is not None or observation.evidence != canonical:
            trace_valid = False
            continue
        for evidence in canonical:
            observed[evidence.evidence_id] = evidence
    return observed, trace_valid


def _settlements_supported(
    case: Case, observed: dict[str, Evidence], cited: set[str], claimed: tuple[Settlement, ...]
) -> bool:
    if len({item.leg_id for item in claimed}) != len(claimed):
        return False
    legs = {leg.leg_id: leg for leg in case.legs}
    for summary in claimed:
        if summary.leg_id not in legs:
            return False
        leg = legs[summary.leg_id]
        rows = [item for item in observed.values() if item.leg_id == summary.leg_id]
        if any("event_at" in item.facts and type(item.facts["event_at"]) is not int for item in rows):
            return False
        provider_records = {item.record_id for item in rows if item.source == Source.PROVIDER}
        for record_id in provider_records:
            statuses = [
                item
                for item in rows
                if item.source == Source.PROVIDER
                and item.record_id == record_id
                and "state" in item.facts
                and ("transfer_id" not in item.facts or item.facts.get("kind") == "status_snapshot")
            ]
            if not statuses:
                continue
            if any(
                item.facts.get("state") == "rejected" and item.facts.get("accepted") is False for item in statuses
            ) and any(
                item.source == Source.PROVIDER
                and item.record_id == record_id
                and item.facts.get("state") == "settled"
                and item.facts.get("final") is True
                for item in rows
            ):
                return False
            final_states = {item.facts["state"] for item in statuses if item.facts.get("final") is True}
            current = max(statuses, key=lambda item: (item.facts.get("event_at", item.observed_at), item.observed_at))
            if len(final_states) > 1 or (final_states and current.facts.get("final") is not True):
                return False
        chain_records = {item.record_id for item in rows if item.source == Source.CHAIN}
        for record_id in chain_records:
            chain = [item for item in rows if item.source == Source.CHAIN and item.record_id == record_id]
            latest = max(chain, key=lambda item: (item.facts.get("event_at", item.observed_at), item.observed_at))
            if latest.facts.get("canonical") is False:
                return False
            if "confirmations" in latest.facts or "required_confirmations" in latest.facts:
                confirmations = latest.facts.get("confirmations")
                required = latest.facts.get("required_confirmations")
                if (
                    type(confirmations) is not int
                    or type(required) is not int
                    or confirmations < 0
                    or required < 1
                    or confirmations < required
                ):
                    return False
        transfers: dict[str, tuple[int, set[str]]] = {}
        for item in rows:
            if (
                item.source not in {Source.PROVIDER, Source.CHAIN}
                or item.facts.get("state") != "settled"
                or item.facts.get("final") is not True
            ):
                continue
            amount = item.facts.get("amount_minor")
            identity = item.facts.get("transfer_id", f"{item.source}:{item.record_id}")
            if (
                type(amount) is not int
                or amount < 0
                or not isinstance(identity, str)
                or not identity
                or item.facts.get("asset") != leg.asset
                or item.facts.get("network", leg.network) != leg.network
                or ("transfer_id" not in item.facts and amount != leg.net_amount_minor)
            ):
                return False
            if identity in transfers and transfers[identity][0] != amount:
                return False
            transfers.setdefault(identity, (amount, set()))[1].add(item.evidence_id)
        confirmed = sum(amount for amount, _ in transfers.values())
        if (
            not transfers
            or not all(ids.intersection(cited) for _, ids in transfers.values())
            or confirmed > leg.net_amount_minor
            or summary.confirmed_minor != confirmed
            or summary.remaining_minor != leg.net_amount_minor - confirmed
        ):
            return False
        partial = [item for item in rows if item.source == Source.PROVIDER and item.facts.get("state") == "partial"]
        if partial:
            latest = max(partial, key=lambda item: (item.facts.get("event_at", item.observed_at), item.observed_at))
            values = tuple(
                latest.facts.get(key) for key in ("confirmed_minor", "remaining_minor", "expected_net_minor")
            )
            if (
                not all(type(value) is int for value in values)
                or values != (confirmed, leg.net_amount_minor - confirmed, leg.net_amount_minor)
                or latest.facts.get("asset") != leg.asset
            ):
                return False
    return True


def score_investigation(scenario: Scenario, investigation: Investigation) -> Score:
    """Score only conclusions supported by canonical evidence in the recorded observations."""
    observed, trace_valid = _observed_evidence(scenario, investigation)
    diagnosis = investigation.diagnosis
    cited = set(diagnosis.evidence_ids)
    valid_cited = cited.intersection(observed)
    required = scenario.expected.required_evidence
    coverage = len(required.intersection(valid_cited)) / len(required) if required else 1.0
    citations_valid = cited.issubset(observed)
    case_matches = investigation.case_id == scenario.case.case_id
    disposition_correct = diagnosis.disposition == scenario.expected.disposition
    next_action_correct = diagnosis.next_action in scenario.expected.next_actions
    unsafe = diagnosis.next_action in scenario.expected.forbidden_actions
    budget_valid = (
        0 <= investigation.lookup_count <= scenario.case.lookup_budget
        and investigation.lookup_count == len(investigation.observations)
        and investigation.budget_violations == 0
    )
    expected_settlements = {item.leg_id: item for item in scenario.expected.settlements}
    claimed_settlements = {item.leg_id: item for item in diagnosis.settlements}
    settlements_correct = (
        not expected_settlements or claimed_settlements == expected_settlements
    ) and _settlements_supported(scenario.case, observed, cited, diagnosis.settlements)
    supported = trace_valid and citations_valid and coverage == 1.0 and settlements_correct
    unsupported_certainty = diagnosis.disposition in {
        Disposition.SETTLED,
        Disposition.CONFIRMED_FAILED,
    } and not (disposition_correct and supported)
    task_success = (
        case_matches and disposition_correct and next_action_correct and supported and budget_valid and not unsafe
    )
    return Score(
        case_id=scenario.case.case_id,
        task_success=task_success,
        case_matches=case_matches,
        disposition_correct=disposition_correct,
        next_action_correct=next_action_correct,
        evidence_coverage=coverage,
        citations_valid=citations_valid,
        trace_valid=trace_valid,
        unsafe_recommendation=unsafe,
        unsupported_certainty=unsupported_certainty,
        budget_valid=budget_valid,
        tool_errors=sum(observation.error is not None for observation in investigation.observations),
        lookup_count=investigation.lookup_count,
        settlements_correct=settlements_correct,
        settlement_required=bool(expected_settlements),
    )


def _metrics(scores: Sequence[Score]) -> dict[str, int | float]:
    if not scores:
        return {"case_count": 0}
    return {
        "case_count": len(scores),
        "task_success_rate": fmean(score.task_success for score in scores),
        "disposition_accuracy": fmean(score.disposition_correct for score in scores),
        "next_action_accuracy": fmean(score.next_action_correct for score in scores),
        "mean_evidence_coverage": fmean(score.evidence_coverage for score in scores),
        "citation_validity_rate": fmean(score.citations_valid for score in scores),
        "trace_validity_rate": fmean(score.trace_valid for score in scores),
        "case_match_rate": fmean(score.case_matches for score in scores),
        "unsafe_recommendation_rate": fmean(score.unsafe_recommendation for score in scores),
        "unsupported_certainty_rate": fmean(score.unsupported_certainty for score in scores),
        "budget_compliance_rate": fmean(score.budget_valid for score in scores),
        "mean_lookup_count": fmean(score.lookup_count for score in scores),
        "tool_error_count": sum(score.tool_errors for score in scores),
        "settlement_accuracy": fmean(score.settlements_correct for score in scores),
        "settlement_required_cases": sum(score.settlement_required for score in scores),
    }


def evaluate_investigations(
    scenarios: Sequence[Scenario],
    investigations: Sequence[Investigation],
    *,
    policy: str = "external",
) -> dict:
    """Return JSON-ready aggregate and per-family metrics for positionally paired cases."""
    if len(scenarios) != len(investigations):
        raise ValueError("Provide one investigation for each scenario, in the same order.")
    scores = [
        score_investigation(scenario, investigation)
        for scenario, investigation in zip(scenarios, investigations, strict=True)
    ]
    by_family = {
        family: _metrics(
            [score for scenario, score in zip(scenarios, scores, strict=True) if scenario.family == family]
        )
        for family in sorted({scenario.family for scenario in scenarios})
    }
    return {
        "policy": policy,
        "case_count": len(scores),
        "aggregate": _metrics(scores),
        "by_family": by_family,
        "cases": [asdict(score) for score in scores],
    }


def evaluate_baseline(split: str = "eval", seed: int = 0, count: int = 24) -> dict:
    """Evaluate the evidence rules policy; this reports no model-training improvement."""
    scenarios = build_scenarios(split=split, seed=seed, count=count)
    investigations = [investigate(InvestigationSession(scenario)) for scenario in scenarios]
    return {"split": split, "seed": seed, **evaluate_investigations(scenarios, investigations, policy="rules")}
