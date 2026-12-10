"""Unused observed-only arithmetic features; no diagnosis or model-output repair."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, fields, replace

from .baseline import _chain_problem, _history_conflict, _settlement_amounts
from .domain import Case, Evidence, Leg, Lookup, Observation, Source


@dataclass(frozen=True)
class ArithmeticIssue:
    code: str
    evidence_ids: tuple[str, ...]
    blocking: bool = True


@dataclass(frozen=True)
class FinalTransfer:
    transfer_id: str
    amount_minor: int
    evidence_ids: tuple[str, ...]
    records: tuple[Lookup, ...]


@dataclass(frozen=True)
class LegArithmetic:
    leg_id: str
    gross_minor: int
    fee_minor: int
    net_minor: int
    transfers: tuple[FinalTransfer, ...]
    observed_unique_sum_minor: int | None
    confirmed_minor: int | None
    remaining_minor: int | None
    evidence_ids: tuple[str, ...]
    issues: tuple[ArithmeticIssue, ...]


@dataclass(frozen=True)
class ObservedArithmetic:
    case: Case
    raw_records: tuple[Evidence, ...]
    observations: tuple[Observation, ...]
    legs: tuple[LegArithmetic, ...]
    issues: tuple[ArithmeticIssue, ...]


def _leg_arithmetic(
    case: Case, leg: Leg, rows: tuple[Evidence, ...], issues: list[ArithmeticIssue]
) -> tuple[LegArithmetic, tuple[Evidence, ...]]:
    scoped = replace(case, legs=(leg,))
    references = tuple(item.evidence_id for item in rows)
    if _history_conflict(rows):
        issues.append(ArithmeticIssue("provider_history_conflict", references))
    if _chain_problem(rows):
        issues.append(ArithmeticIssue("chain_finality_unverified", references))
    groups: dict[str, list[Evidence]] = {}
    for item in rows:
        if item.source not in {Source.PROVIDER, Source.CHAIN}:
            continue
        if item.facts.get("state") != "settled" or item.facts.get("final") is not True:
            issues.append(ArithmeticIssue("non_final_records_ignored", (item.evidence_id,), False))
            continue
        _, _, valid = _settlement_amounts(scoped, (item,))
        if not valid:
            issues.append(ArithmeticIssue("final_transfer_fields_invalid", (item.evidence_id,)))
            amount = item.facts.get("amount_minor")
            if (
                type(amount) is int
                and amount > leg.net_amount_minor
                and item.facts.get("asset") == leg.asset
                and item.facts.get("network", leg.network) == leg.network
            ):
                issues.append(ArithmeticIssue("overpayment", (item.evidence_id,)))
            continue
        identity = item.facts.get("transfer_id") or f"{item.source}:{item.record_id}"
        groups.setdefault(identity, []).append(item)
    transfers = []
    for identity, proofs in groups.items():
        if len({item.facts["amount_minor"] for item in proofs}) != 1:
            issues.append(ArithmeticIssue("conflicting_transfer_amounts", tuple(item.evidence_id for item in proofs)))
            continue
        transfers.append(
            FinalTransfer(
                identity,
                proofs[0].facts["amount_minor"],
                tuple(item.evidence_id for item in proofs),
                tuple(dict.fromkeys(Lookup(item.source, item.record_id) for item in proofs)),
            )
        )
    proofs = tuple(item for group in groups.values() for item in group)
    if any(issue.code in {"provider_history_conflict", "chain_finality_unverified"} for issue in issues):
        transfers = []
        proofs = ()
    total = sum(item.amount_minor for item in transfers) if transfers else None
    if total is not None and total > leg.net_amount_minor:
        issues.append(ArithmeticIssue("overpayment", references))
    balances, _, valid = _settlement_amounts(scoped, rows)
    if not valid:
        issues.append(ArithmeticIssue("amounts_do_not_reconcile", references))
    if not transfers:
        issues.append(ArithmeticIssue("no_final_transfer_proof", references, False))
    if any(issue.blocking for issue in issues):
        total = None
    balance = balances[0] if balances and not any(issue.blocking for issue in issues) else None
    result = LegArithmetic(
        leg.leg_id,
        leg.amount_minor,
        leg.fee_minor,
        leg.net_amount_minor,
        tuple(transfers),
        total,
        balance.confirmed_minor if balance else None,
        balance.remaining_minor if balance else None,
        references,
        tuple(issues),
    )
    return result, proofs


def _block_shared_movements(case: Case, results: tuple[tuple[LegArithmetic, tuple[Evidence, ...]], ...]):
    """Block cross-leg reuse of explicit movements; this contract defines no allocation proof."""
    movements = {}
    for leg, (_, proofs) in zip(case.legs, results, strict=True):
        for item in proofs:
            identity = item.facts.get("transfer_id")
            if isinstance(identity, str) and identity:
                key = (leg.network, leg.asset, identity)
                movements.setdefault(key, {}).setdefault(leg.leg_id, set()).add(item.evidence_id)
    shared = [legs for _, legs in sorted(movements.items()) if len(legs) > 1]
    output = []
    for result, _ in results:
        issues = tuple(
            ArithmeticIssue("movement_shared_across_legs", tuple(sorted(set().union(*legs.values()))))
            for legs in shared
            if result.leg_id in legs
        )
        output.append(
            replace(
                result,
                observed_unique_sum_minor=None,
                confirmed_minor=None,
                remaining_minor=None,
                issues=result.issues + issues,
            )
            if issues
            else result
        )
    return tuple(output)


def _same_evidence(left: Evidence, right: Evidence) -> bool:
    """Match complete record values without treating bool/int scalar substitutions as equal."""
    return (
        left == right
        and all(type(getattr(left, field.name)) is type(getattr(right, field.name)) for field in fields(Evidence))
        and (
            not isinstance(left.facts, dict)
            or all(type(value) is type(right.facts[key]) for key, value in left.facts.items())
        )
    )


def observed_arithmetic(
    case: Case, evidence: Sequence[Evidence] = (), observations: Sequence[Observation] = ()
) -> ObservedArithmetic:
    """Use exact initial and authorized disclosed records; unknown/conflicting balances stay None."""
    if (
        not isinstance(case, Case)
        or type(case.as_of) is not int
        or len({leg.leg_id for leg in case.legs}) != len(case.legs)
    ):
        raise ValueError("Arithmetic features require a Case with unique leg IDs and an integer cutoff")
    case, evidence, observations = deepcopy((case, tuple(evidence), tuple(observations)))
    if any(not isinstance(item, Observation) for item in observations):
        raise ValueError("Observations must be disclosed Observation records")
    raw = case.initial_evidence + evidence + tuple(item for obs in observations for item in obs.evidence)
    if any(
        not isinstance(item, Evidence)
        or not isinstance(item.source, Source)
        or any(not isinstance(value, str) or not value for value in (item.evidence_id, item.record_id, item.leg_id))
        for item in raw
    ):
        raise ValueError("Evidence requires typed sources and nonempty string record, evidence and leg IDs")
    issues = []
    per_leg = {leg.leg_id: [] for leg in case.legs}
    allowed = set(case.visible_records)
    eligible = list(case.initial_evidence + evidence)
    for observation in observations:
        if observation.error is not None or observation.lookup not in allowed:
            issues.append(
                ArithmeticIssue(
                    "observation_error_or_undisclosed_lookup", tuple(item.evidence_id for item in observation.evidence)
                )
            )
            continue
        for item in observation.evidence:
            if Lookup(item.source, item.record_id) != observation.lookup:
                issues.append(ArithmeticIssue("observation_record_mismatch", (item.evidence_id,)))
            else:
                eligible.append(item)
    unique = {}
    conflicts = set()
    for item in eligible:
        if item.evidence_id in unique and not _same_evidence(unique[item.evidence_id], item):
            conflicts.add(item.evidence_id)
        unique.setdefault(item.evidence_id, item)
    rows = {leg.leg_id: [] for leg in case.legs}
    for item in eligible:
        if item.evidence_id in conflicts:
            issue = ArithmeticIssue("evidence_identity_conflict", (item.evidence_id,))
            per_leg.get(item.leg_id, issues).append(issue)
    for item in unique.values():
        if item.evidence_id in conflicts:
            continue
        target = per_leg.get(item.leg_id, issues)
        if (
            item.leg_id not in rows
            or type(item.observed_at) is not int
            or item.observed_at > case.as_of
            or (
                Lookup(item.source, item.record_id) not in allowed
                and not any(_same_evidence(item, initial) for initial in case.initial_evidence)
            )
        ):
            target.append(ArithmeticIssue("outside_case_scope", (item.evidence_id,)))
            continue
        if (
            not isinstance(item.facts, dict)
            or any(
                not isinstance(key, str) or type(value) not in (str, int, bool) for key, value in item.facts.items()
            )
            or ("event_at" in item.facts and type(item.facts["event_at"]) is not int)
        ):
            target.append(ArithmeticIssue("invalid_record_fields", (item.evidence_id,)))
            continue
        rows[item.leg_id].append(item)
    results = tuple(_leg_arithmetic(case, leg, tuple(rows[leg.leg_id]), per_leg[leg.leg_id]) for leg in case.legs)
    return ObservedArithmetic(case, raw, observations, _block_shared_movements(case, results), tuple(issues))
