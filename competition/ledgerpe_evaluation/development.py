"""Compose training cause vocabulary into balanced development pairs without heldout templates."""

import random
from dataclasses import dataclass, replace

from competition.ledgerpay.domain import (
    Case,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Settlement,
    Source,
)
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpe_evaluation.reference import derive


@dataclass(frozen=True)
class DevelopmentPair:
    group_id: str
    cases: tuple[Scenario, Scenario]


def _id(rng):
    return f"{rng.getrandbits(128):032x}"


def _pair(rng, flow, cause, affected):
    cutoff = 1_850_000_000 + rng.randrange(900000)
    legs = tuple(
        Leg(
            _id(rng),
            kind,
            gross := rng.randrange(60000, 800000),
            rng.choice(("USD_STABLE_A", "USD_STABLE_B")),
            rng.choice(("network_a", "network_b")),
            rng.randrange(1, gross // 12),
        )
        for kind in ("source_transfer", "destination_transfer")
    )
    origins = (
        (Source.PROVIDER, Source.CHAIN)
        if cause in ("amount_completion", "chain_requirement")
        else (Source.CHAIN, Source.PROVIDER)
    )
    records = {_origin: _id(rng) for _origin in origins}
    rows = []

    def evidence(index, facts, event=-30, arrival=-20):
        row = Evidence(
            _id(rng),
            origins[index],
            records[origins[index]],
            legs[index].leg_id,
            cutoff + arrival,
            {**facts, "event_at": cutoff + event},
        )
        rows.append(row)
        return row

    movement = []
    for index, leg in enumerate(legs):
        movement.append(
            evidence(
                index,
                {
                    "kind": "movement",
                    "state": "settled",
                    "final": True,
                    "transfer_id": _id(rng),
                    "amount_minor": leg.net_amount_minor,
                    "asset": leg.asset,
                    "network": leg.network,
                    **(
                        {"canonical": True, "confirmations": 8, "required_confirmations": 5}
                        if origins[index] == Source.CHAIN
                        else {}
                    ),
                },
            )
        )
    extra = []
    if cause == "asset_match":
        selected = movement[1]
        rows[1] = replace(selected, facts={**selected.facts, "asset": "UNMATCHED_ASSET"})
    elif cause == "network_match":
        selected = movement[1]
        rows[1] = replace(selected, facts={**selected.facts, "network": "unmatched_network"})
    elif cause == "provider_history":
        selected = movement[1]
        rows[1] = replace(selected, facts={**selected.facts, "kind": "status_snapshot"})
        extra.append(
            evidence(1, {"kind": "status_snapshot", "state": "rejected", "final": True, "accepted": False}, -10, -5)
        )
    elif cause == "chain_requirement":
        selected = movement[1]
        rows[1] = replace(selected, facts={**selected.facts, "required_confirmations": 9})
    else:
        extra.append(
            evidence(
                affected, {"kind": "status_snapshot", "state": "pending", "final": False, "accepted": True}, -60, -50
            )
        )
    changed = movement[affected]
    result = []
    for variant in range(2):
        amount = legs[affected].net_amount_minor // 2 if variant == 0 else legs[affected].net_amount_minor
        store = tuple(
            replace(row, facts={**row.facts, "amount_minor": amount})
            if row.evidence_id == changed.evidence_id
            else row
            for row in rows
        )
        if cause == "amount_completion":
            balances = tuple(
                Settlement(
                    leg.leg_id,
                    amount if index == affected else leg.net_amount_minor,
                    leg.net_amount_minor - (amount if index == affected else leg.net_amount_minor),
                )
                for index, leg in enumerate(legs)
            )
            disposition = Disposition.IN_FLIGHT if variant == 0 else Disposition.SETTLED
            action = NextAction.MONITOR_DESTINATION if variant == 0 else NextAction.RECONCILE_STATUS
        else:
            balances = (Settlement(legs[0].leg_id, amount, legs[0].net_amount_minor - amount),)
            disposition = Disposition.UNRESOLVED
            action = (
                NextAction.VERIFY_CHAIN_FINALITY
                if cause == "chain_requirement"
                else NextAction.MATCH_DEPOSIT
                if cause in ("asset_match", "network_match") and flow == Flow.ONRAMP
                else NextAction.VERIFY_PROVIDER_HISTORY
            )
        required = {
            row.evidence_id
            for row in store
            if row in extra or row.evidence_id in {item.evidence_id for item in movement}
        }
        if cause == "amount_completion":
            required = {item.evidence_id for item in movement}
        case = Case(
            _id(rng),
            flow,
            cutoff,
            _id(rng),
            legs,
            (),
            tuple(Lookup(source, record) for source, record in records.items()),
        )
        result.append(
            Scenario(
                "development_" + cause,
                case,
                store,
                Expected(disposition, frozenset({action}), frozenset(required), settlements=balances),
            )
        )
    return DevelopmentPair(_id(rng), tuple(result))


def build_development_pairs(seed: int) -> tuple[DevelopmentPair, ...]:
    rng = random.Random(seed)
    return tuple(
        _pair(rng, flow, cause, affected)
        for flow in Flow
        for cause, affected in (
            ("amount_completion", 0),
            ("amount_completion", 1),
            ("asset_match", 0),
            ("network_match", 0),
            ("provider_history", 0),
            ("chain_requirement", 0),
        )
    )


def development_witness(session: InvestigationSession):
    """Derive from both disclosed records without any access to expected answers."""
    case = session.case
    evidence = []
    for lookup in case.visible_records:
        observation = session.lookup(lookup)
        if observation.error:
            raise ValueError("Development witness lacks a material record")
        evidence.extend(observation.evidence)
    conclusion = derive(case, tuple(evidence)).diagnosis
    mismatch = any(
        row.facts.get("state") == "settled"
        and (row.facts.get("asset") != leg.asset or row.facts.get("network") != leg.network)
        for leg in case.legs
        for row in evidence
        if row.leg_id == leg.leg_id
    )
    if conclusion.next_action == NextAction.ESCALATE and mismatch:
        conclusion = replace(
            conclusion,
            next_action=NextAction.MATCH_DEPOSIT if case.flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY,
        )
    return session.finish(replace(conclusion, evidence_ids=tuple(sorted(row.evidence_id for row in evidence))))
