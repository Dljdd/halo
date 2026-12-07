"""Construct evaluator-owned joint interventions with latent accounting truth."""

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


@dataclass(frozen=True)
class Pair:
    group_id: str
    cases: tuple[Scenario, Scenario]


def _id(rng):
    return f"{rng.getrandbits(128):032x}"


def _build(seed: int, stratum: int, flow: Flow, position: int) -> Pair:
    rng = random.Random(seed)
    legs = tuple(
        Leg(
            _id(rng),
            kind,
            gross := rng.randrange(50000, 900000),
            rng.choice(("USD_STABLE_A", "USD_STABLE_B")),
            rng.choice(("network_a", "network_b")),
            rng.randrange(1, gross // 10),
        )
        for kind in (
            {
                Flow.ONRAMP: ("deposit", "credited_transfer"),
                Flow.OFFRAMP: ("funding_transfer", "payout"),
                Flow.SWAP: ("source_transfer", "destination_transfer"),
            }[flow]
        )
    )
    records = {Source.PROVIDER: _id(rng), Source.CHAIN: _id(rng)}
    cutoff = 1_900_000_000 + rng.randrange(900000)
    rows = []

    def emit(source, index, facts, event=-80, arrival=-60):
        row = Evidence(
            _id(rng),
            source,
            records[source],
            legs[index].leg_id,
            cutoff + arrival,
            {**facts, "event_at": cutoff + event},
        )
        rows.append(row)
        return row

    def movement(source, index, amount):
        row = emit(
            source,
            index,
            {
                "kind": "movement",
                "state": "settled",
                "final": True,
                "transfer_id": _id(rng),
                "amount_minor": amount,
                "asset": legs[index].asset,
                "network": legs[index].network,
                **(
                    {"canonical": True, "confirmations": 8, "required_confirmations": 5}
                    if source == Source.CHAIN
                    else {}
                ),
            },
        )
        return row

    normal = []
    for index, leg in enumerate(legs):
        net = leg.amount_minor - leg.fee_minor
        amounts = (net // 7, net // 3, net - net // 7 - net // 3)
        normal.append([movement(Source.PROVIDER if index == 0 else Source.CHAIN, index, value) for value in amounts])
    affected = position
    changed = None
    other = []
    if stratum == 0:
        selected = normal[affected][-1]
        gap = max(1, selected.facts["amount_minor"] // 4)
        changed = (selected, "amount_minor", selected.facts["amount_minor"] - gap, selected.facts["amount_minor"])
    elif stratum == 1:
        selected = normal[affected][-1]
        source = Source.CHAIN if affected == 0 else Source.PROVIDER
        duplicate = emit(
            source,
            affected,
            {
                **selected.facts,
                **(
                    {"canonical": True, "confirmations": 8, "required_confirmations": 5}
                    if source == Source.CHAIN
                    else {}
                ),
            },
            -70,
            -40,
        )
        changed = (duplicate, "transfer_id", selected.facts["transfer_id"], _id(rng))
    elif stratum == 2:
        selected = normal[affected][-1]
        final = emit(Source.PROVIDER, affected, {**selected.facts, "kind": "status_snapshot"}, -30, -20)
        pending = emit(
            Source.PROVIDER,
            affected,
            {**selected.facts, "kind": "status_snapshot", "state": "pending", "final": False},
            -90,
            -5,
        )
        other = [final.evidence_id, pending.evidence_id]
        changed = (pending, "event_at", cutoff - 90, cutoff - 10)
    elif stratum == 3:
        affected = 1
        if position == 1:
            selected = normal[0][-1]
            rows[rows.index(selected)] = replace(
                selected, facts={**selected.facts, "amount_minor": selected.facts["amount_minor"] - 101}
            )
        header = emit(
            Source.CHAIN,
            1,
            {
                "kind": "confirmation_snapshot",
                "state": "pending",
                "final": False,
                "canonical": True,
                "confirmations": 8,
                "required_confirmations": 5,
            },
            -5,
            -2,
        )
        changed = (header, "confirmations", 8, 4) if position == 0 else (header, "canonical", True, False)
        other = [header.evidence_id]
    elif stratum == 4:
        selected = normal[affected][-1]
        changed = (selected, "observed_at", cutoff + 10, cutoff - 1)
    else:
        rows = []
        final = []
        for index in range(2):
            final.append(
                emit(
                    Source.PROVIDER,
                    index,
                    {"kind": "status_snapshot", "state": "rejected", "final": True, "accepted": False},
                    -40,
                    -30,
                )
            )
            emit(Source.CHAIN, index, {"kind": "broadcast_lookup", "state": "not_found", "final": False}, -20, -10)
        newer = emit(
            Source.PROVIDER,
            0,
            {"kind": "status_snapshot", "state": "rejected", "final": True, "accepted": False},
            -10,
            -5,
        )
        other = [final[0].evidence_id, final[1].evidence_id, newer.evidence_id]
        changed = (newer, "final", True, False) if position == 0 else (newer, "state", "rejected", "settled")
    if stratum in (0, 4) or (stratum == 3 and position == 1):
        pending = emit(
            Source.PROVIDER,
            affected if stratum != 3 else 0,
            {"kind": "status_snapshot", "state": "pending", "final": False, "accepted": True},
            -110,
            -100,
        )
        other.append(pending.evidence_id)
    group = _id(rng)
    result = []
    for variant, value in enumerate(changed[2:]):
        store = []
        for row in rows:
            if row.evidence_id == changed[0].evidence_id:
                row = (
                    replace(row, observed_at=value)
                    if changed[1] == "observed_at"
                    else replace(row, facts={**row.facts, changed[1]: value})
                )
            store.append(row)
        invalid = set()
        summaries = []
        if stratum in (1, 2) and variant == 1:
            invalid.add(affected)
        if stratum == 3 and variant == 1:
            invalid.add(1)
        if stratum == 5:
            disposition = Disposition.CONFIRMED_FAILED if variant == 0 else Disposition.UNRESOLVED
            action = NextAction.INVESTIGATE_REJECTION if variant == 0 else NextAction.VERIFY_PROVIDER_HISTORY
        else:
            for index, leg in enumerate(legs):
                if index in invalid:
                    continue
                # Accounting targets come from the latent intervention, independently of replayed evidence.
                total = leg.amount_minor - leg.fee_minor
                if stratum == 0 and index == affected and variant == 0:
                    total -= gap
                if stratum == 3 and position == 1 and index == 0:
                    total -= 101
                if stratum == 4 and index == affected and variant == 0:
                    total -= normal[index][-1].facts["amount_minor"]
                summaries.append(Settlement(leg.leg_id, total, leg.amount_minor - leg.fee_minor - total))
            if invalid:
                disposition = Disposition.UNRESOLVED
                action = {
                    1: NextAction.ESCALATE,
                    2: NextAction.VERIFY_PROVIDER_HISTORY,
                    3: NextAction.VERIFY_CHAIN_FINALITY,
                }[stratum]
            else:
                disposition = (
                    Disposition.IN_FLIGHT if any(row.remaining_minor for row in summaries) else Disposition.SETTLED
                )
                action = (
                    NextAction.MONITOR_DESTINATION
                    if disposition == Disposition.IN_FLIGHT
                    else NextAction.RECONCILE_STATUS
                )
        observed = [row for row in store if row.observed_at <= cutoff]
        counts = {}
        for row in observed:
            if row.facts.get("state") == "settled" and row.facts.get("final") is True and "amount_minor" in row.facts:
                key = (row.leg_id, row.facts["transfer_id"])
                counts.setdefault(key, []).append(row.evidence_id)
        required = {ids[0] for ids in counts.values() if len(ids) == 1}
        required.update(other if stratum != 5 or variant else other[1:])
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
                f"prospective_{stratum}",
                case,
                tuple(store),
                Expected(disposition, frozenset({action}), frozenset(required), settlements=tuple(summaries)),
            )
        )
    return Pair(group, tuple(result))


def build_pairs(seed: int) -> tuple[Pair, ...]:
    rng = random.Random(seed)
    return tuple(
        _build(rng.getrandbits(64), stratum, flow, position)
        for stratum in range(6)
        for flow in Flow
        for position in range(2)
    )
