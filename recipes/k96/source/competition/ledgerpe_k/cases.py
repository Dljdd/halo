"""Independent latent training worlds with bounded disclosed evidence."""

import hashlib
import random
from itertools import count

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

MODES = ("full", "partial", "rejection", "gas", "unmatched", "unknown", "chain_blocked", "history_blocked")


def build_world(seed: int, index: int, flow: Flow, mode: str, leg_count: int, *,
                network_partition: tuple[int, ...], counter_namespace: str) -> Scenario:
    """Build fresh TRAIN evidence and its latent answer without a policy or grader."""
    if (
        type(seed) is not int
        or type(index) is not int
        or index < 0
        or type(flow) is not Flow
        or mode not in MODES
        or type(leg_count) is not int
        or not 1 <= leg_count <= 4
        or type(network_partition) is not tuple
        or len(network_partition) != leg_count
        or any(type(value) is not int or value not in (0, 1) for value in network_partition)
        or network_partition[0] != 0
        or type(counter_namespace) is not str
        or counter_namespace not in ('ledgerpe-K-TRAIN', 'ledgerpe-K-internal-CE')
    ):
        raise ValueError("A K world requires an explicit split counter, supported mode and one to four legs in one/two networks")
    namespace = f"{counter_namespace}:{seed}:{index}"
    rng = random.Random(namespace)
    sequence = count()

    def identifier():
        return "x" + hashlib.sha256(f"{namespace}:{next(sequence)}".encode()).hexdigest()[:31]

    as_of = 2_100_000_000 + rng.randrange(1_000_000)
    case_id, order_id = identifier(), identifier()
    second_source = Source.WALLET if mode in {"gas", "unmatched"} else Source.CHAIN
    provider = Lookup(Source.PROVIDER, identifier())
    secondary = Lookup(second_source, identifier())
    affected = rng.randrange(leg_count)
    network_pool = tuple("network_" + identifier() for _ in range(max(network_partition) + 1))
    legs, evidence, balances = [], [], []
    required = set()

    def emit(reference, leg, facts, *, event_age=40, observed_age=20):
        row = Evidence(
            identifier(),
            reference.source,
            reference.record_id,
            leg.leg_id,
            as_of - observed_age,
            {"event_at": as_of - event_age, **facts},
        )
        evidence.append(row)
        return row.evidence_id

    for position in range(leg_count):
        first_amount = rng.randrange(1001, 180_000)
        second_amount = rng.randrange(1001, 180_000)
        remainder = rng.randrange(101, 30_000) if mode == "partial" and position == affected else 0
        fee = rng.randrange(1, 2000)
        kind = {
            Flow.ONRAMP: "deposit" if position == 0 else "destination_transfer",
            Flow.OFFRAMP: "source_transfer" if position == 0 else "payout",
            Flow.SWAP: "source_transfer" if position == 0 else "destination_transfer",
        }[flow]
        leg = Leg(
            identifier(),
            kind,
            first_amount + second_amount + remainder + fee,
            f"UNIT_{rng.randrange(3)}",
            network_pool[network_partition[position]],
            fee,
        )
        legs.append(leg)
        if mode in {"full", "partial", "chain_blocked", "history_blocked"}:
            for reference, amount, age in ((provider, first_amount, 90), (secondary, second_amount, 80)):
                facts = {
                    "kind": "movement",
                    "state": "settled",
                    "final": True,
                    "amount_minor": amount,
                    "transfer_id": identifier(),
                    "asset": leg.asset,
                    "network": leg.network,
                }
                if reference.source == Source.CHAIN:
                    facts.update(canonical=True, confirmations=13, required_confirmations=6)
                required.add(emit(reference, leg, facts, event_age=age, observed_age=age - 25))
            blocked = position == affected and mode in {"chain_blocked", "history_blocked"}
            if not blocked:
                balances.append(Settlement(leg.leg_id, first_amount + second_amount, remainder))
            elif mode == "chain_blocked":
                required.add(
                    emit(
                        secondary,
                        leg,
                        {
                            "kind": "confirmation_snapshot",
                            "state": "pending",
                            "final": False,
                            "canonical": False,
                            "confirmations": 1,
                            "required_confirmations": 6,
                        },
                        event_age=5,
                        observed_age=1,
                    )
                )
            else:
                required.add(
                    emit(
                        provider,
                        leg,
                        {"kind": "status_snapshot", "state": "rejected", "accepted": False, "final": True},
                        event_age=5,
                        observed_age=1,
                    )
                )
        elif mode == "rejection":
            required.add(emit(provider, leg, {"state": "rejected", "accepted": False, "final": True}))
            emit(secondary, leg, {"state": "not_found", "final": False})
        elif mode == "gas":
            required.add(emit(provider, leg, {"state": "not_submitted", "accepted": False, "final": False}))
            gas_required = rng.randrange(10, 50)
            required.add(
                emit(
                    secondary,
                    leg,
                    {
                        "principal_available_minor": leg.amount_minor + rng.randrange(0, 500),
                        "gas_balance_minor": rng.randrange(gas_required),
                        "gas_required_minor": gas_required,
                    },
                )
            )
        elif mode == "unmatched":
            required.add(emit(provider, leg, {"state": "credit_not_found", "final": False}))
            required.add(
                emit(
                    secondary,
                    leg,
                    {
                        "unmatched_deposit_minor": leg.net_amount_minor,
                        "internal_credit_minor": 0,
                        "asset": leg.asset,
                        "network": leg.network,
                    },
                )
            )
        else:
            required.add(emit(provider, leg, {"state": "unknown", "final": False}))
            required.add(emit(secondary, leg, {"state": "not_found", "final": False}))

    disposition, action = {
        "full": (Disposition.SETTLED, NextAction.RECONCILE_STATUS),
        "partial": (Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION),
        "rejection": (Disposition.CONFIRMED_FAILED, NextAction.INVESTIGATE_REJECTION),
        "gas": (Disposition.IN_FLIGHT, NextAction.FUND_GAS),
        "unmatched": (Disposition.UNRESOLVED, NextAction.MATCH_DEPOSIT),
        "unknown": (Disposition.UNRESOLVED, NextAction.ESCALATE),
        "chain_blocked": (Disposition.UNRESOLVED, NextAction.VERIFY_CHAIN_FINALITY),
        "history_blocked": (Disposition.UNRESOLVED, NextAction.VERIFY_PROVIDER_HISTORY),
    }[mode]
    rng.shuffle(evidence)
    disclosed = [provider, secondary]
    rng.shuffle(disclosed)
    return Scenario(
        "decision_train",
        Case(case_id, flow, as_of, order_id, tuple(legs), (), tuple(disclosed), 2),
        tuple(evidence),
        Expected(disposition, frozenset({action}), frozenset(required), settlements=tuple(balances)),
    )
