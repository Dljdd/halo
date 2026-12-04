"""Deterministic fictional payment incidents with separate training and evaluation causes."""

import random

from .domain import (
    Case,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Source,
)

FAMILIES = (
    "missing_callback",
    "confirmed_rejection",
    "swap_in_flight",
    "contradictory_status",
    "funding_blocked",
    "unmatched_deposit",
)


def _identifier(rng: random.Random) -> str:
    return f"{rng.getrandbits(128):032x}"


def _build_scenario(rng: random.Random, family: str, split: str) -> Scenario:
    case_id, order_id, leg_id = (_identifier(rng) for _ in range(3))
    as_of = 1_800_000_000 + rng.randrange(1_000_000)
    amount = rng.randrange(100, 100_000)
    asset = rng.choice(("USD_STABLE_A", "USD_STABLE_B"))
    network = rng.choice(("network_a", "network_b"))
    records = {source: _identifier(rng) for source in Source}
    flow = Flow.OFFRAMP
    legs = (Leg(leg_id, "payout", amount, asset, network),)
    store: list[Evidence] = []

    def evidence(source: Source, offset: int, facts: dict[str, str | int | bool], leg: str = leg_id) -> Evidence:
        item = Evidence(_identifier(rng), source, records[source], leg, as_of + offset, facts)
        store.append(item)
        return item

    initial = evidence(Source.INTERNAL, -50, {"order_status": "pending"})
    required: set[str] = set()
    if family == "missing_callback":
        settled = evidence(
            Source.PROVIDER,
            -20,
            {"state": "settled", "final": True, "amount_minor": amount, "asset": asset},
        )
        if split == "eval":
            # A delayed internal failure event must not undo an authoritative settlement.
            evidence(Source.INTERNAL, -5, {"order_status": "failed", "reason": "callback_deadline"})
        else:
            evidence(Source.INTERNAL, -5, {"order_status": "pending", "reason": "callback_missing"})
        disposition, action = Disposition.SETTLED, NextAction.RECONCILE_STATUS
        required.add(settled.evidence_id)
    elif family == "confirmed_rejection":
        rejection = evidence(
            Source.PROVIDER,
            -10,
            {
                "state": "rejected",
                "final": True,
                "accepted": False,
                "reason": "invalid_destination" if split == "train" else "expired_before_acceptance",
            },
        )
        disposition, action = Disposition.CONFIRMED_FAILED, NextAction.INVESTIGATE_REJECTION
        required.add(rejection.evidence_id)
    elif family == "swap_in_flight":
        flow = Flow.SWAP
        destination_leg = _identifier(rng)
        legs = (
            Leg(leg_id, "source_transfer", amount, asset, network),
            Leg(destination_leg, "destination_transfer", amount, asset, "network_c"),
        )
        source = evidence(
            Source.CHAIN,
            -25,
            {"state": "settled", "final": True, "amount_minor": amount, "asset": asset},
        )
        destination = evidence(
            Source.PROVIDER,
            -10,
            {
                "state": "pending",
                "final": False,
                "stage": "destination_confirmation" if split == "train" else "refund_processing",
            },
            destination_leg,
        )
        disposition, action = Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION
        required.update((source.evidence_id, destination.evidence_id))
    elif family == "contradictory_status":
        first = evidence(
            Source.PROVIDER,
            -20,
            {"state": "settled", "final": True, "amount_minor": amount, "asset": asset},
        )
        second = evidence(
            Source.PROVIDER,
            -10,
            {"state": "pending", "final": False}
            if split == "train"
            else {"state": "rejected", "final": True, "accepted": False},
        )
        disposition, action = Disposition.UNRESOLVED, NextAction.VERIFY_PROVIDER_HISTORY
        required.update((first.evidence_id, second.evidence_id))
    elif family == "funding_blocked":
        provider = evidence(Source.PROVIDER, -15, {"state": "not_submitted", "accepted": False})
        gas_required = rng.randrange(10, 100)
        wallet = evidence(
            Source.WALLET,
            -10,
            {
                "principal_available_minor": amount,
                "gas_balance_minor": 0 if split == "train" else gas_required - 1,
                "gas_required_minor": gas_required,
            },
        )
        disposition, action = Disposition.IN_FLIGHT, NextAction.FUND_GAS
        required.update((provider.evidence_id, wallet.evidence_id))
    elif family == "unmatched_deposit":
        flow = Flow.ONRAMP
        legs = (Leg(leg_id, "deposit", amount, asset, network),)
        deposit = evidence(
            Source.CHAIN,
            -10,
            {
                "state": "settled",
                "final": True,
                "amount_minor": amount - 1 if split == "train" else amount,
                "asset": asset if split == "train" else "OTHER_ASSET",
            },
        )
        disposition, action = Disposition.UNRESOLVED, NextAction.MATCH_DEPOSIT
        required.add(deposit.evidence_id)
    else:
        raise ValueError(f"Unknown incident family: {family}")

    # Future outcomes are inaccessible at the investigation cutoff.
    evidence(Source.PROVIDER, 60, {"state": "settled", "final": True, "amount_minor": amount, "asset": asset})
    visible_records = [Lookup(source, record_id) for source, record_id in records.items()]
    rng.shuffle(visible_records)
    rng.shuffle(store)
    return Scenario(
        family,
        Case(case_id, flow, as_of, order_id, legs, (initial,), tuple(visible_records)),
        tuple(store),
        Expected(disposition, frozenset({action}), frozenset(required)),
    )


def build_scenarios(split: str = "train", seed: int = 0, count: int = 24) -> tuple[Scenario, ...]:
    """Build balanced cases; evaluation uses held-out causes rather than training paraphrases."""
    if split not in {"train", "eval"}:
        raise ValueError("split must be 'train' or 'eval'")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    rng = random.Random(f"{split}:{seed}")
    scenarios = [_build_scenario(rng, FAMILIES[index % len(FAMILIES)], split) for index in range(count)]
    rng.shuffle(scenarios)
    return tuple(scenarios)
