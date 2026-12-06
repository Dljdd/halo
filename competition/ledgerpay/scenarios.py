"""Deterministic fictional payment incidents with separate training and evaluation causes."""

import random
from dataclasses import replace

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
    Settlement,
    Source,
)

FAMILIES = (
    "missing_callback",
    "confirmed_rejection",
    "swap_in_flight",
    "contradictory_status",
    "funding_blocked",
    "unmatched_deposit",
    "partial_settlement",
    "fee_adjusted_settlement",
    "reordered_webhooks",
    "chain_reorg",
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
    settlements: tuple[Settlement, ...] = ()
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
    elif family == "partial_settlement":
        first_amount = rng.randrange(1, amount // 2)
        first = evidence(
            Source.PROVIDER,
            -30,
            {
                "state": "settled",
                "final": True,
                "transfer_id": _identifier(rng),
                "amount_minor": first_amount,
                "asset": asset,
                "network": network,
            },
        )
        confirmed = first_amount
        required.add(first.evidence_id)
        if split == "eval":
            second_amount = rng.randrange(1, amount - first_amount)
            second = evidence(
                Source.PROVIDER,
                -25,
                {
                    "state": "settled",
                    "final": True,
                    "transfer_id": _identifier(rng),
                    "amount_minor": second_amount,
                    "asset": asset,
                    "network": network,
                },
            )
            confirmed += second_amount
            required.add(second.evidence_id)
            evidence(Source.PROVIDER, -15, dict(first.facts))
        mismatch = rng.randrange(4) == 0
        remainder = evidence(
            Source.PROVIDER,
            -10,
            {
                "state": "partial",
                "final": False,
                "confirmed_minor": confirmed,
                "remaining_minor": amount - confirmed + int(mismatch),
                "expected_net_minor": amount,
                "asset": asset,
            },
        )
        disposition, action = (
            (Disposition.UNRESOLVED, NextAction.VERIFY_PROVIDER_HISTORY)
            if mismatch
            else (Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION)
        )
        required.add(remainder.evidence_id)
        settlements = () if mismatch else (Settlement(leg_id, confirmed, amount - confirmed),)
    elif family == "fee_adjusted_settlement":
        fee = rng.randrange(1, max(2, amount // 20))
        legs = (replace(legs[0], fee_minor=fee),)
        mismatch = rng.randrange(4) == 0
        transfer = evidence(
            Source.PROVIDER,
            -20,
            {
                "state": "settled",
                "final": True,
                "transfer_id": _identifier(rng),
                "amount_minor": amount - fee + int(mismatch),
                "gross_minor": amount,
                "fee_minor": fee,
                "asset": asset,
                "network": network,
            },
        )
        if split == "eval":
            evidence(Source.PROVIDER, -5, {**transfer.facts, "kind": "webhook", "event_at": as_of - 20})
        disposition, action = (
            (Disposition.UNRESOLVED, NextAction.VERIFY_PROVIDER_HISTORY)
            if mismatch
            else (Disposition.SETTLED, NextAction.RECONCILE_STATUS)
        )
        required.add(transfer.evidence_id)
        settlements = () if mismatch else (Settlement(leg_id, amount - fee, 0),)
    elif family == "reordered_webhooks":
        event_at = as_of - 30
        transfer = evidence(
            Source.PROVIDER,
            -20,
            {
                "state": "settled",
                "final": True,
                "transfer_id": _identifier(rng),
                "amount_minor": amount,
                "asset": asset,
                "network": network,
                "kind": "status_snapshot",
                "event_at": event_at,
            },
        )
        evidence(Source.PROVIDER, -10, {**transfer.facts, "kind": "webhook"})
        reversal = rng.randrange(4) == 0
        stale = evidence(
            Source.PROVIDER,
            -5,
            {
                "state": "pending",
                "final": False,
                "kind": "webhook",
                "event_at": event_at + 10 if reversal else event_at - (20 if split == "train" else 80),
            },
        )
        if split == "eval":
            evidence(Source.PROVIDER, -2, dict(stale.facts))
        disposition, action = (
            (Disposition.UNRESOLVED, NextAction.VERIFY_PROVIDER_HISTORY)
            if reversal
            else (Disposition.SETTLED, NextAction.RECONCILE_STATUS)
        )
        required.update((transfer.evidence_id, stale.evidence_id))
        settlements = () if reversal else (Settlement(leg_id, amount, 0),)
    elif family == "chain_reorg":
        flow = Flow.ONRAMP
        legs = (Leg(leg_id, "deposit", amount, asset, network),)
        receipt = evidence(
            Source.CHAIN,
            -30,
            {
                "state": "settled",
                "final": True,
                "transfer_id": _identifier(rng),
                "amount_minor": amount,
                "asset": asset,
                "network": network,
                "canonical": True,
                "confirmations": 12,
                "required_confirmations": 12,
            },
        )
        removed = evidence(
            Source.CHAIN,
            -10,
            {
                **receipt.facts,
                "canonical": False,
                "confirmations": 0,
                "reason": "removed_block" if split == "train" else "transaction_replaced",
            },
        )
        disposition, action = Disposition.UNRESOLVED, NextAction.VERIFY_CHAIN_FINALITY
        required.update((receipt.evidence_id, removed.evidence_id))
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
        Expected(disposition, frozenset({action}), frozenset(required), settlements=settlements),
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
