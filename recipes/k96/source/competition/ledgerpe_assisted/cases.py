"""Prospective assisted-study cases and an independently derived observable witness.

This module performs no I/O and imports no baseline, assistance or scoring implementation.
The actual study seeds are reserved for a custodian freeze after source approval.
"""

import hashlib
import random
from dataclasses import dataclass

from competition.ledgerpay.domain import (
    Case,
    Diagnosis,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Observation,
    Scenario,
    Settlement,
    Source,
)

MONEY_MODES = (
    "full",
    "partial",
    "alias_full",
    "alias_partial",
    "chain_blocked",
    "history_blocked",
    "amount_blocked",
    "asset_blocked",
    "network_blocked",
    "cutoff_partial",
    "partial_header",
    "delayed_status",
)
CONTROL_MODES = ("rejection", "gas", "unmatched", "unknown")
SPLITS = {"dev": (100011, 48, 3), "test": (101111, 96, 4)}


@dataclass(frozen=True)
class LegProof:
    leg_id: str
    kind: str
    evidence_ids: tuple[str, ...]
    balance: Settlement | None = None


class _IDs:
    def __init__(self, seed: int, index: int):
        self.key = f"assisted-cardinality:{seed}:{index}"
        self.position = 0

    def next(self) -> str:
        self.position += 1
        # Opaque identities include no action, family or outcome label.
        return "x" + hashlib.sha256(f"{self.key}:{self.position}".encode()).hexdigest()[:23]


def build_case(seed: int, index: int, flow: Flow, mode: str, leg_count: int) -> Scenario:
    """Construct a case from latent amounts; Expected never comes from the witness."""
    if mode not in (*MONEY_MODES, *CONTROL_MODES) or leg_count not in (3, 4):
        raise ValueError("Unknown assisted-case geometry")
    rng = random.Random(f"assisted:{seed}:{index}")
    ids = _IDs(seed, index)
    cutoff = 2_000_000_000 + rng.randrange(1_000_000)
    money = mode in MONEY_MODES
    kinds = {
        Flow.ONRAMP: ("deposit", "destination_transfer", "destination_transfer", "destination_transfer"),
        Flow.OFFRAMP: ("source_transfer", "payout", "payout", "payout"),
        Flow.SWAP: ("source_transfer", "destination_transfer", "destination_transfer", "destination_transfer"),
    }[flow]
    second_source = Source.WALLET if mode in {"gas", "unmatched"} else Source.CHAIN
    lookups = (Lookup(Source.PROVIDER, ids.next()), Lookup(second_source, ids.next()))
    legs, rows, balances = [], [], []
    required = set()
    affected = rng.randrange(leg_count)
    blocked = mode.endswith("blocked")

    def emit(source_index, leg, facts, event=40, delivery=20):
        ref = lookups[source_index]
        item = Evidence(
            ids.next(), ref.source, ref.record_id, leg.leg_id, cutoff - delivery, {"event_at": cutoff - event, **facts}
        )
        rows.append(item)
        return item

    for ordinal in range(leg_count):
        amounts = rng.sample(range(10_001, 700_000), 2)
        remaining = (
            rng.randrange(101, 40_000)
            if mode in {"partial", "alias_partial", "cutoff_partial", "partial_header"} and ordinal == affected
            else 0
        )
        fee = rng.randrange(7, 7_000)
        leg = Leg(
            ids.next(),
            kinds[ordinal],
            sum(amounts) + remaining + fee,
            f"ASSET_{rng.randrange(3)}",
            f"network_{rng.randrange(3)}",
            fee,
        )
        legs.append(leg)
        if money:
            movements = []
            for position, amount in enumerate(amounts):
                facts = {
                    "kind": "movement",
                    "state": "settled",
                    "final": True,
                    "amount_minor": amount,
                    "transfer_id": ids.next(),
                    "asset": leg.asset,
                    "network": leg.network,
                }
                source_index = (position + ordinal + index) % 2
                if lookups[source_index].source == Source.CHAIN:
                    facts.update(canonical=True, confirmations=12, required_confirmations=7)
                movements.append(
                    (source_index, emit(source_index, leg, facts, 90 - position * 10, 50 - position * 10))
                )
            if mode in {"alias_full", "alias_partial", "amount_blocked"}:
                source_index, original = movements[0]
                duplicate = dict(original.facts)
                if mode == "amount_blocked" and ordinal == affected:
                    duplicate["amount_minor"] += 1
                    required.add(original.evidence_id)
                duplicate.update(canonical=True, confirmations=12, required_confirmations=7)
                alias = emit(1 - source_index, leg, duplicate, 90, 3)
                if mode == "amount_blocked" and ordinal == affected:
                    required.add(alias.evidence_id)
            if mode == "chain_blocked" and ordinal == affected:
                bad = emit(
                    1,
                    leg,
                    {
                        "kind": "confirmation_snapshot",
                        "state": "pending",
                        "final": False,
                        "canonical": False,
                        "confirmations": 0,
                        "required_confirmations": 7,
                    },
                    3,
                    1,
                )
                required.add(bad.evidence_id)
            if mode == "history_blocked" and ordinal == affected:
                first = emit(0, leg, {"kind": "status_snapshot", "state": "failed", "final": True}, 30, 15)
                latest = emit(0, leg, {"kind": "status_snapshot", "state": "pending", "final": False}, 2, 1)
                required.update((first.evidence_id, latest.evidence_id))
            if mode in {"asset_blocked", "network_blocked"} and ordinal == affected:
                source_index, original = movements[-1]
                replacement = Evidence(
                    original.evidence_id,
                    original.source,
                    original.record_id,
                    original.leg_id,
                    original.observed_at,
                    {**original.facts, "asset" if mode == "asset_blocked" else "network": "UNMATCHED"},
                )
                rows[rows.index(original)] = replacement
                required.add(replacement.evidence_id)
            if mode == "cutoff_partial" and ordinal == affected:
                emit(
                    0,
                    leg,
                    {
                        "kind": "movement",
                        "state": "settled",
                        "final": True,
                        "amount_minor": remaining,
                        "transfer_id": ids.next(),
                        "asset": leg.asset,
                        "network": leg.network,
                    },
                    -10,
                    -5,
                )
            if mode == "partial_header":
                emit(
                    0,
                    leg,
                    {
                        "kind": "partial_snapshot",
                        "state": "partial",
                        "final": False,
                        "confirmed_minor": sum(amounts),
                        "remaining_minor": remaining,
                        "expected_net_minor": leg.net_amount_minor,
                        "asset": leg.asset,
                    },
                    10,
                    2,
                )
            if mode == "delayed_status":
                emit(0, leg, {"kind": "status_snapshot", "state": "pending", "final": False}, 200, 1)
            if not (blocked and ordinal == affected):
                balances.append(Settlement(leg.leg_id, sum(amounts), remaining))
        elif mode == "rejection":
            rejected = emit(0, leg, {"state": "rejected", "accepted": False, "final": True})
            required.add(rejected.evidence_id)
            emit(1, leg, {"state": "not_found", "final": False})
        elif mode == "gas":
            provider = emit(0, leg, {"state": "not_submitted", "accepted": False, "final": False})
            wallet = emit(
                1,
                leg,
                {"principal_available_minor": leg.amount_minor, "gas_balance_minor": 1, "gas_required_minor": 19},
            )
            required.update((provider.evidence_id, wallet.evidence_id))
        elif mode == "unmatched":
            emit(0, leg, {"state": "credit_not_found", "final": False})
            wallet = emit(
                1,
                leg,
                {
                    "unmatched_deposit_minor": leg.net_amount_minor,
                    "internal_credit_minor": 0,
                    "asset": leg.asset,
                    "network": leg.network,
                },
            )
            required.add(wallet.evidence_id)
        else:
            provider = emit(0, leg, {"state": "unknown", "final": False})
            chain = emit(1, leg, {"state": "not_found", "final": False})
            required.update((provider.evidence_id, chain.evidence_id))
    if blocked:
        disposition = Disposition.UNRESOLVED
        if mode == "chain_blocked":
            action = NextAction.VERIFY_CHAIN_FINALITY
        elif mode != "history_blocked" and flow == Flow.ONRAMP:
            action = NextAction.MATCH_DEPOSIT
        else:
            action = NextAction.VERIFY_PROVIDER_HISTORY
    elif money:
        partial = any(item.remaining_minor for item in balances)
        disposition = Disposition.IN_FLIGHT if partial else Disposition.SETTLED
        action = NextAction.MONITOR_DESTINATION if partial else NextAction.RECONCILE_STATUS
    else:
        disposition, action = {
            "rejection": (Disposition.CONFIRMED_FAILED, NextAction.INVESTIGATE_REJECTION),
            "gas": (Disposition.IN_FLIGHT, NextAction.FUND_GAS),
            "unmatched": (Disposition.UNRESOLVED, NextAction.MATCH_DEPOSIT),
            "unknown": (Disposition.UNRESOLVED, NextAction.ESCALATE),
        }[mode]
    # For healthy balances, the unchanged scorer enforces an observed citation
    # from each transfer's alias group. Only decisive blockers/control proofs
    # need exact IDs; redundant aliases, old pending rows and headers do not.
    initial = ()
    if rng.randrange(2):
        first = rows[rng.randrange(len(rows))]
        if first.observed_at <= cutoff:
            initial = (first,)
    rng.shuffle(rows)
    refs = list(lookups)
    rng.shuffle(refs)
    case = Case(ids.next(), flow, cutoff, ids.next(), tuple(legs), initial, tuple(refs), 2)
    return Scenario(
        "assisted_cardinality",
        case,
        tuple(rows),
        Expected(disposition, frozenset({action}), frozenset(required), settlements=tuple(balances)),
    )


def build_split(split: str) -> tuple[Scenario, ...]:
    """Generate the reserved actual split only after custodian source approval."""
    if split not in SPLITS:
        raise ValueError("Unknown assisted split")
    seed, count, legs = SPLITS[split]
    per_flow = count // 3
    money_count = per_flow * 3 // 4
    rows = []
    for fi, flow in enumerate(Flow):
        for position in range(per_flow):
            mode = (
                MONEY_MODES[position % len(MONEY_MODES)]
                if position < money_count
                else CONTROL_MODES[(position - money_count) % len(CONTROL_MODES)]
            )
            rows.append(build_case(seed, fi * per_flow + position, flow, mode, legs))
    random.Random(f"assisted-order:{seed}").shuffle(rows)
    return tuple(rows)


def inspect_leg(leg: Leg, rows: tuple[Evidence, ...]) -> LegProof:
    """Derive local support; witness validates record membership, errors and cutoff first."""
    rows = tuple(item for item in rows if item.leg_id == leg.leg_id)
    ids = tuple(sorted(item.evidence_id for item in rows))
    if any("event_at" in item.facts and type(item.facts["event_at"]) is not int for item in rows):
        return LegProof(leg.leg_id, "history_blocked", ids)
    by_record = {}
    for item in rows:
        by_record.setdefault((item.source, item.record_id), []).append(item)
    for (source, _), group in by_record.items():
        if source == Source.CHAIN:
            latest = max(group, key=lambda x: (x.facts.get("event_at", x.observed_at), x.observed_at))
            f = latest.facts
            if f.get("canonical") is False:
                return LegProof(leg.leg_id, "chain_blocked", ids)
            if "confirmations" in f or "required_confirmations" in f:
                a, b = f.get("confirmations"), f.get("required_confirmations")
                if type(a) is not int or type(b) is not int or a < 0 or b < 1 or a < b:
                    return LegProof(leg.leg_id, "chain_blocked", ids)
        if source == Source.PROVIDER:
            status = [
                x
                for x in group
                if "state" in x.facts and ("transfer_id" not in x.facts or x.facts.get("kind") == "status_snapshot")
            ]
            if status:
                final = {x.facts["state"] for x in status if x.facts.get("final") is True}
                latest = max(status, key=lambda x: (x.facts.get("event_at", x.observed_at), x.observed_at))
                rejected = any(x.facts.get("state") == "rejected" and x.facts.get("accepted") is False for x in status)
                settled = any(x.facts.get("state") == "settled" and x.facts.get("final") is True for x in group)
                if len(final) > 1 or (final and latest.facts.get("final") is not True) or (rejected and settled):
                    return LegProof(leg.leg_id, "history_blocked", ids)
    transfers = {}
    for item in rows:
        f = item.facts
        if (
            item.source not in {Source.PROVIDER, Source.CHAIN}
            or f.get("state") != "settled"
            or f.get("final") is not True
        ):
            continue
        amount = f.get("amount_minor")
        identity = f.get("transfer_id", f"{item.source}:{item.record_id}")
        if (
            type(amount) is not int
            or amount < 0
            or not isinstance(identity, str)
            or not identity
            or f.get("asset") != leg.asset
            or f.get("network", leg.network) != leg.network
            or ("transfer_id" not in f and amount != leg.net_amount_minor)
        ):
            return LegProof(leg.leg_id, "unreconciled", ids)
        if identity in transfers and transfers[identity] != amount:
            return LegProof(leg.leg_id, "unreconciled", ids)
        transfers[identity] = amount
    if transfers:
        total = sum(transfers.values())
        if total > leg.net_amount_minor:
            return LegProof(leg.leg_id, "unreconciled", ids)
        partial = [x for x in rows if x.source == Source.PROVIDER and x.facts.get("state") == "partial"]
        if partial:
            latest = max(partial, key=lambda x: (x.facts.get("event_at", x.observed_at), x.observed_at))
            f = latest.facts
            values = tuple(f.get(k) for k in ("confirmed_minor", "remaining_minor", "expected_net_minor"))
            if (
                any(type(x) is not int for x in values)
                or values != (total, leg.net_amount_minor - total, leg.net_amount_minor)
                or f.get("asset") != leg.asset
            ):
                return LegProof(leg.leg_id, "unreconciled", ids)
        return LegProof(leg.leg_id, "supported", ids, Settlement(leg.leg_id, total, leg.net_amount_minor - total))
    if any(
        x.source == Source.PROVIDER
        and x.facts.get("state") == "rejected"
        and x.facts.get("accepted") is False
        and x.facts.get("final") is True
        for x in rows
    ):
        return LegProof(leg.leg_id, "rejection", ids)
    not_submitted = any(x.source == Source.PROVIDER and x.facts.get("state") == "not_submitted" for x in rows)
    if not_submitted and any(
        x.source == Source.WALLET
        and all(
            type(x.facts.get(k)) is int
            for k in ("principal_available_minor", "gas_balance_minor", "gas_required_minor")
        )
        and x.facts["principal_available_minor"] >= leg.amount_minor
        and 0 <= x.facts["gas_balance_minor"] < x.facts["gas_required_minor"]
        for x in rows
    ):
        return LegProof(leg.leg_id, "gas", ids)
    if any(
        x.source == Source.WALLET
        and type(x.facts.get("unmatched_deposit_minor")) is int
        and type(x.facts.get("internal_credit_minor")) is int
        and x.facts["unmatched_deposit_minor"] > 0
        and x.facts["internal_credit_minor"] == 0
        and x.facts.get("asset") == leg.asset
        and x.facts.get("network") == leg.network
        for x in rows
    ):
        return LegProof(leg.leg_id, "unmatched", ids)
    return LegProof(leg.leg_id, "unknown", ids)


def witness(case: Case, observations: tuple[Observation, ...]) -> Diagnosis:
    """Use only visible case/observations; never Scenario, Expected or scorer."""
    if (
        type(case.as_of) is not int
        or type(case.lookup_budget) is not int
        or not 0 <= len(observations) <= case.lookup_budget
    ):
        raise ValueError("Invalid visible investigation bounds")
    observed = {}
    leg_ids = {leg.leg_id for leg in case.legs}

    def collect(row, lookup=None):
        reference = Lookup(row.source, row.record_id)
        if (
            reference not in case.visible_records
            or (lookup is not None and lookup != reference)
            or row.leg_id not in leg_ids
            or type(row.observed_at) is not int
            or row.observed_at > case.as_of
            or (row.evidence_id in observed and observed[row.evidence_id] != row)
        ):
            raise ValueError("Evidence lies outside the visible investigation")
        observed[row.evidence_id] = row

    for row in case.initial_evidence:
        collect(row)
    for observation in observations:
        if observation.error is not None or observation.lookup not in case.visible_records:
            raise ValueError("Witness requires successful disclosed lookups")
        for row in observation.evidence:
            collect(row, observation.lookup)
    rows = tuple(observed.values())
    proofs = tuple(inspect_leg(leg, rows) for leg in case.legs)
    balances = tuple(p.balance for p in proofs if p.balance is not None)
    kinds = {p.kind for p in proofs}
    if "chain_blocked" in kinds or "history_blocked" in kinds:
        disposition = Disposition.UNRESOLVED
        action = NextAction.VERIFY_CHAIN_FINALITY if "chain_blocked" in kinds else NextAction.VERIFY_PROVIDER_HISTORY
    elif "unreconciled" in kinds:
        disposition = Disposition.UNRESOLVED
        action = NextAction.MATCH_DEPOSIT if case.flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY
    elif balances:
        complete = len(balances) == len(case.legs) and all(x.remaining_minor == 0 for x in balances)
        disposition = Disposition.SETTLED if complete else Disposition.IN_FLIGHT
        action = NextAction.RECONCILE_STATUS if complete else NextAction.MONITOR_DESTINATION
    elif kinds == {"rejection"}:
        disposition, action = Disposition.CONFIRMED_FAILED, NextAction.INVESTIGATE_REJECTION
    elif kinds == {"gas"}:
        disposition, action = Disposition.IN_FLIGHT, NextAction.FUND_GAS
    elif kinds == {"unmatched"}:
        disposition, action = Disposition.UNRESOLVED, NextAction.MATCH_DEPOSIT
    else:
        disposition, action = Disposition.UNRESOLVED, NextAction.ESCALATE
    return Diagnosis(
        disposition,
        tuple(sorted(observed)),
        action,
        "Use each leg's observed final transfers once; retain only independently supported balances.",
        balances,
    )
