"""Conservative, answer-independent signatures of complete observable evidence worlds."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from itertools import permutations

from competition.ledgerpay.domain import Case, Evidence, Flow, Leg, Lookup, Source

MAX_LEGS = 4
MAX_RECORDS = 4
MAX_EVIDENCE = 128
SIGNATURE_VERSION = "ledgerpe-observable-composition-v1"
NUMERIC_FIELDS = frozenset(
    {
        "amount_minor",
        "confirmed_minor",
        "remaining_minor",
        "expected_net_minor",
        "confirmations",
        "required_confirmations",
        "principal_available_minor",
        "gas_balance_minor",
        "gas_required_minor",
        "unmatched_deposit_minor",
        "internal_credit_minor",
    }
)
FACT_FIELDS = NUMERIC_FIELDS | {
    "kind",
    "state",
    "final",
    "accepted",
    "canonical",
    "transfer_id",
    "asset",
    "network",
    "event_at",
    "reason",
}
LEG_KINDS = frozenset({"source_transfer", "destination_transfer", "deposit", "payout"})
STATES = frozenset(
    {
        "settled",
        "partial",
        "pending",
        "rejected",
        "processing",
        "unknown",
        "not_submitted",
        "failed",
        "not_found",
        "credit_not_found",
    }
)


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _facts(item: Evidence, leg: Leg) -> tuple:
    values = []
    for key, value in sorted(item.facts.items()):
        if key == "event_at":
            if type(value) is not int:
                raise ValueError("Composition event_at must be an integer")
            continue
        if key in NUMERIC_FIELDS:
            value = ("numeric_type", type(value).__name__)
        elif key in {"asset", "network"}:
            value = (
                ("matches_leg", value == getattr(leg, key)) if type(value) is str else ("type", type(value).__name__)
            )
        elif key == "transfer_id":
            value = "explicit" if type(value) is str and value else ("invalid_type", type(value).__name__)
        elif key == "kind":
            if value not in {"status_snapshot", "unmatched_deposit"}:
                continue
        elif key == "state" and value not in STATES:
            raise ValueError("Composition state is outside the declared categorical vocabulary")
        elif key == "reason" and value != "preaccept_validation":
            raise ValueError("Composition reason is outside the declared categorical vocabulary")
        values.append((key, value))
    if "network" not in item.facts:
        values.append(("network", ("matches_leg", True)))
    return tuple(sorted(values))


def _world(case: Case, evidence_store: Sequence[Evidence]) -> tuple:
    if (
        not isinstance(case, Case)
        or not isinstance(case.flow, Flow)
        or type(case.as_of) is not int
        or type(case.lookup_budget) is not int
        or not 0 <= case.lookup_budget <= 2
        or not 1 <= len(case.legs) <= MAX_LEGS
        or len(case.visible_records) > MAX_RECORDS
        or len({leg.leg_id for leg in case.legs}) != len(case.legs)
        or len(set(case.visible_records)) != len(case.visible_records)
    ):
        raise ValueError("Composition requires a bounded case with unique legs and disclosed records")
    legs = {leg.leg_id: leg for leg in case.legs}
    if any(leg.kind not in LEG_KINDS for leg in case.legs) or any(
        not isinstance(record, Lookup) or not isinstance(record.source, Source) for record in case.visible_records
    ):
        raise ValueError("Composition leg kind or lookup source differs from the declared vocabulary")
    if not isinstance(evidence_store, Sequence) or len(case.initial_evidence) + len(evidence_store) > MAX_EVIDENCE:
        raise ValueError("Composition exceeds the explicit evidence bound")
    rows = tuple(case.initial_evidence) + tuple(evidence_store)
    records = tuple(record for record in case.visible_records if record.source != Source.INTERNAL)
    retained = []
    for item in rows:
        if not isinstance(item, Evidence) or not isinstance(item.source, Source) or type(item.observed_at) is not int:
            raise ValueError("Composition evidence must have typed sources and integer observation times")
        if (
            item.source == Source.INTERNAL
            or item.leg_id not in legs
            or Lookup(item.source, item.record_id) not in records
            or item.observed_at > case.as_of
        ):
            continue
        if (
            not isinstance(item.facts, dict)
            or not set(item.facts) <= FACT_FIELDS
            or any(type(value) not in (str, int, bool) for value in item.facts.values())
        ):
            raise ValueError("Composition evidence contains undeclared fields or scalar types")
        retained.append(item)
    return records, tuple(retained)


def composition_signature(case: Case, evidence_store: Sequence[Evidence]) -> str:
    """Hash a bounded world; elide absolute numbers/times and ignore trajectory history and answer fields."""
    records, rows = _world(case, evidence_store)
    smallest = None
    for ordered_legs in permutations(case.legs):
        leg_index = {leg.leg_id: index for index, leg in enumerate(ordered_legs)}
        asset_classes, network_classes = {}, {}
        leg_profiles = []
        for leg in ordered_legs:
            asset_classes.setdefault(leg.asset, len(asset_classes))
            network_classes.setdefault(leg.network, len(network_classes))
            leg_profiles.append((leg.kind, asset_classes[leg.asset], network_classes[leg.network]))
        for ordered_records in permutations(records):
            record_index = {record: index for index, record in enumerate(ordered_records)}
            transfers, other = defaultdict(set), set()
            for item in rows:
                record = Lookup(item.source, item.record_id)
                profile = _canonical(
                    (leg_index[item.leg_id], record_index[record], _facts(item, ordered_legs[leg_index[item.leg_id]]))
                )
                identity = item.facts.get("transfer_id")
                if type(identity) is str and identity:
                    transfers[("explicit", identity)].add(profile)
                elif item.facts.get("state") == "settled" and item.facts.get("final") is True:
                    transfers[("fallback", str(item.source), item.record_id)].add(profile)
                else:
                    other.add(profile)
            candidate = _canonical(
                {
                    "version": SIGNATURE_VERSION,
                    "flow": str(case.flow),
                    "lookup_budget": case.lookup_budget,
                    "legs": leg_profiles,
                    "records": [str(record.source) for record in ordered_records],
                    "transfers": sorted((key[0], sorted(values)) for key, values in transfers.items()),
                    "other": sorted(other),
                }
            )
            if smallest is None or candidate < smallest:
                smallest = candidate
    return hashlib.sha256(smallest.encode()).hexdigest()


def verify_composition_disjoint(
    training: Sequence[tuple[Case, Sequence[Evidence]]], evaluation: Sequence[tuple[Case, Sequence[Evidence]]]
) -> dict:
    """Reject complete-world projection overlap; repeated signatures within a partition remain counted."""
    training_signatures = {composition_signature(case, rows) for case, rows in training}
    evaluation_signatures = {composition_signature(case, rows) for case, rows in evaluation}
    if not training_signatures or not evaluation_signatures:
        raise ValueError("Both composition partitions must be nonempty")
    if training_signatures.intersection(evaluation_signatures):
        raise ValueError("Training and evaluation share a complete-world composition signature")
    return {
        "signature_version": SIGNATURE_VERSION,
        "training_cases": len(training),
        "training_unique_signatures": len(training_signatures),
        "evaluation_cases": len(evaluation),
        "evaluation_unique_signatures": len(evaluation_signatures),
        "shared_signatures": 0,
        "semantic_independence_proven": False,
    }
