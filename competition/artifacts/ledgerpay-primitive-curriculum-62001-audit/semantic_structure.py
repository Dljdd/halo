"""Supplement the frozen structural signature with symmetric removal of noncausal presentation details."""

from collections import defaultdict
from copy import deepcopy

from competition.ledgerpay.compositional_freeze import causal_signature


def signature(row):
    """Retain per-record event/arrival order, money predicates, transfer identities and attribution.

    Remove only nonauthoritative pending-order notices, the movement marker, and chronology
    between independent record groups. This coarsening can conservatively reject distinct cases;
    it does not prove arbitrary semantic independence or change the task's scoring semantics.
    """
    normalized = deepcopy(row)
    case = normalized["case"]
    legs, cutoff = {leg["leg_id"] for leg in case["legs"]}, case["as_of"]
    evidence = {}
    for item in (*case["initial_evidence"], *normalized.get("evidence_store", ())):
        if item["observed_at"] > cutoff or item["leg_id"] not in legs:
            continue
        facts = item["facts"]
        if (
            item["source"] == "internal"
            and facts.get("order_status") == "pending"
            and set(facts) <= {"order_status", "reason"}
        ):
            continue
        evidence[item["evidence_id"]] = item
    case["initial_evidence"] = []
    normalized["evidence_store"] = list(evidence.values())
    groups = defaultdict(list)
    for item in evidence.values():
        groups[(item["leg_id"], item["source"], item["record_id"])].append(item)
    for group in groups.values():
        arrivals = sorted({item["observed_at"] for item in group})
        events = sorted({item["facts"].get("event_at", item["observed_at"]) for item in group})
        has_event_time = any("event_at" in item["facts"] for item in group)
        for item in group:
            event, arrival = item["facts"].get("event_at", item["observed_at"]), item["observed_at"]
            item["observed_at"] = arrivals.index(arrival)
            if has_event_time:
                item["facts"]["event_at"] = events.index(event)
            if item["facts"].get("kind") == "movement":
                del item["facts"]["kind"]
    case["as_of"] = 1_000_000
    return causal_signature(normalized)
