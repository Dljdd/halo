"""Fixed manual public evidence examples; no scenario labels, generator or data files."""

import copy
import json

from competition.ledgerpay.domain import (
    Case,
    Evidence,
    Flow,
    Leg,
    Lookup,
    Observation,
    Source,
)
from competition.ledgerpay.protocol import parse_action
from competition.ledgerpe_executor.acquisition import (
    AcquisitionAttempt,
    AcquisitionSnapshot,
)
from competition.ledgerpe_executor.claims import (
    build_evidence_contract,
    contract_violations,
)


def examples():
    refs = (
        Lookup(Source.PROVIDER, "manual-provider"),
        Lookup(Source.CHAIN, "manual-chain"),
    )
    legs = (
        Leg("manual-a", "destination", 110, "USD", "manual-network", 10),
        Leg("manual-b", "destination", 70, "USD", "manual-network", 10),
    )

    def row(name, leg, facts, source=Source.PROVIDER):
        return Evidence(
            name,
            source,
            refs[0 if source == Source.PROVIDER else 1].record_id,
            leg,
            90,
            facts,
        )

    def transfer(name, leg, amount, movement):
        return row(
            name,
            leg,
            {
                "state": "settled",
                "final": True,
                "amount_minor": amount,
                "asset": "USD",
                "network": "manual-network",
                "transfer_id": movement,
            },
        )

    partial = (
        transfer("manual-proof-a", "manual-a", 40, "manual-movement-a"),
        transfer("manual-proof-b", "manual-b", 60, "manual-movement-b"),
    )
    full = (
        transfer("manual-full-a", "manual-a", 100, "manual-full-movement-a"),
        partial[1],
    )
    unknown = tuple(
        row(
            "manual-pending-" + leg.leg_id,
            leg.leg_id,
            {"state": "pending", "final": False},
        )
        for leg in legs
    )
    failed = tuple(
        row(
            "manual-rejected-" + leg.leg_id,
            leg.leg_id,
            {"state": "rejected", "final": True, "accepted": False},
        )
        for leg in legs
    )
    absent = tuple(
        row(
            "manual-absent-" + leg.leg_id,
            leg.leg_id,
            {"state": "not_found", "final": False},
            Source.CHAIN,
        )
        for leg in legs
    )
    specs = [
        ("partial", legs, partial, absent, "in_flight"),
        ("full", legs, full, absent, "settled"),
        ("unknown", legs, unknown, absent, "unresolved"),
        ("rejected", legs, failed, absent, "confirmed_failed"),
        (
            "gas",
            (Leg("manual-a", "gas", 110, "USD", "manual-network", 10), legs[1]),
            partial,
            absent,
            "unresolved",
        ),
        (
            "conflict",
            legs,
            partial,
            (
                row(
                    "manual-reorg",
                    "manual-a",
                    {"state": "not_found", "canonical": False},
                    Source.CHAIN,
                ),
            ),
            "unresolved",
        ),
    ]
    result = []
    for name, actual_legs, provider, chain, disposition in specs:
        case = Case("manual-" + name, Flow.SWAP, 100, "manual-order", actual_legs, (), refs, 2)
        snapshot = AcquisitionSnapshot(
            case,
            tuple(
                AcquisitionAttempt("executor", i + 1, ref, Observation(ref, rows))
                for i, (ref, rows) in enumerate(zip(refs, (provider, chain), strict=True))
            ),
            (),
            True,
        )
        contract = build_evidence_contract(case, snapshot)
        body = {
            "action": "finish",
            "settlements": contract.public_payload()["settlements"],
            "disposition": disposition,
            "next_action": "escalate",
            "evidence_ids": list(contract.evidence_ids),
            "rationale": "Manual public evidence only.",
        }
        raw = json.dumps(body, separators=(",", ":"), allow_nan=False)
        assert not contract_violations(raw, contract)
        parse_action(raw)
        result.append((name, contract, body))
    return tuple(result)


def negatives(example):
    _, contract, positive = example
    result = []
    mutations = (
        ("dropped_citation", lambda x: x["evidence_ids"].pop()),
        ("extra_citation", lambda x: x["evidence_ids"].append("manual-unobserved")),
        (
            "duplicate_citation",
            lambda x: x["evidence_ids"].__setitem__(1, x["evidence_ids"][0]),
        ),
        ("reordered_citations", lambda x: x["evidence_ids"].reverse()),
        ("omitted_balance", lambda x: x["settlements"].pop()),
        ("extra_balance", lambda x: x["settlements"].append(dict(x["settlements"][0]))),
        (
            "duplicate_balance",
            lambda x: x["settlements"].__setitem__(1, dict(x["settlements"][0])),
        ),
        ("reordered_balances", lambda x: x["settlements"].reverse()),
        ("wrong_leg", lambda x: x["settlements"][0].update(leg_id="manual-wrong")),
        (
            "confirmed_plus_one",
            lambda x: x["settlements"][0].update(confirmed_minor=41),
        ),
        (
            "remaining_plus_one",
            lambda x: x["settlements"][0].update(remaining_minor=61),
        ),
        ("null_confirmed", lambda x: x["settlements"][0].update(confirmed_minor=None)),
        (
            "boolean_confirmed",
            lambda x: x["settlements"][0].update(confirmed_minor=True),
        ),
        (
            "string_confirmed",
            lambda x: x["settlements"][0].update(confirmed_minor="40"),
        ),
        ("illegal_settled", lambda x: x.update(disposition="settled")),
        ("illegal_failed", lambda x: x.update(disposition="confirmed_failed")),
        ("lookup_action", lambda x: x.update(action="lookup")),
        ("extra_key", lambda x: x.update(authority=True)),
        ("overlong_rationale", lambda x: x.update(rationale="x" * 161)),
    )
    for name, mutate in mutations:
        body = copy.deepcopy(positive)
        mutate(body)
        raw = json.dumps(body, separators=(",", ":"), allow_nan=False)
        assert contract_violations(raw, contract), name
        result.append((name, raw))
    raw = json.dumps(
        {key: positive[key] for key in reversed(positive)},
        separators=(",", ":"),
        allow_nan=False,
    )
    assert contract_violations(raw, contract)
    result.append(("outer_order", raw))
    assert len(result) == 20
    return tuple(result)
