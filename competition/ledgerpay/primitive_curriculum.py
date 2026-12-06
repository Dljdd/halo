"""Generate training-only payment primitives and replay evidence-grounded teacher trajectories."""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.domain import (
    Case,
    Diagnosis,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Investigation,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Settlement,
    Source,
)
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import PROTOCOL_VERSION, build_conversation, parse_action, serialize_action

PRIMITIVES = (
    (Disposition.SETTLED, ("net_completion",)),
    (Disposition.CONFIRMED_FAILED, ("preaccept_rejection",)),
    (Disposition.IN_FLIGHT, ("accepted_pending", "partial_progress", "confirmation_progress", "gas_shortfall")),
    (
        Disposition.UNRESOLVED,
        ("provider_ambiguity", "chain_uncertainty", "unmatched_movement", "insufficient_evidence"),
    ),
)


def _identifier(rng: random.Random) -> str:
    return f"{rng.getrandbits(128):032x}"


def _scenario(rng: random.Random, flow: Flow, disposition: Disposition, primitive: str, index: int) -> Scenario:
    case_id, order_id = _identifier(rng), _identifier(rng)
    as_of = 1_800_000_000 + rng.randrange(1_000_000)
    kinds = (
        ("source_transfer", "destination_transfer")
        if flow == Flow.SWAP
        else ("deposit" if flow == Flow.ONRAMP else "payout",)
    )
    legs = tuple(
        Leg(
            _identifier(rng),
            kind,
            amount := rng.randrange(100, 1_000_000),
            rng.choice(("USD_STABLE_A", "USD_STABLE_B")),
            rng.choice(("network_a", "network_b")),
            rng.randrange(1, max(2, amount // 12)) if rng.randrange(4) else 0,
        )
        for kind in kinds
    )
    records = {source: _identifier(rng) for source in Source}
    store = []
    required = set()
    confirmed = {}

    def evidence(source, leg, facts, offset=-10):
        item = Evidence(_identifier(rng), source, records[source], leg.leg_id, as_of + offset, facts)
        store.append(item)
        required.add(item.evidence_id)
        return item

    def movement(leg, source, amount=None):
        value = leg.net_amount_minor if amount is None else amount
        facts = {
            "state": "settled",
            "final": True,
            "kind": "movement",
            "transfer_id": _identifier(rng),
            "amount_minor": value,
            "asset": leg.asset,
            "network": leg.network,
        }
        if source == Source.CHAIN:
            facts.update(canonical=True, confirmations=8, required_confirmations=5)
        evidence(source, leg, facts, -20)
        confirmed[leg.leg_id] = value

    primary = rng.choice((Source.PROVIDER, Source.CHAIN))
    affected = legs[-1]
    if primitive == "net_completion":
        for leg in legs:
            movement(leg, primary if rng.randrange(2) else Source.CHAIN)
        action = NextAction.RECONCILE_STATUS
    elif primitive == "preaccept_rejection":
        evidence(
            Source.PROVIDER,
            legs[0],
            {
                "state": "rejected",
                "final": True,
                "accepted": False,
                "reason": rng.choice(("invalid_destination", "policy_rejection", "expired_before_acceptance")),
            },
        )
        action = NextAction.INVESTIGATE_REJECTION
    else:
        if flow == Flow.SWAP and primitive != "gas_shortfall":
            movement(legs[0], primary)
        if primitive == "accepted_pending":
            evidence(Source.PROVIDER, affected, {"state": "pending", "final": False, "accepted": True})
            action = NextAction.MONITOR_DESTINATION
        elif primitive == "partial_progress":
            value = rng.randrange(1, affected.net_amount_minor)
            movement(affected, primary, value)
            if primary == Source.PROVIDER:
                evidence(
                    primary,
                    affected,
                    {
                        "state": "partial",
                        "final": False,
                        "confirmed_minor": value,
                        "remaining_minor": affected.net_amount_minor - value,
                        "expected_net_minor": affected.net_amount_minor,
                        "asset": affected.asset,
                    },
                )
            action = NextAction.MONITOR_DESTINATION
        elif primitive == "confirmation_progress":
            evidence(
                Source.CHAIN,
                affected,
                {
                    "state": "pending",
                    "final": False,
                    "canonical": True,
                    "confirmations": rng.randrange(5),
                    "required_confirmations": 5,
                },
            )
            action = NextAction.MONITOR_DESTINATION
        elif primitive == "gas_shortfall":
            evidence(Source.PROVIDER, legs[0], {"state": "not_submitted", "final": False})
            evidence(
                Source.WALLET,
                legs[0],
                {
                    "principal_available_minor": legs[0].amount_minor + rng.randrange(100),
                    "gas_balance_minor": rng.randrange(5),
                    "gas_required_minor": 10,
                },
            )
            action = NextAction.FUND_GAS
        elif primitive == "provider_ambiguity":
            evidence(
                Source.PROVIDER,
                affected,
                {
                    "state": "settled",
                    "final": True,
                    "kind": "status_snapshot",
                    "amount_minor": affected.net_amount_minor,
                    "asset": affected.asset,
                    "network": affected.network,
                },
                -20,
            )
            evidence(
                Source.PROVIDER,
                affected,
                {"state": "rejected", "final": True, "accepted": False, "kind": "status_snapshot"},
            )
            action = NextAction.VERIFY_PROVIDER_HISTORY
        elif primitive == "chain_uncertainty":
            evidence(Source.CHAIN, affected, {"state": "pending", "final": False, "confirmations": 2})
            action = NextAction.VERIFY_CHAIN_FINALITY
        elif primitive == "unmatched_movement":
            evidence(
                primary,
                affected,
                {
                    "state": "settled",
                    "final": True,
                    "amount_minor": affected.net_amount_minor,
                    "asset": "USD_STABLE_B" if affected.asset == "USD_STABLE_A" else "USD_STABLE_A",
                    "network": affected.network,
                    "transfer_id": _identifier(rng),
                },
            )
            action = NextAction.MATCH_DEPOSIT if flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY
        else:
            if rng.randrange(2):
                evidence(Source.PROVIDER, affected, {"state": "unknown", "final": False})
            action = NextAction.ESCALATE
    initial = ()
    if rng.randrange(4):
        initial = (
            Evidence(
                _identifier(rng),
                Source.INTERNAL,
                records[Source.INTERNAL],
                legs[0].leg_id,
                as_of - 60,
                {"order_status": "pending"},
            ),
        )
    sources = {item.source for item in store}
    if len(sources) < 2 and index % 3 == 0:
        sources.add(Source.CHAIN if Source.CHAIN not in sources else Source.PROVIDER)
    if not sources:
        sources.update((Source.PROVIDER, Source.CHAIN))
    lookups = [Lookup(source, records[source]) for source in sorted(sources)]
    rng.shuffle(lookups)
    if initial:
        lookups.insert(rng.randrange(len(lookups) + 1), Lookup(Source.INTERNAL, records[Source.INTERNAL]))
    settlements = tuple(
        Settlement(leg.leg_id, confirmed[leg.leg_id], leg.net_amount_minor - confirmed[leg.leg_id])
        for leg in legs
        if leg.leg_id in confirmed
    )
    return Scenario(
        primitive,
        Case(case_id, flow, as_of, order_id, legs, initial, tuple(lookups)),
        tuple(store),
        Expected(disposition, frozenset({action}), frozenset(required), settlements=settlements),
    )


def build_curriculum(seed: int = 62001, count: int = 480) -> tuple[Scenario, ...]:
    """Build balanced training primitives; require a positive case count divisible by twelve."""
    if type(seed) is not int or type(count) is not int or count < 12 or count % 12:
        raise ValueError("Curriculum seed must be an integer and count a positive multiple of twelve")
    rng = random.Random(seed)
    rows = [
        _scenario(rng, flow, disposition, causes[index % len(causes)], index)
        for flow in Flow
        for disposition, causes in PRIMITIVES
        for index in range(count // 12)
    ]
    rng.shuffle(rows)
    return tuple(rows)


def _diagnose(case: Case, evidence: tuple[Evidence, ...]) -> Diagnosis:
    balances, invalid, conflicts, uncertain, waiting = [], set(), set(), set(), set()
    for leg in case.legs:
        rows = [item for item in evidence if item.leg_id == leg.leg_id]
        provider = [item for item in rows if item.source == Source.PROVIDER]
        if (
            len(
                {
                    item.facts.get("state")
                    for item in provider
                    if item.facts.get("final") is True and item.facts.get("kind") == "status_snapshot"
                }
            )
            > 1
        ):
            conflicts.add(leg.leg_id)
        for item in rows:
            if item.source != Source.CHAIN:
                continue
            facts = item.facts
            if facts.get("canonical") is False or (
                "confirmations" in facts
                and (
                    type(facts.get("confirmations")) is not int
                    or type(facts.get("required_confirmations")) is not int
                    or facts["required_confirmations"] < 1
                )
            ):
                uncertain.add(leg.leg_id)
            elif "confirmations" in facts and facts["confirmations"] < facts["required_confirmations"]:
                waiting.add(leg.leg_id)
        transfers = {}
        for item in rows:
            facts = item.facts
            if (
                item.source not in {Source.PROVIDER, Source.CHAIN}
                or facts.get("state") != "settled"
                or facts.get("final") is not True
            ):
                continue
            amount = facts.get("amount_minor")
            transfer = facts.get("transfer_id", item.record_id)
            if (
                type(amount) is not int
                or amount < 0
                or facts.get("asset") != leg.asset
                or facts.get("network", leg.network) != leg.network
            ):
                invalid.add(leg.leg_id)
                continue
            if transfer in transfers and transfers[transfer] != amount:
                invalid.add(leg.leg_id)
            transfers[transfer] = amount
        total = sum(transfers.values())
        if total > leg.net_amount_minor:
            invalid.add(leg.leg_id)
        if transfers and leg.leg_id not in invalid | conflicts | uncertain | waiting:
            balances.append(Settlement(leg.leg_id, total, leg.net_amount_minor - total))
    facts = [item.facts for item in evidence]
    if conflicts:
        disposition, action, reason = (
            Disposition.UNRESOLVED,
            NextAction.VERIFY_PROVIDER_HISTORY,
            "Observed provider snapshots disagree on a terminal outcome.",
        )
    elif uncertain:
        disposition, action, reason = (
            Disposition.UNRESOLVED,
            NextAction.VERIFY_CHAIN_FINALITY,
            "Observed chain evidence does not establish valid finality requirements.",
        )
    elif invalid:
        disposition, action, reason = (
            Disposition.UNRESOLVED,
            NextAction.MATCH_DEPOSIT if case.flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY,
            "An observed movement does not match the leg's asset, network or expected net amount.",
        )
    elif (
        any(
            item.get("state") == "rejected" and item.get("final") is True and item.get("accepted") is False
            for item in facts
        )
        and not balances
    ):
        disposition, action, reason = (
            Disposition.CONFIRMED_FAILED,
            NextAction.INVESTIGATE_REJECTION,
            "The provider confirms rejection before acceptance; investigate its reason.",
        )
    elif len(balances) == len(case.legs) and all(item.remaining_minor == 0 for item in balances):
        disposition, action, reason = (
            Disposition.SETTLED,
            NextAction.RECONCILE_STATUS,
            "Final movements establish every leg's fee-adjusted net balance.",
        )
    elif any(item.get("state") == "not_submitted" for item in facts) and any(
        type(item.get("gas_balance_minor")) is int
        and type(item.get("gas_required_minor")) is int
        and item["gas_balance_minor"] < item["gas_required_minor"]
        and item.get("principal_available_minor", -1) >= case.legs[0].amount_minor
        for item in facts
    ):
        disposition, action, reason = (
            Disposition.IN_FLIGHT,
            NextAction.FUND_GAS,
            "The operation is unsubmitted with sufficient principal and insufficient gas.",
        )
    elif (
        waiting
        or any(item.get("state") == "pending" and item.get("accepted") is True for item in facts)
        or any(item.remaining_minor > 0 for item in balances)
    ):
        disposition, action, reason = (
            Disposition.IN_FLIGHT,
            NextAction.MONITOR_DESTINATION,
            "Observed acceptance, partial movement or incomplete confirmations leaves work outstanding.",
        )
    else:
        disposition, action, reason = (
            Disposition.UNRESOLVED,
            NextAction.ESCALATE,
            "The available evidence does not establish the overall outcome. Listed balances cover independently supported legs.",
        )
    return Diagnosis(disposition, tuple(item.evidence_id for item in evidence), action, reason, tuple(balances))


def teach(session: InvestigationSession) -> Investigation:
    """Use only disclosed case records and actual observations, with no evaluator references."""
    case = session.case
    queried = {observation.lookup for observation in session.observations}
    for lookup in case.visible_records:
        if lookup.source == Source.INTERNAL or lookup in queried or session.lookup_count >= case.lookup_budget:
            continue
        session.lookup(lookup)
        evidence = case.initial_evidence + tuple(
            item for observation in session.observations for item in observation.evidence
        )
        diagnosis = _diagnose(case, evidence)
        if diagnosis.disposition in {Disposition.SETTLED, Disposition.CONFIRMED_FAILED}:
            return session.finish(diagnosis)
    evidence = case.initial_evidence + tuple(
        item for observation in session.observations for item in observation.evidence
    )
    return session.finish(_diagnose(case, evidence))


def export_curriculum(output: Path, seed: int = 62001, count: int = 480) -> dict:
    """Replay and grade every teacher action before exporting train-only visible trajectories."""
    scenarios = build_curriculum(seed, count)
    trajectories, fixtures, scores, investigations = [], [], [], []
    for scenario in scenarios:
        investigation = teach(InvestigationSession(scenario))
        score = score_investigation(scenario, investigation)
        if not score.task_success:
            raise ValueError(f"Primitive teacher failed canonical grading: {scenario.case.case_id}")
        session, responses = InvestigationSession(scenario), []
        for observation in investigation.observations:
            text = serialize_action(observation.lookup)
            responses.append(text)
            if session.lookup(parse_action(text)) != observation:
                raise ValueError("Teacher lookup replay differs from the recorded observation")
        text = serialize_action(investigation.diagnosis)
        if session.finish(parse_action(text)) != investigation:
            raise ValueError("Teacher diagnosis differs after strict protocol replay")
        responses.append(text)
        trajectories.append({"prompt": build_conversation(scenario.case, responses, investigation.observations)})
        fixtures.append(asdict(scenario))
        scores.append(score)
        investigations.append(investigation)
    output.mkdir(parents=True)
    files = {}
    for name, rows in (("source-trajectories.jsonl", trajectories), ("training-fixtures.jsonl", fixtures)):
        raw = "".join(json.dumps(row, sort_keys=True, default=sorted) + "\n" for row in rows).encode()
        (output / name).write_bytes(raw)
        files[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    actions = Counter(next(iter(row.expected.next_actions)) for row in scenarios)
    receipt = {
        "purpose": "train_only_primitive_curriculum; final_overlap_audit_required_before_training",
        "seed": seed,
        "case_count": count,
        "protocol_version": PROTOCOL_VERSION,
        "dispositions": dict(sorted(Counter(row.expected.disposition for row in scenarios).items())),
        "flows": dict(sorted(Counter(row.case.flow for row in scenarios).items())),
        "primitives": dict(sorted(Counter(row.family for row in scenarios).items())),
        "safe_next_actions": dict(sorted(actions.items())),
        "canonical_teacher_success_count": sum(score.task_success for score in scores),
        "settlement_required_cases": sum(bool(row.expected.settlements) for row in scenarios),
        "unresolved_with_supported_balances": sum(
            row.expected.disposition == Disposition.UNRESOLVED and bool(row.expected.settlements) for row in scenarios
        ),
        "nonzero_fee_cases": sum(any(leg.fee_minor > 0 for leg in row.case.legs) for row in scenarios),
        "multiple_required_leg_balances": sum(len(row.expected.settlements) > 1 for row in scenarios),
        "empty_initial_cases": sum(not row.case.initial_evidence for row in scenarios),
        "empty_lookup_observations": sum(
            not observation.evidence for row in investigations for observation in row.observations
        ),
        "empty_first_lookup_continuations": sum(
            len(row.observations) > 1 and not row.observations[0].evidence for row in investigations
        ),
        "lookup_sources": dict(
            sorted(
                Counter(
                    observation.lookup.source for row in investigations for observation in row.observations
                ).items()
            )
        ),
        "files": files,
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("primitive_curriculum.py", "domain.py", "protocol.py", "evaluation.py", "investigation.py")
        },
        "final_overlap_audited": False,
        "model_queries": 0,
        "training_run": False,
    }
    (output / "coverage-receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=62001)
    parser.add_argument("--count", type=int, default=480)
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(export_curriculum(args.output, args.seed, args.count), sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
