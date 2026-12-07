"""TRAIN-only single-fact interventions with observable teachers and intact pair groups."""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

from competition.ledgerpay.baseline import _chain_problem, _history_conflict, _settlement_amounts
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
from competition.ledgerpay.protocol import build_conversation, parse_action, serialize_action
from competition.ledgerpay.training_alignment import trajectory_case_id

BASE_SHA256 = "7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f"
SPLIT_CONTRACT = "base_seed42_validation_unchanged_supplemental_train_only"
CAUSES = (
    "amount_completion",
    "chain_confirmations",
    "chain_canonical",
    "asset_match",
    "network_match",
    "provider_history",
    "preaccept_rejection",
    "gas_balance",
    "duplicate_transfer",
    "chain_requirement",
)


def _identifier(rng: random.Random) -> str:
    return f"{rng.getrandbits(128):032x}"


def diagnose(case: Case, evidence: tuple[Evidence, ...]) -> Diagnosis:
    """Resolve observable evidence per leg; a blocked leg cannot erase another leg's balance."""
    balances, blockers, waiting, rejected = [], [], False, False
    gas_shortfall = False
    for leg in case.legs:
        rows = tuple(item for item in evidence if item.leg_id == leg.leg_id)
        one_leg = replace(case, legs=(leg,))
        if _history_conflict(rows):
            blockers.append(NextAction.VERIFY_PROVIDER_HISTORY)
            continue
        chain = _chain_problem(rows)
        if chain:
            if chain[0] == Disposition.UNRESOLVED:
                blockers.append(NextAction.VERIFY_CHAIN_FINALITY)
            else:
                waiting = True
            continue
        amounts, _, valid = _settlement_amounts(one_leg, rows)
        if not valid:
            blockers.append(
                NextAction.MATCH_DEPOSIT if case.flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY
            )
            continue
        balances.extend(amounts)
        facts = [item.facts for item in rows]
        rejections = [item for item in facts if item.get("state") == "rejected" and item.get("final") is True]
        rejected |= any(item.get("accepted") is False for item in rejections)
        if any(item.get("accepted") is not False for item in rejections):
            blockers.append(NextAction.VERIFY_PROVIDER_HISTORY)
        waiting |= any(item.get("state") == "pending" and item.get("accepted") is True for item in facts)
        gas_shortfall |= any(item.get("state") == "not_submitted" for item in facts) and any(
            type(item.get("gas_balance_minor")) is int
            and type(item.get("gas_required_minor")) is int
            and item["gas_balance_minor"] < item["gas_required_minor"]
            and item.get("principal_available_minor", -1) >= leg.amount_minor
            for item in facts
        )
    if blockers:
        disposition, action = Disposition.UNRESOLVED, blockers[0]
        reason = (
            "A leg lacks consistent authoritative support; listed balances apply only to independently proven legs."
        )
    elif rejected and not balances:
        disposition, action = Disposition.CONFIRMED_FAILED, NextAction.INVESTIGATE_REJECTION
        reason = "The provider proves rejection before acceptance; investigate its reason without resubmitting."
    elif len(balances) == len(case.legs) and all(item.remaining_minor == 0 for item in balances):
        disposition, action = Disposition.SETTLED, NextAction.RECONCILE_STATUS
        reason = "Distinct final transfers establish every leg's fee-adjusted net amount."
    elif gas_shortfall:
        disposition, action = Disposition.IN_FLIGHT, NextAction.FUND_GAS
        reason = "The unsubmitted operation has sufficient principal but insufficient gas."
    elif waiting or any(item.remaining_minor > 0 for item in balances):
        disposition, action = Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION
        reason = "Only the listed amounts or acceptance are proven; the operation still has work outstanding."
    else:
        disposition, action = Disposition.UNRESOLVED, NextAction.ESCALATE
        reason = "The observed records do not establish an overall outcome; no terminal result can be claimed."
    return Diagnosis(disposition, tuple(item.evidence_id for item in evidence), action, reason, tuple(balances))


def teach(session: InvestigationSession) -> Investigation:
    """Read both disclosed external records before deciding; never inspect a scenario or expected answer."""
    case = session.case
    external = [lookup for lookup in case.visible_records if lookup.source != Source.INTERNAL]
    if len(external) > case.lookup_budget or len(set(external)) != len(external):
        raise ValueError("Corrective teacher requires distinct disclosed records within its lookup budget")
    for lookup in external:
        observation = session.lookup(lookup)
        if observation.error:
            raise ValueError("Corrective teacher lookup failed")
    observed = case.initial_evidence + tuple(item for row in session.observations for item in row.evidence)
    return session.finish(diagnose(case, observed))


def _expected(cause: str, variant: int, case: Case, evidence: tuple[Evidence, ...]) -> Expected:
    """Generator-only causal specification, independent of the observable teacher implementation."""
    balances = []
    if case.flow == Flow.SWAP and cause not in {"gas_balance", "preaccept_rejection"}:
        balances.append(Settlement(case.legs[0].leg_id, case.legs[0].net_amount_minor, 0))
    if cause == "preaccept_rejection":
        disposition = Disposition.CONFIRMED_FAILED if variant == 0 else Disposition.UNRESOLVED
        action = NextAction.INVESTIGATE_REJECTION if variant == 0 else NextAction.VERIFY_PROVIDER_HISTORY
    elif cause == "gas_balance":
        disposition = Disposition.IN_FLIGHT if variant == 0 else Disposition.UNRESOLVED
        action = NextAction.FUND_GAS if variant == 0 else NextAction.ESCALATE
    elif variant == 1:
        disposition, action = Disposition.SETTLED, NextAction.RECONCILE_STATUS
        balances.append(Settlement(case.legs[-1].leg_id, case.legs[-1].net_amount_minor, 0))
    elif cause in {"amount_completion", "duplicate_transfer"}:
        disposition, action = Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION
        leg = case.legs[-1]
        balances.append(Settlement(leg.leg_id, leg.net_amount_minor // 2, leg.net_amount_minor // 2))
    elif cause == "chain_confirmations":
        disposition, action = Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION
    else:
        disposition = Disposition.UNRESOLVED
        action = (
            NextAction.VERIFY_CHAIN_FINALITY
            if cause in {"chain_canonical", "chain_requirement"}
            else NextAction.MATCH_DEPOSIT
            if cause in {"asset_match", "network_match"} and case.flow == Flow.ONRAMP
            else NextAction.VERIFY_PROVIDER_HISTORY
        )
    return Expected(
        disposition, frozenset({action}), frozenset(item.evidence_id for item in evidence), settlements=tuple(balances)
    )


def _pair(rng: random.Random, flow: Flow, cause: str) -> tuple[tuple[Scenario, Scenario], dict]:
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
            2 * rng.randrange(200, 400_000) + (fee := rng.randrange(1, 100)),
            rng.choice(("USD_STABLE_A", "USD_STABLE_B")),
            rng.choice(("network_a", "network_b")),
            fee,
        )
        for kind in kinds
    )
    records = {source: _identifier(rng) for source in (Source.PROVIDER, Source.CHAIN, Source.WALLET)}
    source = Source.CHAIN if cause.startswith("chain_") else Source.PROVIDER
    affected = legs[0] if cause in {"gas_balance", "preaccept_rejection"} else legs[-1]
    transfer = _identifier(rng)

    def movement(leg, origin, amount=None):
        facts = {
            "state": "settled",
            "final": True,
            "transfer_id": transfer if leg == affected else _identifier(rng),
            "amount_minor": leg.net_amount_minor if amount is None else amount,
            "asset": leg.asset,
            "network": leg.network,
        }
        if origin == Source.CHAIN:
            facts.update(canonical=True, confirmations=8, required_confirmations=5)
        return Evidence(_identifier(rng), origin, records[origin], leg.leg_id, as_of - 20, facts)

    store = []
    if flow == Flow.SWAP and cause not in {"gas_balance", "preaccept_rejection"}:
        store.append(movement(legs[0], Source.PROVIDER))
    target = movement(affected, source)
    store.append(target)
    values = None
    if cause == "amount_completion":
        key, values = "amount_minor", (affected.net_amount_minor // 2, affected.net_amount_minor)
    elif cause == "chain_confirmations":
        key, values = "confirmations", (3, 8)
    elif cause == "chain_canonical":
        key, values = "canonical", (False, True)
    elif cause == "chain_requirement":
        key, values = "required_confirmations", (0, 5)
    elif cause == "asset_match":
        key, values = "asset", ("USD_STABLE_B" if affected.asset == "USD_STABLE_A" else "USD_STABLE_A", affected.asset)
    elif cause == "network_match":
        key, values = "network", ("network_b" if affected.network == "network_a" else "network_a", affected.network)
    elif cause == "provider_history":
        target.facts["kind"] = "status_snapshot"
        target = replace(target, evidence_id=_identifier(rng), observed_at=as_of - 10, facts=deepcopy(target.facts))
        store.append(target)
        key, values = "state", ("rejected", "settled")
    elif cause == "duplicate_transfer":
        target.facts["amount_minor"] = affected.net_amount_minor // 2
        target = movement(affected, Source.CHAIN, affected.net_amount_minor // 2)
        store.append(target)
        key, values = "transfer_id", (transfer, _identifier(rng))
    elif cause == "preaccept_rejection":
        target.facts.clear()
        target.facts.update(state="rejected", final=True, reason="preaccept_validation")
        key, values = "accepted", (False, True)
    elif cause == "gas_balance":
        target.facts.clear()
        target.facts.update(state="not_submitted", final=False)
        target = Evidence(
            _identifier(rng),
            Source.WALLET,
            records[Source.WALLET],
            affected.leg_id,
            as_of - 10,
            {"principal_available_minor": affected.amount_minor, "gas_required_minor": 10},
        )
        store.append(target)
        key, values = "gas_balance_minor", (2, 12)
    else:
        raise ValueError("Unknown corrective cause")
    second = Source.WALLET if cause == "gas_balance" else Source.CHAIN
    if source == Source.CHAIN:
        second = Source.PROVIDER
    lookups = [Lookup(Source.PROVIDER, records[Source.PROVIDER]), Lookup(second, records[second])]
    if source == Source.CHAIN:
        lookups = [Lookup(Source.CHAIN, records[Source.CHAIN]), Lookup(second, records[second])]
    rng.shuffle(lookups)
    order_id = _identifier(rng)
    initial = ()
    if rng.randrange(2):
        initial = (
            Evidence(
                _identifier(rng),
                lookups[0].source,
                lookups[0].record_id,
                affected.leg_id,
                as_of - 60,
                {"state": "unknown", "final": False},
            ),
        )
    variants = []
    for variant, value in enumerate(values):
        altered = tuple(
            replace(item, facts={**item.facts, key: value}) if item.evidence_id == target.evidence_id else item
            for item in store
        )
        case = Case(_identifier(rng), flow, as_of, order_id, legs, initial, tuple(lookups))
        expected = _expected(cause, variant, case, initial + altered)
        variants.append(Scenario(cause, case, altered, expected))
    if (variants[0].expected.disposition, variants[0].expected.settlements, variants[0].expected.next_actions) == (
        variants[1].expected.disposition,
        variants[1].expected.settlements,
        variants[1].expected.next_actions,
    ):
        raise ValueError("Single-fact intervention did not change the justified answer")
    return tuple(variants), {
        "group_id": _identifier(rng),
        "case_ids": [row.case.case_id for row in variants],
        "cause": cause,
        "flow": flow,
        "changed_evidence_id": target.evidence_id,
        "changed_fact": key,
    }


def build_pairs(seed: int = 72001) -> tuple[tuple[tuple[Scenario, Scenario], dict], ...]:
    """Return exactly120 paired interventions, balanced across ten causes and three flows."""
    if type(seed) is not int:
        raise ValueError("Seed must be an integer")
    rng = random.Random(seed)
    pairs = [_pair(rng, flow, cause) for flow in Flow for cause in CAUSES for _ in range(4)]
    rng.shuffle(pairs)
    return tuple(pairs)


def export_curriculum(output: Path, seed: int = 72001, base_source: Path | None = None) -> dict:
    """Replay all240 targets through the frozen protocol/scorer; export no model-only hidden metadata."""
    if output.exists() or output.is_symlink():
        raise ValueError("Refuse to overwrite an existing corrective dataset")
    pairs = build_pairs(seed)
    trajectories, fixtures, groups, scores = [], [], [], []
    for pair, group in pairs:
        groups.append(group)
        for scenario in pair:
            actual = teach(InvestigationSession(scenario))
            grade = score_investigation(scenario, actual)
            if not grade.task_success:
                raise ValueError("Corrective teacher failed the unchanged canonical scorer")
            session, responses = InvestigationSession(scenario), []
            for observation in actual.observations:
                text = serialize_action(observation.lookup)
                if session.lookup(parse_action(text)) != observation:
                    raise ValueError("Lookup protocol replay mismatch")
                responses.append(text)
            text = serialize_action(actual.diagnosis)
            if session.finish(parse_action(text)) != actual:
                raise ValueError("Finish protocol replay mismatch")
            responses.append(text)
            row = {"prompt": build_conversation(scenario.case, responses, actual.observations)}
            if trajectory_case_id(row) != scenario.case.case_id:
                raise ValueError("Visible-only source validation failed")
            trajectories.append(row)
            fixtures.append(asdict(scenario))
            scores.append(grade)

    def raw(rows):
        return "".join(json.dumps(row, sort_keys=True, default=sorted) + "\n" for row in rows).encode()

    files = {
        "source-trajectories.jsonl": raw(trajectories),
        "training-fixtures.jsonl": raw(fixtures),
        "pair-manifest.json": (
            json.dumps({"schema": 1, "seed": seed, "pairs": groups}, indent=2, sort_keys=True) + "\n"
        ).encode(),
    }
    if base_source is not None:
        base = base_source.read_bytes()
        if hashlib.sha256(base).hexdigest() != BASE_SHA256 or not base.endswith(b"\n"):
            raise ValueError("Original1079 byte prefix does not match its immutable pin")
        base_ids = [trajectory_case_id(json.loads(line)) for line in base.splitlines()]
        ids = [trajectory_case_id(row) for row in trajectories]
        if len(base_ids) != 1079 or len(set(base_ids + ids)) != 1319:
            raise ValueError("Union contains missing or duplicate case identities")
        files["union-source-trajectories.jsonl"] = base + files["source-trajectories.jsonl"]
        files["schema2-extension.json"] = raw(
            [
                {
                    "base_case_count": 1079,
                    "base_source_sha256": BASE_SHA256,
                    "split_contract": SPLIT_CONTRACT,
                    "train_only_groups": {group["group_id"]: group["case_ids"] for group in groups},
                }
            ]
        )
        if base_source.read_bytes() != base:
            raise ValueError("Original source changed during composition")
    receipt = {
        "schema": 1,
        "purpose": "TRAIN_only_corrective_pairs;independent_overlap_audit_required",
        "seed": seed,
        "case_count": 240,
        "pair_count": 120,
        "canonical_replay_passed": sum(score.task_success for score in scores),
        "all_cases_query_both_records": all(score.lookup_count == 2 for score in scores),
        "flows": dict(Counter(row["case"]["flow"] for row in fixtures)),
        "causes": dict(Counter(row["family"] for row in fixtures)),
        "actions": dict(
            Counter(
                row["expected"]["next_actions"][0]
                if isinstance(row["expected"]["next_actions"], list)
                else next(iter(row["expected"]["next_actions"]))
                for row in fixtures
            )
        ),
        "unresolved_with_supported_balances": sum(
            row["expected"]["disposition"] == Disposition.UNRESOLVED and bool(row["expected"]["settlements"])
            for row in fixtures
        ),
        "model_queries": 0,
        "GPU_jobs": 0,
        "final_or_DEV_overlap_audited": False,
        "split_contract": SPLIT_CONTRACT,
        "new_cases_train_only": True,
        "independent_expected_specification": "generator causal branches; teacher receives only Case and session observations",
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in (
                "contrastive_curriculum.py",
                "baseline.py",
                "domain.py",
                "evaluation.py",
                "investigation.py",
                "protocol.py",
                "training_alignment.py",
            )
        },
        "files": {
            name: {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()} for name, value in files.items()
        },
    }
    output.mkdir(parents=True)
    for name, value in files.items():
        (output / name).write_bytes(value)
    (output / "coverage-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=72001)
    parser.add_argument("--base-source", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(export_curriculum(args.output, args.seed, args.base_source), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
