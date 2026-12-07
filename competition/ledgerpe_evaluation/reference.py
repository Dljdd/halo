"""Independently derive payment conclusions from visible records and integer cash movements."""

from collections import defaultdict
from dataclasses import dataclass

from competition.ledgerpay.domain import Case, Diagnosis, Disposition, Evidence, NextAction, Settlement, Source
from competition.ledgerpay.investigation import InvestigationSession


@dataclass(frozen=True)
class Reference:
    diagnosis: Diagnosis
    material_evidence: frozenset[str]


def derive(case: Case, evidence: tuple[Evidence, ...]) -> Reference:
    balances, proof_ids, material = [], set(), set()
    history_conflicts, chain_uncertain, money_invalid = set(), set(), set()
    rejected, waiting = set(), set()
    for leg in case.legs:
        rows = [row for row in evidence if row.leg_id == leg.leg_id and row.observed_at <= case.as_of]
        statuses = [
            row for row in rows if row.source == Source.PROVIDER and row.facts.get("kind") == "status_snapshot"
        ]
        for record in {row.record_id for row in statuses}:
            history = [row for row in statuses if row.record_id == record]
            latest = max(history, key=lambda row: (row.facts.get("event_at", row.observed_at), row.observed_at))
            finals = {row.facts.get("state") for row in history if row.facts.get("final") is True}
            if len(finals) > 1 or (finals and latest.facts.get("final") is not True):
                history_conflicts.add(leg.leg_id)
            proof_ids.update(row.evidence_id for row in history)
            material.update(row.evidence_id for row in history)
            if (
                latest.facts.get("state") == "rejected"
                and latest.facts.get("final") is True
                and latest.facts.get("accepted") is False
            ):
                rejected.add(leg.leg_id)
        for record in {row.record_id for row in rows if row.source == Source.CHAIN}:
            history = [row for row in rows if row.source == Source.CHAIN and row.record_id == record]
            latest = max(history, key=lambda row: (row.facts.get("event_at", row.observed_at), row.observed_at))
            facts = latest.facts
            proof_ids.add(latest.evidence_id)
            if facts.get("canonical") is False or (
                "confirmations" in facts and facts["confirmations"] < facts["required_confirmations"]
            ):
                chain_uncertain.add(leg.leg_id)
                proof_ids.add(latest.evidence_id)
                material.add(latest.evidence_id)
        transfers = defaultdict(list)
        for row in rows:
            facts = row.facts
            if (
                row.source not in (Source.PROVIDER, Source.CHAIN)
                or facts.get("state") != "settled"
                or facts.get("final") is not True
            ):
                continue
            amount = facts.get("amount_minor")
            if (
                type(amount) is not int
                or amount < 0
                or facts.get("asset") != leg.asset
                or facts.get("network") != leg.network
            ):
                money_invalid.add(leg.leg_id)
                continue
            transfers[facts["transfer_id"]].append(row)
        total = 0
        for history in transfers.values():
            amounts = {row.facts["amount_minor"] for row in history}
            if len(amounts) != 1:
                money_invalid.add(leg.leg_id)
                continue
            total += amounts.pop()
            chosen = min(history, key=lambda row: (row.observed_at, row.evidence_id))
            proof_ids.add(chosen.evidence_id)
            if len(history) == 1:
                material.add(chosen.evidence_id)
        if total > leg.amount_minor - leg.fee_minor:
            money_invalid.add(leg.leg_id)
        if transfers and leg.leg_id not in history_conflicts | chain_uncertain | money_invalid:
            balances.append(Settlement(leg.leg_id, total, leg.amount_minor - leg.fee_minor - total))
            if total < leg.amount_minor - leg.fee_minor:
                waiting.add(leg.leg_id)
    if history_conflicts:
        disposition, action = Disposition.UNRESOLVED, NextAction.VERIFY_PROVIDER_HISTORY
    elif len(rejected) == len(case.legs):
        disposition, action = Disposition.CONFIRMED_FAILED, NextAction.INVESTIGATE_REJECTION
    elif chain_uncertain:
        disposition, action = Disposition.UNRESOLVED, NextAction.VERIFY_CHAIN_FINALITY
    elif money_invalid:
        disposition, action = Disposition.UNRESOLVED, NextAction.ESCALATE
    elif len(balances) == len(case.legs):
        disposition = Disposition.IN_FLIGHT if waiting else Disposition.SETTLED
        action = NextAction.MONITOR_DESTINATION if waiting else NextAction.RECONCILE_STATUS
    else:
        disposition, action = Disposition.UNRESOLVED, NextAction.ESCALATE
    return Reference(
        Diagnosis(
            disposition,
            tuple(sorted(proof_ids)),
            action,
            "Conclusion follows the observed event history and distinct matching money movements.",
            tuple(balances),
        ),
        frozenset(material),
    )


def witness(session: InvestigationSession):
    """Query disclosed records using their visible source alone; never inspect evaluator gold."""
    case = session.case
    rows = list(case.initial_evidence)
    for lookup in case.visible_records:
        if lookup.source != Source.INTERNAL:
            observation = session.lookup(lookup)
            if observation.error:
                raise ValueError("Witness cannot obtain the disclosed evidence within budget")
            rows.extend(observation.evidence)
    return session.finish(derive(case, tuple(rows)).diagnosis)
