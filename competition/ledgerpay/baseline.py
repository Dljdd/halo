"""Evidence rules for transaction histories, settlement amounts and chain finality."""

from .domain import Case, Diagnosis, Disposition, Evidence, Flow, Investigation, NextAction, Settlement, Source
from .investigation import InvestigationSession


def _event_time(item: Evidence) -> int:
    value = item.facts.get("event_at", item.observed_at)
    return value if type(value) is int else item.observed_at


def _history_conflict(evidence: tuple[Evidence, ...]) -> bool:
    records = {
        (item.leg_id, item.record_id) for item in evidence if item.source == Source.PROVIDER and "state" in item.facts
    }
    for leg_id, record_id in records:
        history = tuple(
            item
            for item in evidence
            if item.source == Source.PROVIDER
            and item.leg_id == leg_id
            and item.record_id == record_id
            and "state" in item.facts
            and ("transfer_id" not in item.facts or item.facts.get("kind") == "status_snapshot")
        )
        if not history:
            continue
        if any(
            item.facts.get("state") == "rejected" and item.facts.get("accepted") is False for item in history
        ) and any(
            item.source == Source.PROVIDER
            and item.leg_id == leg_id
            and item.record_id == record_id
            and item.facts.get("state") == "settled"
            and item.facts.get("final") is True
            for item in evidence
        ):
            return True
        terminal = tuple(item for item in history if item.facts.get("final") is True)
        states = {item.facts["state"] for item in terminal}
        latest = max(history, key=lambda item: (_event_time(item), item.observed_at))
        if len(states) > 1 or (terminal and latest.facts.get("final") is not True):
            return True
    return False


def _chain_problem(evidence: tuple[Evidence, ...]) -> tuple[Disposition, str] | None:
    records = {(item.leg_id, item.record_id) for item in evidence if item.source == Source.CHAIN}
    for leg_id, record_id in records:
        history = [
            item
            for item in evidence
            if item.source == Source.CHAIN and item.leg_id == leg_id and item.record_id == record_id
        ]
        latest = max(history, key=lambda item: (_event_time(item), item.observed_at))
        if latest.facts.get("canonical") is False:
            return (
                Disposition.UNRESOLVED,
                "The latest chain observation removed the transfer from the canonical chain.",
            )
        if "confirmations" in latest.facts or "required_confirmations" in latest.facts:
            confirmations = latest.facts.get("confirmations")
            required = latest.facts.get("required_confirmations")
            if type(confirmations) is not int or type(required) is not int or confirmations < 0 or required < 1:
                return Disposition.UNRESOLVED, "The chain observation does not supply valid confirmation requirements."
            if confirmations < required:
                return (
                    Disposition.IN_FLIGHT,
                    "The transfer has not reached the required number of chain confirmations.",
                )
    return None


def _settlement_amounts(
    case: Case, evidence: tuple[Evidence, ...]
) -> tuple[tuple[Settlement, ...], tuple[Evidence, ...], bool]:
    proofs = tuple(
        item
        for item in evidence
        if item.source in {Source.PROVIDER, Source.CHAIN}
        and item.facts.get("state") == "settled"
        and item.facts.get("final") is True
    )
    balances = []
    for leg in case.legs:
        transfers: dict[str, int] = {}
        for item in proofs:
            if item.leg_id != leg.leg_id:
                continue
            amount = item.facts.get("amount_minor")
            transfer_id = item.facts.get("transfer_id")
            if (
                type(amount) is not int
                or amount < 0
                or item.facts.get("asset") != leg.asset
                or item.facts.get("network", leg.network) != leg.network
                or (transfer_id is not None and (not isinstance(transfer_id, str) or not transfer_id))
                or (transfer_id is None and amount != leg.net_amount_minor)
            ):
                return (), proofs, False
            identity = transfer_id or f"{item.source}:{item.record_id}"
            if identity in transfers and transfers[identity] != amount:
                return (), proofs, False
            transfers[identity] = amount
        if transfers:
            confirmed = sum(transfers.values())
            if confirmed > leg.net_amount_minor:
                return (), proofs, False
            balances.append(Settlement(leg.leg_id, confirmed, leg.net_amount_minor - confirmed))
        snapshots = [
            item
            for item in evidence
            if item.source == Source.PROVIDER and item.leg_id == leg.leg_id and item.facts.get("state") == "partial"
        ]
        if snapshots:
            latest = max(snapshots, key=lambda item: (_event_time(item), item.observed_at))
            confirmed = sum(transfers.values())
            declared = (
                latest.facts.get("confirmed_minor"),
                latest.facts.get("remaining_minor"),
                latest.facts.get("expected_net_minor"),
            )
            if (
                not all(type(value) is int for value in declared)
                or declared != (confirmed, leg.net_amount_minor - confirmed, leg.net_amount_minor)
                or latest.facts.get("asset") != leg.asset
            ):
                return (), proofs, False
    return tuple(balances), proofs, True


def _diagnose(case: Case, evidence: tuple[Evidence, ...]) -> Diagnosis:
    authoritative = tuple(item for item in evidence if item.source in {Source.PROVIDER, Source.CHAIN})
    provider = tuple(item for item in evidence if item.source == Source.PROVIDER and "state" in item.facts)
    if _history_conflict(evidence):
        return Diagnosis(
            Disposition.UNRESOLVED,
            tuple(item.evidence_id for item in provider),
            NextAction.VERIFY_PROVIDER_HISTORY,
            "Provider history contradicts a terminal result; obtain authoritative settlement history.",
        )
    chain_problem = _chain_problem(evidence)
    if chain_problem:
        disposition, rationale = chain_problem
        return Diagnosis(
            disposition,
            tuple(item.evidence_id for item in evidence if item.source == Source.CHAIN),
            NextAction.VERIFY_CHAIN_FINALITY
            if disposition == Disposition.UNRESOLVED
            else NextAction.MONITOR_DESTINATION,
            rationale,
        )
    balances, proofs, amounts_valid = _settlement_amounts(case, evidence)
    if not amounts_valid:
        return Diagnosis(
            Disposition.UNRESOLVED,
            tuple(item.evidence_id for item in authoritative),
            NextAction.MATCH_DEPOSIT if case.flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY,
            "Final movement amounts, assets, fees, network or remaining-balance records do not reconcile with the order.",
        )
    if balances and len(balances) == len(case.legs) and all(balance.remaining_minor == 0 for balance in balances):
        return Diagnosis(
            Disposition.SETTLED,
            tuple(item.evidence_id for item in authoritative),
            NextAction.RECONCILE_STATUS,
            "Unique final movements cover every leg's fee-adjusted net amount; late older webhooks do not reverse them.",
            balances,
        )
    rejected = tuple(
        item
        for item in provider
        if item.facts.get("state") == "rejected"
        and item.facts.get("final") is True
        and item.facts.get("accepted") is False
    )
    if rejected and not proofs:
        return Diagnosis(
            Disposition.CONFIRMED_FAILED,
            tuple(item.evidence_id for item in rejected),
            NextAction.INVESTIGATE_REJECTION,
            "The provider confirms rejection before acceptance; investigate the rejection reason.",
        )
    if balances and any(balance.remaining_minor > 0 for balance in balances):
        return Diagnosis(
            Disposition.IN_FLIGHT,
            tuple(item.evidence_id for item in authoritative),
            NextAction.MONITOR_DESTINATION,
            "Only part of the fee-adjusted amount is confirmed; monitor the explicitly remaining balance.",
            balances,
        )
    not_submitted = tuple(item for item in provider if item.facts.get("state") == "not_submitted")
    gas_shortfall = tuple(
        item
        for item in evidence
        if item.source == Source.WALLET
        and type(item.facts.get("gas_balance_minor")) is int
        and type(item.facts.get("gas_required_minor")) is int
        and type(item.facts.get("principal_available_minor")) is int
        and item.facts["gas_balance_minor"] < item.facts["gas_required_minor"]
        and item.facts["principal_available_minor"] >= case.legs[0].amount_minor
    )
    if not_submitted and gas_shortfall:
        return Diagnosis(
            Disposition.IN_FLIGHT,
            tuple(item.evidence_id for item in (*not_submitted, *gas_shortfall)),
            NextAction.FUND_GAS,
            "The operation is not submitted and the wallet lacks the required gas funding.",
        )
    pending = tuple(item for item in provider if item.facts.get("state") == "pending")
    if case.flow == Flow.SWAP and proofs and pending:
        return Diagnosis(
            Disposition.IN_FLIGHT,
            tuple(item.evidence_id for item in (*proofs, *pending)),
            NextAction.MONITOR_DESTINATION,
            "The source transfer is final while the destination operation is still progressing.",
            balances,
        )
    return Diagnosis(
        Disposition.UNRESOLVED,
        tuple(item.evidence_id for item in evidence),
        NextAction.ESCALATE,
        "The available records do not establish the overall outcome.",
    )


def investigate(session: InvestigationSession) -> Investigation:
    """Investigate with at most two disclosed lookups and no evaluator state."""
    case = session.case
    evidence = case.initial_evidence + tuple(
        item for observation in session.observations for item in observation.evidence
    )
    diagnosis = _diagnose(case, evidence)
    if diagnosis.next_action != NextAction.ESCALATE:
        return session.finish(diagnosis)
    preferred = Source.CHAIN if case.flow == Flow.ONRAMP else Source.PROVIDER
    queried = {observation.lookup.source for observation in session.observations}
    if preferred in queried:
        provider_states = {item.facts.get("state") for item in evidence if item.source == Source.PROVIDER}
        preferred = Source.WALLET if "not_submitted" in provider_states else Source.CHAIN
    for _ in range(max(0, case.lookup_budget - session.lookup_count)):
        lookup = next(
            (record for record in case.visible_records if record.source == preferred and record.source not in queried),
            None,
        )
        if lookup is None:
            break
        queried.add(preferred)
        observation = session.lookup(lookup)
        evidence += observation.evidence
        diagnosis = _diagnose(case, evidence)
        if diagnosis.next_action != NextAction.ESCALATE:
            return session.finish(diagnosis)
        provider_states = {item.facts.get("state") for item in evidence if item.source == Source.PROVIDER}
        preferred = Source.WALLET if "not_submitted" in provider_states else Source.CHAIN
    return session.finish(_diagnose(case, evidence))
