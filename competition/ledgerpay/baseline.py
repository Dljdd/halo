"""Rules policy using only disclosed case metadata and observed evidence."""

from .domain import Case, Diagnosis, Disposition, Evidence, Flow, Investigation, NextAction, Source
from .investigation import InvestigationSession


def _diagnose(case: Case, evidence: tuple[Evidence, ...]) -> Diagnosis:
    provider = tuple(item for item in evidence if item.source == Source.PROVIDER and "state" in item.facts)
    terminal_states = {item.facts["state"] for item in provider if item.facts.get("final") is True}
    terminal_reversed = bool(
        terminal_states
        and provider
        and max(provider, key=lambda item: item.observed_at).facts.get("final") is not True
    )
    if len(terminal_states) > 1 or terminal_reversed:
        return Diagnosis(
            Disposition.UNRESOLVED,
            tuple(item.evidence_id for item in provider),
            NextAction.VERIFY_PROVIDER_HISTORY,
            "Provider history contradicts a terminal result; obtain authoritative settlement history.",
        )
    settled = tuple(
        item
        for item in evidence
        if item.source in {Source.PROVIDER, Source.CHAIN}
        and item.facts.get("state") == "settled"
        and item.facts.get("final") is True
    )
    for item in settled:
        leg = next((leg for leg in case.legs if leg.leg_id == item.leg_id), None)
        if leg is None:
            continue
        if item.facts.get("amount_minor") != leg.amount_minor or item.facts.get("asset") != leg.asset:
            return Diagnosis(
                Disposition.UNRESOLVED,
                (item.evidence_id,),
                NextAction.MATCH_DEPOSIT,
                "The finalized transfer does not match the order's expected amount and asset.",
            )
    if settled and len({item.leg_id for item in settled}) == len(case.legs):
        return Diagnosis(
            Disposition.SETTLED,
            tuple(item.evidence_id for item in settled),
            NextAction.RECONCILE_STATUS,
            "Authoritative final records confirm settlement for every order leg.",
        )
    rejected = tuple(
        item
        for item in provider
        if item.facts.get("state") == "rejected"
        and item.facts.get("final") is True
        and item.facts.get("accepted") is False
    )
    if rejected and not settled:
        return Diagnosis(
            Disposition.CONFIRMED_FAILED,
            tuple(item.evidence_id for item in rejected),
            NextAction.INVESTIGATE_REJECTION,
            "The provider confirms rejection before acceptance; investigate the rejection reason.",
        )
    not_submitted = tuple(item for item in provider if item.facts.get("state") == "not_submitted")
    gas_shortfall = tuple(
        item
        for item in evidence
        if item.source == Source.WALLET
        and isinstance(item.facts.get("gas_balance_minor"), int)
        and isinstance(item.facts.get("gas_required_minor"), int)
        and item.facts["gas_balance_minor"] < item.facts["gas_required_minor"]
        and item.facts.get("principal_available_minor", 0) >= case.legs[0].amount_minor
    )
    if not_submitted and gas_shortfall:
        return Diagnosis(
            Disposition.IN_FLIGHT,
            tuple(item.evidence_id for item in (*not_submitted, *gas_shortfall)),
            NextAction.FUND_GAS,
            "The operation is not submitted and the wallet lacks the required gas funding.",
        )
    pending = tuple(item for item in provider if item.facts.get("state") == "pending")
    if case.flow == Flow.SWAP and settled and pending:
        return Diagnosis(
            Disposition.IN_FLIGHT,
            tuple(item.evidence_id for item in (*settled, *pending)),
            NextAction.MONITOR_DESTINATION,
            "The source transfer is final while the destination operation is still progressing.",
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
