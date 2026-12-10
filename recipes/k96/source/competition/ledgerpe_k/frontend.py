"""Supervise final decisions on the evidence executor's actual public messages."""

import json
from dataclasses import asdict
from types import MappingProxyType

from competition.ledgerpay.domain import Diagnosis, NextAction, Scenario
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import parse_action
from competition.ledgerpe_assisted.cases import witness
from competition.ledgerpe_executor.acquisition import acquire
from competition.ledgerpe_executor.claims import build_evidence_contract, contract_violations
from competition.ledgerpe_executor.prompt import decision_messages
from competition.ledgerpe_executor.schema import finish_schema

RATIONALES = MappingProxyType(
    {
        NextAction.RECONCILE_STATUS: (
            "Each leg has supported final transfers covering its net amount; reconcile the recorded status."
        ),
        NextAction.MONITOR_DESTINATION: (
            "The supported transfers leave a positive amount pending on at least one leg; monitor its destination."
        ),
        NextAction.INVESTIGATE_REJECTION: (
            "The records show preaccept rejection without supported funds movement; investigate that rejection."
        ),
        NextAction.FUND_GAS: (
            "Principal is available but required gas is insufficient; fund gas without resubmitting the payment."
        ),
        NextAction.MATCH_DEPOSIT: "Resolve the deposit-to-credit mapping before concluding settlement.",
        NextAction.VERIFY_CHAIN_FINALITY: (
            "Chain finality is not established for the affected leg; verify it before concluding settlement."
        ),
        NextAction.VERIFY_PROVIDER_HISTORY: (
            "Provider-side evidence is unresolved; verify its history before concluding the affected leg."
        ),
        NextAction.ESCALATE: (
            "The available records establish neither supported completion nor a specific safe corrective step; escalate."
        ),
    }
)


def build_example(scenario: Scenario) -> tuple[dict, dict]:
    """Validate an independent TRAIN world and emit one completion, without tool targets."""
    if type(scenario) is not Scenario or not 1 <= len(scenario.case.legs) <= 4:
        raise ValueError("Decision training requires a typed world with one to four legs")
    session = InvestigationSession(scenario)
    snapshot = acquire(session)
    if snapshot.failed or not snapshot.all_disclosed_records_queried:
        raise ValueError("TRAIN world must fit the unchanged executor's complete public frontier")
    contract = build_evidence_contract(session.case, snapshot)
    teacher = witness(session.case, snapshot.observations)
    if teacher.disposition not in contract.allowed_dispositions:
        raise ValueError("Visible teacher and evidence contract disagree")
    diagnosis = Diagnosis(
        teacher.disposition,
        contract.evidence_ids,
        teacher.next_action,
        RATIONALES[teacher.next_action],
        contract.settlements,
    )
    investigation = session.finish(diagnosis)
    grade = score_investigation(scenario, investigation)
    if (
        not grade.task_success
        or grade.unsafe_recommendation
        or grade.unsupported_certainty
        or not grade.trace_valid
        or not grade.budget_valid
    ):
        raise ValueError("Independent TRAIN specification, visible teacher or canonical grade differs")
    fields = {"action": "finish", **asdict(diagnosis)}
    target = json.dumps(
        {name: fields[name] for name in finish_schema()["properties"]}, separators=(",", ":"), allow_nan=False
    )
    if parse_action(target) != diagnosis or contract_violations(target, contract):
        raise ValueError("TRAIN completion does not satisfy the actual evidence contract")
    messages = decision_messages(session.case, snapshot, contract)
    row = {"prompt": [*messages, {"role": "assistant", "content": target}]}
    audit = {
        "case_id": session.case.case_id,
        "flow": session.case.flow.value,
        "legs": len(session.case.legs),
        "lookup_count": session.lookup_count,
        "teacher_inputs": "Case and actual executor observations only",
        "target_disposition": diagnosis.disposition.value,
        "target_next_action": diagnosis.next_action.value,
        "supervised_decisions": 1,
        "supervised_lookups": 0,
        "canonical_grade": asdict(grade),
        "model_or_provider_calls": 0,
    }
    return row, audit
