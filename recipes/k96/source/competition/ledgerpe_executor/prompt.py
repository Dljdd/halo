"""A model decision from executor-attributed observations, without invented turns."""

import json
from copy import deepcopy
from dataclasses import asdict

from competition.ledgerpay.arithmetic_prompt import CALCULATOR_INSTRUCTION, _payload
from competition.ledgerpay.domain import Case
from competition.ledgerpay.protocol import PROTOCOL_VERSION, SYSTEM_PROMPT

from .acquisition import AcquisitionSnapshot, serialize_snapshot
from .claims import EXECUTOR_CONTRACT_VERSION, EvidenceContract, build_evidence_contract

EXECUTOR_INSTRUCTION = f"""
Evidence executor contract version {EXECUTOR_CONTRACT_VERSION}: the executor, not the assistant, performed the
lookups shown in the user message. Return one finish action now; do not request a lookup.
The disclosed frontier coverage is operational metadata, not proof of settlement or
material completeness. Observed finality or status conflicts remain unresolved; do not
turn a conflict or a missing proof into a confident terminal conclusion. Use only the
original observed evidence. The public evidence contract fixes the observed citations
and verified balance projection before generation; do not add or change them. Choose
only a permitted disposition, an original next action and a rationale consistent with
the public evidence, fixed projection and permitted statuses. No diagnosis has been supplied.
"""


def decision_messages(
    case: Case, snapshot: AcquisitionSnapshot, contract: EvidenceContract | None = None
) -> list[dict[str, str]]:
    if type(case) is not Case or type(snapshot) is not AcquisitionSnapshot or snapshot.failed:
        raise ValueError("Decision requires the same case and a successful acquisition snapshot")
    if json.dumps(asdict(case), sort_keys=True, allow_nan=False) != json.dumps(
        asdict(snapshot.case), sort_keys=True, allow_nan=False
    ):
        raise ValueError("Decision requires the same case and a successful acquisition snapshot")
    expected = build_evidence_contract(case, snapshot)
    if contract is None:
        contract = expected
    if type(contract) is not EvidenceContract or json.dumps(
        contract.public_payload(), sort_keys=True, allow_nan=False
    ) != json.dumps(expected.public_payload(), sort_keys=True, allow_nan=False):
        raise ValueError("Decision contract differs from the current public evidence")
    case, snapshot = deepcopy((case, snapshot))
    used = len(snapshot.attempts)
    executor = serialize_snapshot(snapshot)
    executor.pop("case")  # The identical case is already explicit at the user payload root.
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "executor_contract_version": EXECUTOR_CONTRACT_VERSION,
        "evidence_contract": contract.public_payload(),
        "case": asdict(case),
        "executor": executor,
        "lookups_used": used,
        "lookups_remaining": max(0, case.lookup_budget - used),
        "must_finish": True,
        "arithmetic": _payload(case, snapshot.observations),
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT + CALCULATOR_INSTRUCTION + EXECUTOR_INSTRUCTION},
        {"role": "user", "content": json.dumps(payload, sort_keys=True, allow_nan=False)},
    ]
