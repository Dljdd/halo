"""Executor acquisition followed by at most one unchanged canonical finish action."""

from copy import deepcopy

from competition.ledgerpay.domain import Diagnosis
from competition.ledgerpay.policy import PolicyFailure
from competition.ledgerpay.protocol import parse_action

from .acquisition import acquire, serialize_snapshot
from .claims import EXECUTOR_CONTRACT_VERSION, build_evidence_contract, contract_violations
from .client import ExecutorClient
from .prompt import decision_messages


class ExecutorChatPolicy(ExecutorClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._case_traces = []

    @property
    def case_traces(self) -> tuple[dict, ...]:
        return deepcopy(tuple(self._case_traces))

    def investigate(self, session):
        self._case_id = session.case.case_id
        trace = {
            "executor_contract_version": EXECUTOR_CONTRACT_VERSION,
            "actor": "executor",
            "case_id": self._case_id,
            "acquisition": None,
            "evidence_contract": None,
            "evidence_contract_sha256": None,
            "contract_satisfied": None,
            "contract_violations": None,
            "request_indices": [],
            "raw_response": None,
            "outcome": "started",
            "failure_type": None,
            "failure_kind": None,
        }
        self._case_traces.append(trace)
        first_request = len(self._request_traces)
        stage = "acquisition_failed"
        try:
            snapshot = acquire(session)
            trace["acquisition"] = serialize_snapshot(snapshot)
            if snapshot.failed:
                raise ValueError("Executor acquisition failed")
            stage = "evidence_contract_failed"
            contract = build_evidence_contract(session.case, snapshot)
            trace["evidence_contract"] = contract.public_payload()
            trace["evidence_contract_sha256"] = self.contract_sha256(contract)
            stage = "decision_failed"
            response = self.complete(decision_messages(session.case, snapshot, contract), contract=contract)
            trace["raw_response"] = response
            trace["contract_violations"] = list(contract_violations(response, contract))
            trace["contract_satisfied"] = not trace["contract_violations"]
            stage = "protocol_failed"
            try:
                action = parse_action(response)
                if not isinstance(action, Diagnosis):
                    raise ValueError("Executor model must return finish")
            except ValueError as exc:
                raise PolicyFailure("protocol_error") from exc
            # Every parse-valid diagnosis reaches the original Session and grader,
            # including unsafe recommendations and unsupported certainty/citations.
            result = session.finish(action)
            trace["outcome"] = "completed"
            return result
        except BaseException as exc:
            trace["outcome"] = stage
            trace["failure_type"] = type(exc).__name__
            trace["failure_kind"] = exc.kind if isinstance(exc, PolicyFailure) else None
            raise
        finally:
            trace["request_indices"] = list(range(first_request + 1, len(self._request_traces) + 1))
