"""Pre-generation public evidence and balance constraints, without a diagnosis or output repair."""

import json
import math
from dataclasses import asdict, dataclass, fields

from competition.ledgerpay.arithmetic_features import observed_arithmetic
from competition.ledgerpay.domain import (
    Case,
    Disposition,
    Evidence,
    Flow,
    Leg,
    Lookup,
    Observation,
    Settlement,
    Source,
)

from .acquisition import AcquisitionAttempt, AcquisitionSnapshot
from .schema import finish_schema

EXECUTOR_CONTRACT_VERSION = 2


def _require(value, message):
    if not value:
        raise ValueError(message)


def _same(left, right):
    if type(left) is not type(right):
        return False
    if type(left) in (Case, Leg, Lookup, Evidence):
        return all(_same(getattr(left, item.name), getattr(right, item.name)) for item in fields(left))
    if type(left) in (tuple, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right, strict=True))
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same(value, right[key]) for key, value in left.items())
    return type(left) in (str, int, bool, Flow, Source) and left == right


def _validate_case(case):
    _require(
        type(case) is Case
        and isinstance(case.flow, Flow)
        and all(type(value) is str and value for value in (case.case_id, case.order_id))
        and type(case.as_of) is int
        and type(case.lookup_budget) is int
        and 0 <= case.lookup_budget <= 2
        and type(case.legs) is tuple
        and case.legs
        and type(case.initial_evidence) is tuple
        and type(case.visible_records) is tuple,
        "Typed public Case required",
    )
    _require(
        all(
            type(leg) is Leg
            and all(type(value) is str and value for value in (leg.leg_id, leg.kind, leg.asset, leg.network))
            and type(leg.amount_minor) is int
            and type(leg.fee_minor) is int
            and 0 <= leg.fee_minor <= leg.amount_minor
            for leg in case.legs
        ),
        "Typed public leg identities and minor units required",
    )
    _require(len({leg.leg_id for leg in case.legs}) == len(case.legs), "Unique public leg IDs required")
    _require(
        all(
            type(ref) is Lookup and isinstance(ref.source, Source) and type(ref.record_id) is str and ref.record_id
            for ref in case.visible_records
        )
        and len(set(case.visible_records)) == len(case.visible_records),
        "Unique typed disclosed references required",
    )


def _validate_evidence(case, item, seen, lookup=None):
    _require(
        type(item) is Evidence
        and isinstance(item.source, Source)
        and all(type(value) is str and value for value in (item.evidence_id, item.record_id, item.leg_id))
        and item.leg_id in {leg.leg_id for leg in case.legs}
        and Lookup(item.source, item.record_id) in case.visible_records
        and (lookup is None or Lookup(item.source, item.record_id) == lookup)
        and type(item.observed_at) is int
        and item.observed_at <= case.as_of,
        "Evidence must belong to the current public case, record and cutoff",
    )
    _require(
        type(item.facts) is dict
        and all(type(key) is str and type(value) in (str, int, bool) for key, value in item.facts.items())
        and (
            "event_at" not in item.facts
            or (type(item.facts["event_at"]) is int and item.facts["event_at"] <= case.as_of)
        ),
        "Typed current public evidence facts required",
    )
    previous = seen.get(item.evidence_id)
    _require(previous is None or _same(previous, item), "Observed evidence ID changed value or type")
    seen.setdefault(item.evidence_id, item)


def _validated_observations(case, snapshot):
    _validate_case(case)
    _require(
        type(snapshot) is AcquisitionSnapshot and _same(case, snapshot.case),
        "Snapshot must match the exact public Case",
    )
    _require(
        snapshot.failure_type is None
        and type(snapshot.attempts) is tuple
        and type(snapshot.unread) is tuple
        and type(snapshot.all_disclosed_records_queried) is bool,
        "Successful typed acquisition snapshot required",
    )
    expected = case.visible_records[: case.lookup_budget]
    _require(len(snapshot.attempts) == len(expected), "All budgeted public acquisition attempts must be retained")
    seen, observations = {}, []
    for item in case.initial_evidence:
        _validate_evidence(case, item, seen)
    for index, (attempt, lookup) in enumerate(zip(snapshot.attempts, expected, strict=True)):
        _require(
            type(attempt) is AcquisitionAttempt
            and type(attempt.actor) is str
            and attempt.actor == "executor"
            and type(attempt.ordinal) is int
            and attempt.ordinal == index + 1
            and _same(attempt.lookup, lookup)
            and attempt.failure_type is None
            and type(attempt.raw_return) is Observation
            and _same(attempt.raw_return.lookup, lookup)
            and attempt.raw_return.error is None
            and type(attempt.raw_return.evidence) is tuple,
            "Actual ordered successful executor observations required",
        )
        for item in attempt.raw_return.evidence:
            _validate_evidence(case, item, seen, lookup)
        observations.append(attempt.raw_return)
    unread = case.visible_records[len(expected) :]
    _require(
        _same(snapshot.unread, unread) and snapshot.all_disclosed_records_queried is (not unread),
        "Acquisition coverage must match the actual public reference prefix",
    )
    return tuple(observations), tuple(seen.values())


def _event_time(item):
    return item.facts.get("event_at", item.observed_at), item.observed_at


def _movement(item):
    facts = item.facts
    return (
        facts.get("state") in {"settled", "partial"}
        or "transfer_id" in facts
        or facts.get("funds_moved") is True
        or any(
            type(facts.get(key)) is int and facts[key] > 0
            for key in ("confirmed_minor", "unmatched_deposit_minor", "internal_credit_minor")
        )
    )


def _rejected_leg(leg_id, evidence):
    rows = tuple(item for item in evidence if item.leg_id == leg_id)
    if any(_movement(item) or item.facts.get("accepted") is True for item in rows):
        return False
    rejected = False
    provider = {}
    for item in rows:
        facts = item.facts
        if item.source not in (Source.PROVIDER, Source.CHAIN):
            continue
        if facts.get("accepted") is True:
            return False
        if item.source == Source.CHAIN:
            if facts.get("state") != "not_found" or facts.get("final") is True or facts.get("canonical") is False:
                return False
        elif "state" in facts:
            provider.setdefault(item.record_id, []).append(item)
        elif facts.get("final") is True:
            return False
    for history in provider.values():
        latest = max(history, key=_event_time)
        terminals = [item for item in history if item.facts.get("final") is True]
        if terminals:
            if any(
                item.facts.get("state") != "rejected" or item.facts.get("accepted") is not False for item in terminals
            ):
                return False
            if (
                latest.facts.get("state") != "rejected"
                or latest.facts.get("final") is not True
                or latest.facts.get("accepted") is not False
            ):
                return False
            rejected = True
        elif any(item.facts.get("state") != "not_found" for item in history):
            return False
    return rejected


@dataclass(frozen=True)
class EvidenceContract:
    evidence_ids: tuple[str, ...]
    settlements: tuple[Settlement, ...]
    allowed_dispositions: tuple[Disposition, ...]
    unverified_leg_ids: tuple[str, ...]

    def __post_init__(self):
        _require(
            type(self.evidence_ids) is tuple
            and all(type(value) is str and value for value in self.evidence_ids)
            and len(set(self.evidence_ids)) == len(self.evidence_ids)
            and type(self.settlements) is tuple
            and all(
                type(value) is Settlement
                and type(value.leg_id) is str
                and value.leg_id
                and type(value.confirmed_minor) is int
                and value.confirmed_minor >= 0
                and type(value.remaining_minor) is int
                and value.remaining_minor >= 0
                for value in self.settlements
            )
            and len({value.leg_id for value in self.settlements}) == len(self.settlements)
            and type(self.allowed_dispositions) is tuple
            and all(type(value) is Disposition for value in self.allowed_dispositions)
            and len(set(self.allowed_dispositions)) == len(self.allowed_dispositions)
            and {Disposition.IN_FLIGHT, Disposition.UNRESOLVED} <= set(self.allowed_dispositions)
            and type(self.unverified_leg_ids) is tuple
            and all(type(value) is str and value for value in self.unverified_leg_ids)
            and len(set(self.unverified_leg_ids)) == len(self.unverified_leg_ids)
            and not ({value.leg_id for value in self.settlements} & set(self.unverified_leg_ids)),
            "Immutable typed evidence contract required",
        )

    def schema(self):
        schema = finish_schema()
        schema["properties"]["evidence_ids"] = {"type": "array", "const": list(self.evidence_ids)}
        schema["properties"]["settlements"] = {"type": "array", "const": [asdict(value) for value in self.settlements]}
        schema["properties"]["disposition"] = {
            "type": "string",
            "enum": [value.value for value in self.allowed_dispositions],
        }
        return schema

    def public_payload(self):
        return {
            "executor_contract_version": EXECUTOR_CONTRACT_VERSION,
            "evidence_ids": list(self.evidence_ids),
            "settlements": [asdict(value) for value in self.settlements],
            "allowed_dispositions": [value.value for value in self.allowed_dispositions],
            "unverified_leg_ids": list(self.unverified_leg_ids),
        }


def build_evidence_contract(case: Case, snapshot: AcquisitionSnapshot) -> EvidenceContract:
    """Bind only current public observations; malformed acquisition raises before generation."""
    observations, evidence = _validated_observations(case, snapshot)
    arithmetic = observed_arithmetic(case, observations=observations)
    _require(not any(issue.blocking for issue in arithmetic.issues), "Global public arithmetic authority failed")
    balances = []
    unverified = []
    for leg in arithmetic.legs:
        if (
            leg.transfers
            and not any(issue.blocking for issue in leg.issues)
            and type(leg.confirmed_minor) is int
            and type(leg.remaining_minor) is int
            and all(transfer.evidence_ids for transfer in leg.transfers)
        ):
            balances.append(Settlement(leg.leg_id, leg.confirmed_minor, leg.remaining_minor))
        else:
            unverified.append(leg.leg_id)
    frontier = snapshot.all_disclosed_records_queried and not snapshot.unread
    settled = (
        frontier
        and not unverified
        and len(balances) == len(case.legs)
        and all(value.remaining_minor == 0 for value in balances)
    )
    failed = (
        frontier
        and not balances
        and not any(issue.blocking for leg in arithmetic.legs for issue in leg.issues)
        and all(_rejected_leg(leg.leg_id, evidence) for leg in case.legs)
    )
    dispositions = tuple(
        value
        for value in Disposition
        if value not in (Disposition.SETTLED, Disposition.CONFIRMED_FAILED)
        or (value == Disposition.SETTLED and settled)
        or (value == Disposition.CONFIRMED_FAILED and failed)
    )
    return EvidenceContract(
        tuple(item.evidence_id for item in evidence), tuple(balances), dispositions, tuple(unverified)
    )


class _ResponseJSONError(ValueError):
    pass


def _response_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _ResponseJSONError("duplicate_fields")
        result[key] = value
    return result


def _response_constant(_value):
    raise _ResponseJSONError("invalid_json")


def _response_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise _ResponseJSONError("invalid_json")
    return result


def contract_violations(raw_response, contract: EvidenceContract) -> tuple[str, ...]:
    """Report raw output constraint violations; never repair or suppress a diagnosis."""
    _require(type(contract) is EvidenceContract, "Actual immutable evidence contract required")
    if type(raw_response) is not str:
        return ("invalid_json",)
    try:
        value = json.loads(
            raw_response,
            object_pairs_hook=_response_object,
            parse_constant=_response_constant,
            parse_float=_response_float,
        )
    except _ResponseJSONError as exc:
        return (str(exc),)
    except (ValueError, TypeError, RecursionError):
        return ("invalid_json",)
    if type(value) is not dict:
        return ("finish_object",)
    schema = contract.schema()
    names = tuple(schema["properties"])
    violations = []
    if set(value) != set(names):
        violations.append("finish_fields")
    elif tuple(value) != names:
        violations.append("finish_field_order")
    if value.get("action") != "finish":
        violations.append("finish_action")
    if not _same(value.get("evidence_ids"), list(contract.evidence_ids)):
        violations.append("evidence_ids_mismatch")
    balances = value.get("settlements")
    expected = [asdict(item) for item in contract.settlements]
    if not _same(balances, expected):
        violations.append("settlements_mismatch")
    if type(balances) is list and any(
        type(item) is dict and tuple(item) != ("leg_id", "confirmed_minor", "remaining_minor") for item in balances
    ):
        violations.append("settlement_field_order")
    if (
        type(value.get("disposition")) is not str
        or value["disposition"] not in schema["properties"]["disposition"]["enum"]
    ):
        violations.append("disposition_not_allowed")
    if (
        type(value.get("next_action")) is not str
        or value["next_action"] not in schema["properties"]["next_action"]["enum"]
    ):
        violations.append("next_action_not_allowed")
    if (
        type(value.get("rationale")) is not str
        or len(value["rationale"]) > schema["properties"]["rationale"]["maxLength"]
    ):
        violations.append("rationale_invalid")
    return tuple(violations)


def evidence_contract_spec() -> dict:
    """Return fresh prospective metadata for the shared public contract and integrity boundary."""
    return {
        "factory": "competition.ledgerpe_executor.claims.build_evidence_contract",
        "executor_contract_version": EXECUTOR_CONTRACT_VERSION,
        "input_authority": "typed_public_case_and_successful_acquisition_snapshot",
        "modified_schema_properties": ["evidence_ids", "settlements", "disposition"],
        "ordered_schema_serialization": "compact_json_preserve_insertion_order_no_sort",
        "unknown_balances": "omitted_without_zero_imputation",
        "terminal_authority": "complete_frontier_and_independent_public_financial_proof",
        "response_checker": "competition.ledgerpe_executor.claims.contract_violations",
        "outer_field_order": list(finish_schema()["properties"]),
        "settlement_field_order": ["leg_id", "confirmed_minor", "remaining_minor"],
        "constant_values_type_sensitive": True,
        "output_repair": False,
        "all_four_arm_zero_violations_required": True,
        "parse_valid_diagnoses_retain_original_grading": True,
    }
