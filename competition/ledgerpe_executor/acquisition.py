"""Acquire a fresh session's public frontier without inferring a diagnosis.

Snapshot failure_type records preflight failures without inventing an attempted
lookup. Attempt raw_return retains the actual returned object, including rejected
observations. Serialized opaque objects are explicitly unsupported, never evidence.
"""

import base64
import math
from copy import deepcopy
from dataclasses import dataclass, fields
from enum import Enum

from competition.ledgerpay.domain import Case, Evidence, Flow, Leg, Lookup, Observation, Source
from competition.ledgerpay.investigation import InvestigationSession


@dataclass(frozen=True)
class AcquisitionAttempt:
    actor: str
    ordinal: int
    lookup: Lookup
    raw_return: object
    failure_type: str | None = None


@dataclass(frozen=True)
class AcquisitionSnapshot:
    case: Case
    attempts: tuple[AcquisitionAttempt, ...]
    unread: tuple[Lookup, ...]
    all_disclosed_records_queried: bool
    failure_type: str | None = None

    @property
    def failed(self) -> bool:
        return self.failure_type is not None or any(item.failure_type is not None for item in self.attempts)

    @property
    def observations(self) -> tuple[Observation, ...]:
        return deepcopy(tuple(item.raw_return for item in self.attempts if item.failure_type is None))


class _AcquisitionFailure(ValueError):
    """A fixed safe validator code, separate from external exception messages."""


def _require(value: bool, reason: str) -> None:
    if not value:
        raise _AcquisitionFailure(reason)


def _type_name(value: object) -> str:
    cls = type(value)
    return cls.__name__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__qualname__}"


def _json_value(value: object, depth: int = 0) -> object:
    """Preserve JSON-representable malformed values without repr or arbitrary hooks."""
    if depth > 32:
        return {"type": _type_name(value), "value": None, "unsupported": True}
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if type(value) is bytes:
        return {"type": "bytes", "base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, Enum):
        return _json_value(value.value, depth + 1)
    if type(value) in (Case, Leg, Lookup, Evidence, Observation):
        return {field.name: _json_value(getattr(value, field.name), depth + 1) for field in fields(value)}
    if type(value) in (tuple, list):
        return [_json_value(item, depth + 1) for item in value]
    if type(value) is dict and all(type(key) is str for key in value):
        return {key: _json_value(item, depth + 1) for key, item in value.items()}
    return {"type": _type_name(value), "value": None, "unsupported": True}


def _raw_return(value: object) -> dict:
    rendered = _json_value(value)
    representable = (
        value is None
        or type(value) in (str, bool, int, bytes, tuple, list, Case, Leg, Lookup, Evidence, Observation)
        or (type(value) is float and math.isfinite(value))
        or isinstance(value, Enum)
        or (type(value) is dict and all(type(key) is str for key in value))
    )
    if representable:
        return {"type": "Observation" if type(value) is Observation else _type_name(value), "value": rendered}
    return rendered


def _case(case: Case) -> None:
    _require(
        type(case) is Case
        and isinstance(case.flow, Flow)
        and all(type(value) is str and value for value in (case.case_id, case.order_id))
        and type(case.as_of) is int
        and type(case.lookup_budget) is int
        and 0 <= case.lookup_budget <= 2,
        "invalid_case",
    )
    _require(
        type(case.legs) is tuple
        and case.legs
        and all(type(leg) is Leg for leg in case.legs)
        and len({leg.leg_id for leg in case.legs}) == len(case.legs)
        and all(
            all(type(value) is str and value for value in (leg.leg_id, leg.kind, leg.asset, leg.network))
            and type(leg.amount_minor) is int
            and type(leg.fee_minor) is int
            and 0 <= leg.fee_minor <= leg.amount_minor
            for leg in case.legs
        ),
        "invalid_legs",
    )
    _require(
        type(case.visible_records) is tuple
        and all(
            type(ref) is Lookup and isinstance(ref.source, Source) and type(ref.record_id) is str and ref.record_id
            for ref in case.visible_records
        )
        and len(set(case.visible_records)) == len(case.visible_records),
        "invalid_disclosed_references",
    )


def _same(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same(value, right[key]) for key, value in left.items())
    if type(left) is list:
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _evidence(case: Case, item: Evidence, seen: dict, lookup: Lookup | None = None) -> None:
    _require(
        type(item) is Evidence
        and isinstance(item.source, Source)
        and all(type(value) is str and value for value in (item.evidence_id, item.record_id, item.leg_id))
        and Lookup(item.source, item.record_id) in case.visible_records
        and (lookup is None or Lookup(item.source, item.record_id) == lookup)
        and item.leg_id in {leg.leg_id for leg in case.legs}
        and type(item.observed_at) is int
        and item.observed_at <= case.as_of,
        "evidence_scope_or_time",
    )
    _require(
        type(item.facts) is dict
        and all(type(key) is str and type(value) in (str, int, bool) for key, value in item.facts.items()),
        "evidence_scalar_types",
    )
    encoded = _json_value(item)
    previous = seen.get(item.evidence_id)
    # Python equality would equate True and 1; compare values and types explicitly.
    _require(previous is None or _same(previous, encoded), "evidence_id_changed")
    seen[item.evidence_id] = encoded


def acquire(session: InvestigationSession) -> AcquisitionSnapshot:
    """Query each disclosed reference once in public order, within a fresh budget.

    Only public session properties and lookup are used. Coverage means all
    disclosed references were queried successfully, never financial completeness.
    Any rejected return or exception stops acquisition and remains an audit attempt.
    """
    if not isinstance(session, InvestigationSession):
        raise TypeError("An actual InvestigationSession is required")
    case = deepcopy(session.case)
    if (
        type(session.lookup_count) is not int
        or session.lookup_count != 0
        or type(session.observations) is not tuple
        or session.observations
        or type(session.budget_violations) is not int
        or session.budget_violations != 0
    ):
        return AcquisitionSnapshot(case, (), case.visible_records, False, "session_not_fresh")
    seen = {}
    try:
        _case(case)
        _require(type(case.initial_evidence) is tuple, "invalid_initial_evidence")
        for item in case.initial_evidence:
            _evidence(case, item, seen)
    except _AcquisitionFailure as exc:
        return AcquisitionSnapshot(case, (), case.visible_records, False, str(exc))
    except Exception as exc:
        return AcquisitionSnapshot(
            case, (), case.visible_records, False, "case_validation_exception:" + _type_name(exc)
        )
    attempts = []
    for lookup in case.visible_records[: case.lookup_budget]:
        raw = None
        failure = None
        try:
            raw = session.lookup(lookup)
        except Exception as exc:
            failure = "lookup_exception:" + _type_name(exc)
        else:
            try:
                _require(
                    type(raw) is Observation
                    and type(raw.lookup) is Lookup
                    and isinstance(raw.lookup.source, Source)
                    and type(raw.lookup.record_id) is str
                    and raw.lookup == lookup,
                    "observation_identity",
                )
                _require(raw.error is None and type(raw.evidence) is tuple, "observation_error_or_shape")
                for item in raw.evidence:
                    _evidence(case, item, seen, lookup)
                _require(
                    type(session.lookup_count) is int
                    and session.lookup_count == len(attempts) + 1
                    and type(session.observations) is tuple
                    and len(session.observations) == len(attempts) + 1
                    and type(session.budget_violations) is int
                    and session.budget_violations == 0,
                    "session_accounting_changed",
                )
                _require(
                    _same(_json_value(session.observations[-1]), _json_value(raw)),
                    "return_differs_from_session_observation",
                )
            except _AcquisitionFailure as exc:
                failure = str(exc)
            except Exception as exc:
                failure = "observation_validation_exception:" + _type_name(exc)
        attempts.append(AcquisitionAttempt("executor", len(attempts) + 1, lookup, raw, failure))
        if failure is not None:
            break
    attempted = {item.lookup for item in attempts}
    unread = tuple(ref for ref in case.visible_records if ref not in attempted)
    covered = not unread and all(item.failure_type is None for item in attempts)
    return AcquisitionSnapshot(case, tuple(attempts), unread, covered)


def serialize_snapshot(snapshot: AcquisitionSnapshot) -> dict:
    """Return actor-attributed JSON-safe audit data, never a replacement observation."""
    return {
        "case": _json_value(snapshot.case),
        "attempts": [
            {
                "actor": item.actor,
                "ordinal": item.ordinal,
                "lookup": _json_value(item.lookup),
                "raw_return": _raw_return(item.raw_return),
                "failure_type": item.failure_type,
            }
            for item in snapshot.attempts
        ],
        "unread": [_json_value(ref) for ref in snapshot.unread],
        "all_disclosed_records_queried": snapshot.all_disclosed_records_queried,
        "failure_type": snapshot.failure_type,
    }
