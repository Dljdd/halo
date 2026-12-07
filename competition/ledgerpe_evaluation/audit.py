"""Audit structural separation using sealed historical normalization and visible evidence only."""

import hashlib
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.compositional_freeze import causal_signature

_normalizer_path = (
    Path(__file__).parents[1] / "artifacts/ledgerpay-primitive-curriculum-62001-audit/semantic_structure.py"
)
if (
    hashlib.sha256(_normalizer_path.read_bytes()).hexdigest()
    != "aa7e39f38d4906166f65e246b45bbaecb36b8adb00dff8037052c31ab7e5afd6"
):
    raise ValueError("Historical nuisance normalization changed")
_spec = importlib.util.spec_from_file_location("sealed_recordwise_normalization", _normalizer_path)
_normalizer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_normalizer)


ID_FIELDS = frozenset({"case_id", "order_id", "leg_id", "record_id", "evidence_id", "transfer_id"})
MONEY_FIELDS = frozenset({"amount_minor", "fee_minor", "confirmed_minor", "remaining_minor", "expected_net_minor"})


def _observable(row: dict) -> dict:
    case = row["case"]
    legs = {leg["leg_id"] for leg in case["legs"]}
    records = {(item["source"], item["record_id"]) for item in case["visible_records"]}
    rows = [
        item
        for item in row.get("evidence_store", [])
        if item["observed_at"] <= case["as_of"]
        and item["leg_id"] in legs
        and (item["source"], item["record_id"]) in records
    ]
    return {"case": case, "evidence_store": rows}


def visible(row: dict) -> list[dict]:
    """Discard references and answers before extracting any comparison features."""
    if "scenario" in row:
        row = row["scenario"]
    if "case" in row:
        return [_observable({"case": row["case"], "evidence_store": row.get("evidence_store", [])})]
    messages = row.get("prompt", [])
    case, evidence = None, []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        try:
            payload = json.loads(message["content"])
        except (KeyError, ValueError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        case = payload.get("case", case)
        observation = payload.get("observation", {})
        if isinstance(observation, dict):
            evidence.extend(observation.get("evidence", []))
    return [_observable({"case": case, "evidence_store": evidence})] if case is not None else []


def _identifiers(row):
    found = set()
    if isinstance(row, dict):
        for key, value in row.items():
            if key in ID_FIELDS and isinstance(value, str):
                found.add(value)
            found.update(_identifiers(value))
    elif isinstance(row, (tuple, list)):
        for value in row:
            found.update(_identifiers(value))
    return found


def _numeric_signature(row):
    money = []

    def collect(value):
        if isinstance(value, dict):
            for name, item in value.items():
                if name in MONEY_FIELDS and type(item) is int:
                    money.append((name, item))
                collect(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                collect(item)

    collect(row)
    raw = json.dumps({"structure": _normalizer.signature(row), "money": sorted(money)}, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def compare(scenarios, prior: list[dict], *, require_structure: bool) -> dict:
    current = [visible(asdict(row))[0] for row in scenarios]
    previous = [item for row in prior for item in visible(row)]
    current_ids = _identifiers(current)
    prior_ids = _identifiers(previous)
    exact = len(current_ids.intersection(prior_ids))
    numeric = len(
        {_numeric_signature(row) for row in current}.intersection(_numeric_signature(row) for row in previous)
    )
    causal = len({causal_signature(row) for row in current}.intersection(causal_signature(row) for row in previous))
    recordwise = len(
        {_normalizer.signature(row) for row in current}.intersection(_normalizer.signature(row) for row in previous)
    )
    return {
        "passed": not exact and not numeric and (not require_structure or not causal and not recordwise),
        "prior_records": len(previous),
        "prior_unique_cases": len({row["case"]["case_id"] for row in previous}),
        "identifier_intersections": exact,
        "full_numeric_structure_intersections": numeric,
        "causal_structure_intersections": causal,
        "recordwise_structure_intersections": recordwise,
        "structure_required": require_structure,
        "scope": "Symmetric supplied-data normalization; not a proof of arbitrary semantic or pretraining disjointness.",
    }


def compare_file(scenarios, path: Path, *, require_structure: bool) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32 * 1024**2:
        raise ValueError("Audit input must be a bounded regular file")
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line]
    return {
        "name": path.name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        **compare(scenarios, rows, require_structure=require_structure),
    }
