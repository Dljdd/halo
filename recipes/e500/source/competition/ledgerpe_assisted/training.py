"""Strict transformation and reconstruction of assisted training trajectories."""

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import fields

from competition.ledgerpay.arithmetic_prompt import (
    ARITHMETIC_VERSION,
    CALCULATOR_INSTRUCTION,
    build_assisted_conversation,
)
from competition.ledgerpay.domain import Case, Diagnosis, Evidence, Flow, Leg, Lookup, NextAction, Observation, Source
from competition.ledgerpay.protocol import SYSTEM_PROMPT, build_conversation, parse_action
from competition.ledgerpay.training_alignment import case_splits, decision_rows, trajectory_case_id

REPRESENTATION = "ledgerpe-assisted-training-v1"
RATIONALE_RULE = "extract-first-complete-sentence-max160-no-contrast-tail-v1"
FINISH_FIELD_ORDER = ("action", "settlements", "disposition", "next_action", "evidence_ids", "rationale")


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _json(text: str):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            _need(key not in value, "Duplicate training JSON field")
            value[key] = item
        return value

    def nonfinite(_):
        raise ValueError("Nonfinite training JSON constant")

    return json.loads(text, object_pairs_hook=unique, parse_constant=nonfinite)


def _record(value: dict, cls) -> dict:
    _need(
        isinstance(value, dict) and set(value) == {field.name for field in fields(cls)}, "Visible record fields differ"
    )
    return dict(value)


def _lookup(value: dict) -> Lookup:
    row = _record(value, Lookup)
    row["source"] = Source(row["source"])
    return Lookup(**row)


def _evidence(value: dict) -> Evidence:
    row = _record(value, Evidence)
    row["source"] = Source(row["source"])
    return Evidence(**row)


def _trace(original: dict) -> tuple[Case, tuple[str, ...], tuple[Observation, ...]]:
    trajectory_case_id(original)
    messages = original["prompt"]
    payloads = [_json(message["content"]) for message in messages[1::2]]
    row = _record(payloads[0]["case"], Case)
    row["flow"] = Flow(row["flow"])
    row["legs"] = tuple(Leg(**_record(leg, Leg)) for leg in row["legs"])
    row["initial_evidence"] = tuple(_evidence(item) for item in row["initial_evidence"])
    row["visible_records"] = tuple(_lookup(item) for item in row["visible_records"])
    observations = []
    for payload in payloads[1:]:
        observed = _record(payload["observation"], Observation)
        observed["lookup"] = _lookup(observed["lookup"])
        observed["evidence"] = tuple(_evidence(item) for item in observed["evidence"])
        observations.append(Observation(**observed))
    return Case(**row), tuple(message["content"] for message in messages[2::2]), tuple(observations)


def _strip(row: dict) -> dict:
    _need(isinstance(row, dict) and set(row) == {"prompt"}, "Assisted rows contain only prompt messages")
    result = deepcopy(row)
    messages = result["prompt"]
    _need(isinstance(messages, list) and len(messages) >= 3, "Expected a complete assisted trajectory")
    _need(
        all(
            isinstance(message, dict) and set(message) == {"role", "content"} and isinstance(message["content"], str)
            for message in messages
        ),
        "Assisted messages must retain plain role and content fields",
    )
    _need(messages[0]["content"] == SYSTEM_PROMPT + CALCULATOR_INSTRUCTION, "Unknown assisted system instruction")
    messages[0]["content"] = SYSTEM_PROMPT
    for message in messages[1::2]:
        payload = _json(message["content"])
        _need(isinstance(payload, dict) and "arithmetic" in payload, "Missing declared arithmetic extension")
        suffix = ', "arithmetic": ' + json.dumps(payload["arithmetic"], sort_keys=True, allow_nan=False) + "}"
        _need(message["content"].endswith(suffix), "Arithmetic extension bytes differ from the declared serializer")
        message["content"] = message["content"][: -len(suffix)] + "}"
    return result


def assisted_trajectory_case_id(row: dict) -> str:
    """Strip only the declared extension, apply the original validator and rederive every byte."""
    original = _strip(row)
    case_id = trajectory_case_id(original)
    case, responses, observations = _trace(original)
    final = _json(responses[-1])
    _need(list(final) == list(FINISH_FIELD_ORDER), "Assisted finish field order differs")
    _need(final["rationale"] == compact_rationale(final["rationale"]), "Assisted rationale is not compact")
    _need(
        row == {"prompt": build_assisted_conversation(case, responses, observations)},
        "Assisted bytes do not match visible-prefix derivation",
    )
    return case_id


def compact_rationale(text: str) -> str:
    """Extract one complete teacher sentence; raise instead of truncating unsafe or oversized text."""
    _need(isinstance(text, str) and text == text.strip(), "Teacher rationale must be nonempty and unpadded")
    end = re.search(r"[.!?](?=\s|$)", text)
    _need(end is not None, "Teacher rationale lacks a complete first sentence")
    first, tail = text[: end.end()], text[end.end() :].strip()
    _need(
        len(first) <= 160 and any(character.isalpha() for character in first),
        "Complete teacher sentence exceeds the fixed bound",
    )
    _need(
        re.search(
            r"(?:^|[.!?]\s+)(?:however|but|except|unless|correction|actually|despite|nevertheless)\b", tail, re.I
        )
        is None,
        "Teacher rationale tail may qualify the extracted sentence",
    )
    return first


def transform_trajectory(original: dict) -> tuple[dict, dict]:
    """Assist a validated original teacher trace; preserve every action value except its final rationale."""
    original = deepcopy(original)
    case_id = trajectory_case_id(original)
    case, responses, observations = _trace(original)
    _need(
        original["prompt"] == build_conversation(case, responses, observations),
        "Original user-payload bytes require normalization",
    )
    final = parse_action(responses[-1])
    _need(
        isinstance(final, Diagnosis) and final.next_action != NextAction.RESUBMIT_PAYMENT,
        "Expected a safe complete finish target",
    )
    value = _json(responses[-1])
    original_rationale = value["rationale"]
    value["rationale"] = compact_rationale(original_rationale)
    target = json.dumps({name: value[name] for name in FINISH_FIELD_ORDER})
    _need(
        parse_action(target)
        == Diagnosis(final.disposition, final.evidence_ids, final.next_action, value["rationale"], final.settlements),
        "Finish values changed during transformation",
    )
    assisted = {"prompt": build_assisted_conversation(case, (*responses[:-1], target), observations)}
    _need(assisted_trajectory_case_id(assisted) == case_id, "Assisted case identity changed")
    audit = {
        "case_id": case_id,
        "original_row_sha256": _sha(_canonical(original)),
        "assisted_row_sha256": _sha(_canonical(assisted)),
        "original_rationale": original_rationale,
        "original_rationale_sha256": _sha(original_rationale.encode()),
        "compact_rationale_sha256": _sha(value["rationale"].encode()),
        "original_finish_sha256": _sha(responses[-1].encode()),
        "assisted_finish_sha256": _sha(target.encode()),
        "rationale_changed": original_rationale != value["rationale"],
    }
    return assisted, audit


def assisted_decision_rows(trajectory: dict) -> list[dict]:
    """Expand exactly the original validated decision boundaries with their assisted prefixes."""
    assisted_trajectory_case_id(trajectory)
    original_decisions = decision_rows(_strip(trajectory))
    return [{"prompt": deepcopy(trajectory["prompt"][: len(row["prompt"])])} for row in original_decisions]


def prepare_training(
    source: bytes, source_sha256: str, *, validation_cases: int = 128
) -> tuple[dict, dict[str, list[dict]], dict, bytes]:
    """Transform every pinned source case or fail the whole preparation, preserving the original seed42 split."""
    _need(_sha(source) == source_sha256, "Original teaching source SHA256 differs")
    originals = [_json(line) for line in source.decode().splitlines()]
    original_splits = case_splits(originals, validation_cases, 42)
    transformed, audits = {}, {}
    for row in originals:
        assisted, audit = transform_trajectory(row)
        transformed[audit["case_id"]] = assisted
        audits[audit["case_id"]] = audit
    assisted_source = b"".join(
        (json.dumps(transformed[trajectory_case_id(row)], sort_keys=True) + "\n").encode() for row in originals
    )
    splits, summaries = {}, {}
    for name, rows in original_splits.items():
        identifiers = [trajectory_case_id(row) for row in rows]
        assisted = [transformed[identifier] for identifier in identifiers]
        splits[name] = [decision for row in assisted for decision in assisted_decision_rows(row)]
        summaries[name] = {
            "case_ids": identifiers,
            "case_count": len(rows),
            "row_count": len(splits[name]),
            "source_row_sha256": {identifier: audits[identifier]["assisted_row_sha256"] for identifier in identifiers},
        }
    manifest = {
        "schema": 1,
        "representation": REPRESENTATION,
        "original_source_sha256": source_sha256,
        "source_sha256": _sha(assisted_source),
        "split_seed": 42,
        "validation_cases": validation_cases,
        "feature_version": ARITHMETIC_VERSION,
        "rationale_rule": RATIONALE_RULE,
        "final_field_order": list(FINISH_FIELD_ORDER),
        "splits": summaries,
    }
    return manifest, splits, {"schema": 1, "rationale_rule": RATIONALE_RULE, "cases": audits}, assisted_source
