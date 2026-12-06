"""Prepare case-grouped decision targets aligned with pinned non-thinking Gemma inference."""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, fields

from competition.ledgerpay.domain import Case, Diagnosis
from competition.ledgerpay.protocol import PROTOCOL_VERSION, SYSTEM_PROMPT, parse_action

PRISTINE_TEMPLATE_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
ASSISTANT_PREFIX = "<|turn>model\n<|channel>thought\n<channel|>"
_THINKING_BLOCK = """    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- endif -%}"""
_ALIGNED_BLOCK = """    {%- if thinking_text and thinking_gate -%}
        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}
    {%- elif role == 'model' and loop.last and not add_generation_prompt -%}
        {{- '<|channel>thought\\n<channel|>' -}}
    {%- endif -%}"""


def aligned_chat_template(original: str) -> str:
    """Change only a completed row's final assistant prefix; generation and history stay pristine."""
    if hashlib.sha256(original.encode()).hexdigest() != PRISTINE_TEMPLATE_SHA256:
        raise ValueError("Alignment requires the exact pinned Gemma chat template")
    if original.count(_THINKING_BLOCK) != 1:
        raise ValueError("Pinned Gemma thought-rendering block was not found exactly once")
    return original.replace(_THINKING_BLOCK, _ALIGNED_BLOCK, 1)


def trajectory_case_id(row: dict) -> str:
    """Validate the visible JSON-action trace without accepting references or hidden scenario fields."""
    if not isinstance(row, dict) or set(row) != {"prompt"}:
        raise ValueError("Training trajectory must contain only prompt messages")
    messages = row["prompt"]
    if not isinstance(messages, list) or len(messages) < 3 or len(messages) % 2 != 1:
        raise ValueError("Trajectory must end with an assistant action after a visible user message")
    for index, message in enumerate(messages):
        role = "system" if index == 0 else "user" if index % 2 else "assistant"
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] != role
            or not isinstance(message["content"], str)
        ):
            raise ValueError("Training messages must alternate plain user observations and assistant actions")
    if messages[0]["content"] != SYSTEM_PROMPT:
        raise ValueError("Training trajectory must use the current visible protocol prompt")
    initial = json.loads(messages[1]["content"])
    if not isinstance(initial, dict) or "case" not in initial or not isinstance(initial["case"], dict):
        raise ValueError("Initial user message must contain the visible case")
    if set(initial["case"]) != {field.name for field in fields(Case)}:
        raise ValueError("Initial case must contain only the visible Case contract")
    case_id, budget = initial["case"].get("case_id"), initial["case"].get("lookup_budget")
    if not isinstance(case_id, str) or not case_id or type(budget) is not int or budget < 0:
        raise ValueError("Visible case needs a nonempty ID and nonnegative lookup budget")
    used = 0
    for index in range(1, len(messages), 2):
        payload = json.loads(messages[index]["content"])
        field = "case" if index == 1 else "observation"
        if (
            not isinstance(payload, dict)
            or set(payload) != {field, "protocol_version", "lookups_used", "lookups_remaining", "must_finish"}
            or payload["protocol_version"] != PROTOCOL_VERSION
            or type(payload["lookups_used"]) is not int
            or payload["lookups_used"] != used
            or type(payload["lookups_remaining"]) is not int
            or payload["lookups_remaining"] != max(0, budget - used)
            or type(payload["must_finish"]) is not bool
            or payload["must_finish"] != (used >= budget)
        ):
            raise ValueError("Visible user messages must preserve protocol counters and contain no reference fields")
        action = parse_action(messages[index + 1]["content"])
        last = index + 1 == len(messages) - 1
        if isinstance(action, Diagnosis):
            if not last:
                raise ValueError("A finish action must end its trajectory")
        else:
            if last or used >= budget:
                raise ValueError("Lookup requires a subsequent actual observation within budget")
            next_payload = json.loads(messages[index + 2]["content"])
            observation = next_payload.get("observation") if isinstance(next_payload, dict) else None
            if (
                not isinstance(observation, dict)
                or set(observation) != {"lookup", "evidence", "error"}
                or observation.get("lookup") != asdict(action)
            ):
                raise ValueError("Observation lookup must match the preceding assistant action")
            used += 1
    return case_id


def case_splits(trajectories: list[dict], validation_cases: int, seed: int = 42) -> dict[str, list[dict]]:
    """Split whole cases before expansion; ordering is stable across input permutations."""
    if type(seed) is not int or type(validation_cases) is not int or not 0 < validation_cases < len(trajectories):
        raise ValueError("Split needs an integer seed and a positive proper subset of validation cases")
    cases = {trajectory_case_id(row): row for row in trajectories}
    if len(cases) != len(trajectories):
        raise ValueError("Each original training case must appear exactly once")
    ordered = sorted(cases, key=lambda case_id: (hashlib.sha256(f"{seed}:{case_id}".encode()).digest(), case_id))
    return {
        "train": [deepcopy(cases[case_id]) for case_id in ordered[validation_cases:]],
        "test": [deepcopy(cases[case_id]) for case_id in ordered[:validation_cases]],
    }


def decision_rows(trajectory: dict) -> list[dict]:
    """One target action per row; prior messages stay visible but receive no target loss."""
    trajectory_case_id(trajectory)
    return [
        {"prompt": deepcopy(trajectory["prompt"][: index + 1])} for index in range(2, len(trajectory["prompt"]), 2)
    ]
