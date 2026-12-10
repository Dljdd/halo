"""One fixed finish-action schema, independent of cases, evidence and answers."""

from competition.ledgerpay.domain import Disposition, NextAction


def finish_schema() -> dict:
    """Return a fresh global schema; native parsing and semantic grading remain required."""
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "const": "finish"},
            "settlements": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "leg_id": {"type": "string", "minLength": 1},
                        "confirmed_minor": {"type": "integer", "minimum": 0},
                        "remaining_minor": {"type": "integer", "minimum": 0},
                    },
                    "required": ["leg_id", "confirmed_minor", "remaining_minor"],
                    "additionalProperties": False,
                },
            },
            "disposition": {"type": "string", "enum": [item.value for item in Disposition]},
            "next_action": {"type": "string", "enum": [item.value for item in NextAction]},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "rationale": {"type": "string", "maxLength": 160},
        },
        "required": ["action", "settlements", "disposition", "next_action", "evidence_ids", "rationale"],
        "additionalProperties": False,
    }
