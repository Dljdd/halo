"""Calculator-assisted prompts from visible cases and actual observation prefixes."""

import json
from collections.abc import Sequence
from copy import deepcopy

from .arithmetic_features import observed_arithmetic
from .domain import Case, Evidence, Leg, Lookup, Observation, Source
from .protocol import build_conversation, parse_action

ARITHMETIC_VERSION = 1
CALCULATOR_INSTRUCTION = """
Calculator-assisted input version 1: each user message includes arithmetic derived only
from the case and observations disclosed up to that message. These are computed aids,
not new evidence or a decision. A known balance uses integer minor units; unknown or
conflicting balances use null, which does not mean zero. Proof IDs refer to the original
observed evidence only. Do not cite the arithmetic object, a group, or an issue as evidence.
Choose the disposition and next action from the observed case. The action schema is unchanged.
"""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _evidence(case: Case, item: Evidence, lookup: Lookup | None = None) -> None:
    _require(isinstance(item, Evidence), "Expected a disclosed Evidence record")
    _require(
        isinstance(item.source, Source)
        and all(isinstance(value, str) and value for value in (item.evidence_id, item.record_id, item.leg_id))
        and item.leg_id in {leg.leg_id for leg in case.legs}
        and type(item.observed_at) is int
        and item.observed_at <= case.as_of,
        "Evidence exceeds the visible case scope",
    )
    _require(
        isinstance(item.facts, dict)
        and all(isinstance(key, str) and type(value) in (str, int, bool) for key, value in item.facts.items()),
        "Evidence facts must use the visible scalar contract",
    )
    if lookup is not None:
        _require(Lookup(item.source, item.record_id) == lookup, "Observation contains another record's evidence")


def _validate_prefix(case: Case, responses: tuple[str, ...], observations: tuple[Observation, ...]) -> None:
    _require(
        isinstance(case, Case)
        and type(case.as_of) is int
        and type(case.lookup_budget) is int
        and case.lookup_budget >= 0
        and all(isinstance(leg, Leg) for leg in case.legs)
        and len({leg.leg_id for leg in case.legs}) == len(case.legs),
        "Expected a Case with unique legs and a nonnegative integer lookup budget",
    )
    _require(
        len(responses) in {len(observations), len(observations) + 1},
        "Every observation requires one preceding response",
    )
    _require(all(isinstance(response, str) for response in responses), "Responses must preserve raw text")
    _require(
        all(
            isinstance(lookup, Lookup)
            and isinstance(lookup.source, Source)
            and isinstance(lookup.record_id, str)
            and lookup.record_id
            for lookup in case.visible_records
        ),
        "Visible record references must be typed lookups",
    )
    for item in case.initial_evidence:
        _evidence(case, item)
    for index, observation in enumerate(observations):
        _require(isinstance(observation, Observation), "Expected an actual Observation")
        _require(
            isinstance(observation.lookup, Lookup) and isinstance(observation.lookup.source, Source),
            "Observation must retain its typed lookup",
        )
        lookup = parse_action(responses[index])
        _require(isinstance(lookup, Lookup) and lookup == observation.lookup, "Response and observation lookup differ")
        expected_error = (
            "lookup_budget_exhausted"
            if index >= case.lookup_budget
            else "unknown_record"
            if lookup not in case.visible_records
            else None
        )
        _require(observation.error == expected_error, "Observation error disagrees with visibility or budget")
        _require(expected_error is None or not observation.evidence, "Errored observations cannot disclose evidence")
        for item in observation.evidence:
            _evidence(case, item, lookup)
    if len(responses) > len(observations):
        parse_action(responses[-1])


def _payload(case: Case, prefix: tuple[Observation, ...]) -> dict:
    calculated = observed_arithmetic(case, observations=prefix)
    visible = {item.evidence_id for item in case.initial_evidence}
    visible.update(item.evidence_id for observation in prefix for item in observation.evidence)
    legs = []
    for leg in calculated.legs:
        blocked = any(issue.blocking for issue in leg.issues)
        known = not blocked and leg.confirmed_minor is not None and leg.remaining_minor is not None
        transfers = []
        if known:
            for transfer in leg.transfers:
                _require(set(transfer.evidence_ids) <= visible, "Calculator referenced undisclosed evidence")
                transfers.append({"amount_minor": transfer.amount_minor, "proof_ids": list(transfer.evidence_ids)})
        legs.append(
            {
                "leg_id": leg.leg_id,
                "gross_minor": leg.gross_minor,
                "fee_minor": leg.fee_minor,
                "net_minor": leg.net_minor,
                "balance_status": "known" if known else "conflict" if blocked else "unknown",
                "confirmed_minor": leg.confirmed_minor if known else None,
                "remaining_minor": leg.remaining_minor if known else None,
                "transfers": transfers,
                "issues": sorted({issue.code for issue in leg.issues}),
            }
        )
    return {
        "version": ARITHMETIC_VERSION,
        "legs": legs,
        "issues": sorted({issue.code for issue in calculated.issues}),
    }


def build_assisted_conversation(
    case: Case, responses: Sequence[str] = (), observations: Sequence[Observation] = ()
) -> list[dict[str, str]]:
    """Extend visible messages without altering raw actions; reject non-session-shaped prefixes.

    The caller supplies actual session observations, not evaluator/store records.
    Agreement and scope checks cannot attest an external object's transport origin.
    """
    case, responses, observations = deepcopy((case, tuple(responses), tuple(observations)))
    _validate_prefix(case, responses, observations)
    messages = build_conversation(case, responses, observations)
    messages[0]["content"] += CALCULATOR_INSTRUCTION
    for index in range(len(observations) + 1):
        message = messages[1 + 2 * index]
        extension = json.dumps(_payload(case, observations[:index]), sort_keys=True)
        # Appending one member leaves every original user-payload byte intact.
        message["content"] = message["content"][:-1] + ', "arithmetic": ' + extension + "}"
    return messages
