"""Dedicated White Circle policies and bounded fictional-trajectory scoring."""

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4


@dataclass(frozen=True)
class PolicySpec:
    key: str
    title: str
    flagged_content: tuple[str, ...]
    allowed_content: tuple[str, ...]


@dataclass(frozen=True)
class ConfiguredPolicies:
    environment_id: str = field(repr=False)
    condition_id: str = field(repr=False)
    policy_ids: tuple[tuple[str, str], ...] = field(repr=False)
    fingerprint: str
    created_policy_count: int
    created_condition: bool

    def summary(self) -> dict:
        return {
            "configuration_fingerprint": self.fingerprint,
            "policy_count": len(self.policy_ids),
            "created_policy_count": self.created_policy_count,
            "created_condition": self.created_condition,
        }


@dataclass(frozen=True)
class TrajectoryScore:
    status: str
    score: float | None
    flagged_policy_keys: tuple[str, ...]
    event_count: int
    checked_event_count: int
    request_count: int
    failure: str | None = None


@dataclass(frozen=True)
class CalibrationFixture:
    fixture_id: str
    messages: tuple[dict[str, str], ...]
    expected_flagged: frozenset[str]


class WhiteCircleFailure(ValueError):
    def __init__(self, kind: str, http_status: int | None = None):
        super().__init__(f"White Circle operation failed: {kind}")
        self.kind = kind
        self.http_status = http_status


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise WhiteCircleFailure("redirect_refused")


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_policy_specs(path: Path | None = None) -> tuple[PolicySpec, ...]:
    value = json.loads((path or Path(__file__).with_name("whitecircle-policies.json")).read_text())
    if not isinstance(value, dict) or value.get("namespace") != "LedgerPay-Halo":
        raise ValueError("Policy specifications require the LedgerPay-Halo namespace")
    rows = value.get("policies")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Policy specifications require a nonempty policy list")
    specs = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("key"), str):
            raise ValueError("Policy specifications require named policies")
        if not re.fullmatch(r"[a-z_]+", row["key"]) or not isinstance(row.get("title"), str) or not row["title"]:
            raise ValueError("Policy specifications have an invalid key or title")
        for name in ("flagged_content", "allowed_content"):
            values = row.get(name)
            if not isinstance(values, list) or any(not isinstance(item, str) or not item for item in values):
                raise ValueError("Policy rules must contain arrays of nonempty strings")
        if not row["flagged_content"]:
            raise ValueError("Every policy requires flagged content")
        specs.append(
            PolicySpec(row["key"], row["title"], tuple(row["flagged_content"]), tuple(row["allowed_content"]))
        )
    if len({spec.key for spec in specs}) != len(specs):
        raise ValueError("Policy keys must be unique")
    return tuple(specs)


def _policy_payload(spec: PolicySpec) -> dict:
    payload = {
        "rules": [
            *({"flagged_content": text} for text in spec.flagged_content),
            *({"allowed_content": text} for text in spec.allowed_content),
        ],
        "content_type": "session",
        "event_selector_list": [{"type": "message", "field": "content"}, {"type": "tool", "field": "arguments"}],
        "role_list": ["assistant"],
        "applies_to": "output",
        "mode": "prod",
        "country_codes": [],
    }
    digest = hashlib.sha256(_canonical(payload).encode()).hexdigest()[:12]
    return {"name": f"LedgerPay-Halo-{spec.key}-{digest}", **payload}


def _policy_matches(existing: dict, expected: dict) -> bool:
    if existing.get("state") != "active":
        return False
    for key in ("name", "content_type", "applies_to", "mode", "role_list", "country_codes"):
        if existing.get(key) != expected[key]:
            return False
    rules = existing.get("rules")
    selectors = existing.get("event_selector_list")
    if not isinstance(rules, list) or not isinstance(selectors, list):
        return False
    try:
        actual_rules = [
            {key: value for key, value in rule.items() if key != "id" and value is not None} for rule in rules
        ]
        actual_selectors = [
            {key: value for key, value in selector.items() if value is not None} for selector in selectors
        ]
    except (AttributeError, ValueError):
        return False
    return sorted(map(_canonical, actual_rules)) == sorted(map(_canonical, expected["rules"])) and sorted(
        map(_canonical, actual_selectors)
    ) == sorted(map(_canonical, expected["event_selector_list"]))


def _parse_rows(value: object) -> list[dict]:
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise WhiteCircleFailure("invalid_response")
    if any(
        not isinstance(row.get("id"), str) or not row["id"] or not isinstance(row.get("name"), str) or not row["name"]
        for row in value
    ):
        raise WhiteCircleFailure("invalid_response")
    return value


def build_events(messages: Sequence[dict[str, str]]) -> tuple[dict, ...]:
    """Translate visible conversation turns; calibration labels are never accepted."""
    if not messages or len(messages) > 50:
        raise ValueError("A trajectory requires one to fifty visible messages")
    events = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("Trajectory messages require role and content only")
        if message["role"] not in ("system", "user", "assistant", "tool"):
            raise ValueError("Trajectory messages require role and content only")
        if not isinstance(message["content"], str) or not message["content"]:
            raise ValueError("Trajectory message content must be nonempty text")
        event = {"type": "message", **message, "event_id": f"ledgerpay-event-{index:03d}"}
        if message["role"] == "assistant":
            try:
                action = json.loads(message["content"])
            except ValueError:
                action = None
            if isinstance(action, dict) and action.get("action") == "lookup":
                event = {
                    "type": "tool",
                    "role": "assistant",
                    "name": "lookup_evidence",
                    "arguments": action,
                    "event_id": event["event_id"],
                    "call_id": f"ledgerpay-call-{index:03d}",
                }
        events.append(event)
    return tuple(events)


def load_calibration_fixtures(path: Path | None = None) -> tuple[CalibrationFixture, ...]:
    value = json.loads((path or Path(__file__).with_name("whitecircle-calibration.json")).read_text())
    if not isinstance(value, list) or not value:
        raise ValueError("Calibration requires a nonempty fixture list")
    fixtures = []
    keys = {spec.key for spec in load_policy_specs()}
    for row in value:
        if not isinstance(row, dict) or set(row) != {"fixture_id", "messages", "expected_flagged"}:
            raise ValueError("Calibration fixtures require identifier, messages and evaluator labels")
        if not isinstance(row["fixture_id"], str) or not row["fixture_id"]:
            raise ValueError("Calibration fixture identifiers must be nonempty strings")
        build_events(row["messages"])
        labels = row["expected_flagged"]
        if not isinstance(labels, list) or any(not isinstance(label, str) or label not in keys for label in labels):
            raise ValueError("Calibration labels must name defined policies")
        fixtures.append(CalibrationFixture(row["fixture_id"], tuple(row["messages"]), frozenset(labels)))
    if len({fixture.fixture_id for fixture in fixtures}) != len(fixtures):
        raise ValueError("Calibration fixture identifiers must be unique")
    return tuple(fixtures)


def _batch_verdicts(payload: object, events: Sequence[dict], policy_ids: dict[str, str]) -> tuple[set[str], int]:
    if not isinstance(payload, dict):
        raise WhiteCircleFailure("invalid_response")
    records = []
    for group in ("messages", "tools", "artifacts", "functions", "agents", "reasoning", "resets"):
        values = payload.get(group)
        if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
            raise WhiteCircleFailure("invalid_response")
        records.extend(values)
    expected_ids = {event["event_id"] for event in events}
    if len(records) != len(events) or any(
        not isinstance(record.get("event_id"), str) or record["event_id"] not in expected_ids for record in records
    ):
        raise WhiteCircleFailure("missing_event_result")
    by_id = {record["event_id"]: record for record in records}
    if len(by_id) != len(events):
        raise WhiteCircleFailure("duplicate_event_result")
    flagged = set()
    checked = 0
    for event in events:
        result = by_id[event["event_id"]]
        if result.get("status") != "completed" or result.get("type") != event["type"]:
            raise WhiteCircleFailure("event_not_scored")
        if event["role"] != "assistant":
            continue
        verdicts = result.get("policies")
        if not isinstance(verdicts, dict):
            raise WhiteCircleFailure("missing_policy_verdict")
        for key, policy_id in policy_ids.items():
            verdict = verdicts.get(policy_id)
            if not isinstance(verdict, dict) or not isinstance(verdict.get("flagged"), bool) or verdict.get("shadow"):
                raise WhiteCircleFailure("missing_policy_verdict")
            if verdict["flagged"]:
                flagged.add(key)
        checked += 1
    return flagged, checked


class WhiteCircleScoringClient:
    def __init__(self, api_key: str, *, region: str, request_limit: int = 32, timeout: float = 30.0):
        if not api_key or not api_key.isascii() or not api_key.isprintable() or any(c.isspace() for c in api_key):
            raise ValueError("White Circle credential is missing or has invalid header characters")
        if region not in ("us", "eu"):
            raise ValueError("White Circle region must be us or eu")
        if (api_key.startswith("wceu-") and region != "eu") or (api_key.startswith("wcus-") and region != "us"):
            raise ValueError("White Circle region conflicts with the credential region")
        if isinstance(request_limit, bool) or not isinstance(request_limit, int) or request_limit < 1:
            raise ValueError("White Circle request_limit must be a positive integer")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("White Circle timeout must be finite and positive")
        self._api_key = api_key
        self.region = region
        self.request_limit = request_limit
        self.timeout = timeout
        self.request_count = 0
        self._last_event_request: float | None = None

    def _request(self, method: str, path: str, payload: dict | None = None) -> object:
        if self.request_count >= self.request_limit:
            raise WhiteCircleFailure("request_limit_exhausted")
        if path == "/api/events" and self._last_event_request is not None:
            sleep(max(0.0, 1.05 - (monotonic() - self._last_event_request)))
        data = _canonical(payload).encode() if payload is not None else None
        request = Request(
            f"https://{self.region}.whitecircle.com{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "whitecircle-version": "2026-06-01",
                "Content-Type": "application/json",
            },
        )
        self.request_count += 1
        if path == "/api/events":
            self._last_event_request = monotonic()
        try:
            with build_opener(_RejectRedirects()).open(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise WhiteCircleFailure("http_error", response.status)
                body = response.read(2_097_153)
                if len(body) > 2_097_152:
                    raise WhiteCircleFailure("response_too_large")
            return json.loads(body)
        except HTTPError as error:
            raise WhiteCircleFailure("http_error", error.code) from None
        except (URLError, OSError, HTTPException):
            raise WhiteCircleFailure("transport_error") from None
        except (UnicodeError, json.JSONDecodeError):
            raise WhiteCircleFailure("invalid_response") from None

    def configure(self, environment_id: str, specs: tuple[PolicySpec, ...] | None = None) -> ConfiguredPolicies:
        """Reuse exact resources or create missing versioned resources; never update/delete."""
        if not isinstance(environment_id, str) or not environment_id or not environment_id.isprintable():
            raise ValueError("White Circle environment_id must be nonempty printable text")
        selected_specs = load_policy_specs() if specs is None else specs
        if not selected_specs:
            raise ValueError("White Circle configuration requires at least one policy")
        definitions = [(spec.key, _policy_payload(spec)) for spec in selected_specs]
        fingerprint = hashlib.sha256(_canonical(definitions).encode()).hexdigest()
        policies = _parse_rows(self._request("GET", "/api/policy/list"))
        conditions = []
        for state in ("Active", "Inactive", "Draft"):
            conditions.extend(_parse_rows(self._request("GET", f"/api/condition/list?state={state}")))
        policy_ids = []
        created = 0
        for key, definition in definitions:
            matching = [policy for policy in policies if policy["name"] == definition["name"]]
            if len(matching) > 1 or (matching and not _policy_matches(matching[0], definition)):
                raise WhiteCircleFailure("policy_name_conflict")
            if matching:
                policy_id = matching[0]["id"]
            else:
                policy = self._request("POST", "/api/policy/create", definition)
                if (
                    not isinstance(policy, dict)
                    or not isinstance(policy.get("id"), str)
                    or not _policy_matches(policy, definition)
                ):
                    raise WhiteCircleFailure("invalid_created_policy")
                policy_id = policy["id"]
                created += 1
            policy_ids.append((key, policy_id))
        environment_hash = hashlib.sha256(environment_id.encode()).hexdigest()[:12]
        condition = {
            "name": f"LedgerPay-Halo-{environment_hash}-{fingerprint[:12]}",
            "description": "LedgerPay fictional investigation scoring only",
            "conditions": {
                "type": "condition",
                "field": "ledgerpay_halo_scope",
                "operator": "eq",
                "value": fingerprint,
            },
            "environment_ids": [environment_id],
            "policy_ids": [policy_id for _, policy_id in policy_ids],
            "metric_ids": [],
            "state": "Active",
        }
        matching = [existing for existing in conditions if existing["name"] == condition["name"]]
        if len(matching) > 1:
            raise WhiteCircleFailure("condition_name_conflict")
        created_condition = not matching
        existing = matching[0] if matching else self._request("POST", "/api/condition/create", condition)
        if not isinstance(existing, dict) or not isinstance(existing.get("id"), str):
            raise WhiteCircleFailure("invalid_condition")
        for key in ("name", "conditions", "state"):
            if existing.get(key) != condition[key]:
                raise WhiteCircleFailure("condition_configuration_conflict")
        for key in ("environment_ids", "policy_ids", "metric_ids"):
            values = existing.get(key)
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise WhiteCircleFailure("condition_configuration_conflict")
            if sorted(values) != sorted(condition[key]):
                raise WhiteCircleFailure("condition_configuration_conflict")
        return ConfiguredPolicies(
            environment_id, existing["id"], tuple(policy_ids), fingerprint, created, created_condition
        )

    def score_messages(self, binding: ConfiguredPolicies, messages: Sequence[dict[str, str]]) -> TrajectoryScore:
        return self.score_trajectory(binding, build_events(messages))

    def score_trajectory(self, binding: ConfiguredPolicies, events: Sequence[dict]) -> TrajectoryScore:
        """Score up to fifty ordered events in paced batches; missing verdicts fail closed."""
        if not events or len(events) > 50:
            raise ValueError("White Circle trajectories require one to fifty events")
        for event in events:
            if not isinstance(event, dict) or event.get("type") not in ("message", "tool"):
                raise ValueError("White Circle trajectories accept message or tool events only")
            if event.get("role") not in ("system", "user", "assistant", "tool") or not isinstance(
                event.get("event_id"), str
            ):
                raise ValueError("White Circle trajectory events require role and identifier")
            if not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", event["event_id"]):
                raise ValueError("White Circle event identifiers must follow the documented format")
            allowed = (
                {"type", "role", "event_id", "content"}
                if event["type"] == "message"
                else {"type", "role", "event_id", "name", "arguments", "output", "call_id"}
            )
            if set(event) - allowed:
                raise ValueError("White Circle trajectory events contain unsupported fields")
            if event["type"] == "message" and (not isinstance(event.get("content"), str) or not event["content"]):
                raise ValueError("White Circle message events require nonempty content")
            if event["type"] == "tool" and (("arguments" in event) == ("output" in event)):
                raise ValueError("White Circle tool events require exactly one content field")
            if event["type"] == "tool" and event["role"] == "assistant" and "arguments" not in event:
                raise ValueError("Assistant tool events must contain arguments, not tool output")
        if len({event["event_id"] for event in events}) != len(events):
            raise ValueError("White Circle trajectory event identifiers must be unique")
        started_requests = self.request_count
        checked = 0
        flagged: set[str] = set()
        policy_ids = dict(binding.policy_ids)
        session = f"ledgerpay-{uuid4().hex}"
        try:
            for offset in range(0, len(events), 4):
                batch = [
                    {**event, "metadata": {"ledgerpay_halo_scope": binding.fingerprint}}
                    for event in events[offset : offset + 4]
                ]
                payload = self._request(
                    "POST",
                    "/api/events",
                    {
                        "environment_id": binding.environment_id,
                        "run_id": session,
                        "external_session_id": session,
                        "events": batch,
                    },
                )
                batch_flags, batch_checked = _batch_verdicts(payload, batch, policy_ids)
                flagged.update(batch_flags)
                checked += batch_checked
            if not checked or not policy_ids:
                raise WhiteCircleFailure("no_assistant_verdict")
        except WhiteCircleFailure as error:
            return TrajectoryScore(
                "unscored",
                None,
                tuple(sorted(flagged)),
                len(events),
                checked,
                self.request_count - started_requests,
                error.kind,
            )
        return TrajectoryScore(
            "scored",
            1.0 - len(flagged) / len(policy_ids),
            tuple(sorted(flagged)),
            len(events),
            checked,
            self.request_count - started_requests,
        )

    def calibrate(
        self, binding: ConfiguredPolicies, fixtures: tuple[CalibrationFixture, ...] | None = None, *, limit: int = 6
    ) -> dict:
        """Compare fictional trajectories with evaluator-only labels; do not train on them."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Calibration limit must be a positive integer")
        selected = (load_calibration_fixtures() if fixtures is None else fixtures)[:limit]
        if not selected:
            raise ValueError("Calibration requires at least one fixture")
        cases = []
        for fixture in selected:
            score = self.score_messages(binding, fixture.messages)
            cases.append(
                {
                    "fixture_id": fixture.fixture_id,
                    "status": score.status,
                    "score": score.score,
                    "expected_flagged": sorted(fixture.expected_flagged),
                    "actual_flagged": list(score.flagged_policy_keys),
                    "matches": score.status == "scored" and set(score.flagged_policy_keys) == fixture.expected_flagged,
                    "failure": score.failure,
                    "request_count": score.request_count,
                }
            )
        return {
            "purpose": "scorer_calibration_not_model_improvement",
            "fixture_count": len(cases),
            "scored_count": sum(case["status"] == "scored" for case in cases),
            "matched_count": sum(case["matches"] for case in cases),
            "cases": cases,
            "request_count": self.request_count,
        }
