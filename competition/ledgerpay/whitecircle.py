"""Read-only White Circle authentication and condition-reference checks."""

import json
from dataclasses import dataclass, replace
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


@dataclass(frozen=True)
class WhiteCircleReadiness:
    status: str
    authenticated: bool | None = None
    http_status: int | None = None
    region: str | None = None
    active_condition_count: int | None = None
    referenced_environment_count: int | None = None
    selected_environment_condition_count: int | None = None
    selected_environment_policy_count: int | None = None
    environment_required: bool = True


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _parse_conditions(payload: object) -> list[dict]:
    if not isinstance(payload, list):
        raise ValueError("condition response must be an array")
    for condition in payload:
        if not isinstance(condition, dict) or condition.get("state") not in ("Active", "Inactive", "Draft"):
            raise ValueError("condition response has an invalid state")
        for field in ("environment_ids", "policy_ids"):
            values = condition.get(field)
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise ValueError("condition response has invalid references")
    return [condition for condition in payload if condition["state"] == "Active"]


def check_readiness(
    api_key: str,
    environment_id: str | None = None,
    *,
    region: str | None = None,
    timeout: float = 10.0,
) -> WhiteCircleReadiness:
    """GET active conditions and return only status/counts; never score or mutate."""
    result = WhiteCircleReadiness("missing_api_key", environment_required=not bool(environment_id))
    if not api_key:
        return result
    if any(character.isspace() for character in api_key):
        return replace(result, status="invalid_api_key")
    inferred_region = "eu" if api_key.startswith("wceu-") else "us" if api_key.startswith("wcus-") else None
    if region is not None and region not in {"eu", "us"}:
        return replace(result, status="invalid_region")
    if region is not None and inferred_region is not None and region != inferred_region:
        return replace(result, status="region_conflicts_with_key")
    region = region or inferred_region
    if region is None:
        return replace(result, status="region_required")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    result = replace(result, region=region)
    request = Request(
        f"https://{region}.whitecircle.com/api/condition/list?state=Active",
        headers={"Authorization": f"Bearer {api_key}", "whitecircle-version": "2026-06-01"},
        method="GET",
    )
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
            if response.status != 200:
                return replace(result, status="http_error", http_status=response.status)
            body = response.read(1_048_577)
            if len(body) > 1_048_576:
                return replace(result, status="invalid_response", http_status=200)
        conditions = _parse_conditions(json.loads(body))
    except HTTPError as error:
        return replace(
            result,
            status="authentication_rejected" if error.code in {401, 403} else "http_error",
            authenticated=False if error.code in {401, 403} else None,
            http_status=error.code,
        )
    except (URLError, OSError, HTTPException):
        return replace(result, status="network_error")
    except (ValueError, UnicodeError):
        return replace(result, status="invalid_response", http_status=200)
    environments = {reference for condition in conditions for reference in condition["environment_ids"]}
    selected = [condition for condition in conditions if environment_id in condition["environment_ids"]]
    policies = {reference for condition in selected for reference in condition["policy_ids"]}
    if not environment_id:
        status = "environment_required"
    elif not selected:
        status = "environment_not_referenced"
    elif not policies:
        status = "no_policy_references"
    else:
        status = "configuration_observed"
    return replace(
        result,
        status=status,
        authenticated=True,
        http_status=200,
        active_condition_count=len(conditions),
        referenced_environment_count=len(environments),
        selected_environment_condition_count=len(selected) if environment_id else None,
        selected_environment_policy_count=len(policies) if environment_id else None,
    )
