"""JSON investigation protocol and an optional chat-completions client."""

import json
import math
import os
from copy import deepcopy
from http.client import HTTPException
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from competition.ledgerpay.domain import Diagnosis
from competition.ledgerpay.protocol import PROTOCOL_VERSION, build_conversation, parse_action


def validate_endpoint(base_url: str, api_key_env: str = "") -> str:
    """Validate the model endpoint and the selected credential's destination."""
    parsed = urlsplit(base_url)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
        raise ValueError("Model base URL must have a host and no credentials, query or fragment")
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme != "https" and not (local and parsed.scheme == "http"):
        raise ValueError("Remote model endpoints require HTTPS")
    destinations = {"OPENROUTER_API_KEY": "openrouter.ai", "OPENAI_API_KEY": "api.openai.com"}
    if api_key_env in destinations and parsed.hostname != destinations[api_key_env]:
        raise ValueError(f"{api_key_env} can only be sent to its provider host")
    return base_url.rstrip("/") + "/chat/completions"


class PolicyFailure(ValueError):
    def __init__(self, kind: str):
        messages = {
            "protocol_error": "Model response did not match the JSON action protocol",
            "turn_budget_exhausted": "Model did not finish within the investigation turn budget",
            "request_limit_exhausted": "The explicit API request limit was reached",
            "response_error": "Model endpoint returned no valid text assistant response",
            "transport_error": "Model response transport failed",
            "missing_credential": "The configured model credential is missing",
            "invalid_credential": "The configured model credential contains invalid header characters",
        }
        super().__init__(messages[kind])
        self.kind = kind


def _usage(value: object) -> dict:
    usage = value if isinstance(value, dict) else {}
    result = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        count = usage.get(name)
        result[name] = count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else None
    cost = usage.get("cost")
    result["cost_usd"] = (
        cost
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and math.isfinite(cost) and cost >= 0
        else None
    )
    return result


class ChatPolicy:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str = "",
        seed: int = 0,
        *,
        request_limit: int = 1,
        max_output_tokens: int = 768,
    ):
        if isinstance(request_limit, bool) or not isinstance(request_limit, int) or request_limit < 1:
            raise ValueError("request_limit must be a positive integer")
        if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a nonempty identifier")
        self.endpoint = validate_endpoint(base_url, api_key_env)
        self.model = model
        self.api_key_env = api_key_env
        self.seed = seed
        self.request_limit = request_limit
        self.max_output_tokens = max_output_tokens
        self._request_traces: list[dict] = []
        self._case_id: str | None = None

    @property
    def request_traces(self) -> tuple[dict, ...]:
        return deepcopy(tuple(self._request_traces))

    @property
    def parameters(self) -> dict:
        return {"model": self.model, "temperature": 0, "max_tokens": self.max_output_tokens, "seed": self.seed}

    @property
    def usage(self) -> dict:
        requests = self._request_traces
        result = {"request_count": len(requests), "request_limit": self.request_limit}
        for name in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd"):
            reported = [trace["usage"][name] for trace in requests if trace["usage"][name] is not None]
            result[name] = sum(reported) if reported else None
            result[f"{name}_reported_requests"] = len(reported)
        result["cost_complete"] = bool(requests) and result["cost_usd_reported_requests"] == len(requests)
        return result

    def investigate(self, session):
        self._case_id = session.case.case_id
        responses = []
        for _ in range(session.case.lookup_budget + 1):
            messages = build_conversation(session.case, responses, session.observations)
            response = self.complete(messages)
            try:
                action = parse_action(response)
            except ValueError as exc:
                raise PolicyFailure("protocol_error") from exc
            responses.append(response)
            if isinstance(action, Diagnosis):
                return session.finish(action)
            session.lookup(action)
        raise PolicyFailure("turn_budget_exhausted")

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int | None = None,
        temperature: float | None = None,
        case_id: str | None = None,
    ) -> str:
        if case_id is not None and (not isinstance(case_id, str) or not case_id):
            raise ValueError("case_id must be a nonempty string")
        parameters = self.parameters
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("seed must be an integer")
            parameters["seed"] = seed
        if temperature is not None:
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature)
                or not 0 <= temperature <= 2
            ):
                raise ValueError("temperature must be finite and between zero and two")
            parameters["temperature"] = temperature
        if len(self._request_traces) >= self.request_limit:
            raise PolicyFailure("request_limit_exhausted")
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            token = os.environ.get(self.api_key_env, "")
            if not token:
                raise PolicyFailure("missing_credential")
            if not token.isascii() or not token.isprintable() or any(character.isspace() for character in token):
                raise PolicyFailure("invalid_credential")
            headers["Authorization"] = f"Bearer {token}"
        request = Request(
            self.endpoint,
            data=json.dumps({**parameters, "messages": messages}).encode(),
            headers=headers,
            method="POST",
        )
        trace = {
            "request_index": len(self._request_traces) + 1,
            "case_id": self._case_id if case_id is None else case_id,
            "requested_model": self.model,
            "protocol_version": PROTOCOL_VERSION,
            "returned_model": None,
            "endpoint": self.endpoint,
            "request_parameters": parameters,
            "messages": deepcopy(messages),
            "response": None,
            "usage": _usage(None),
            "error_type": None,
            "elapsed_seconds": None,
        }
        self._request_traces.append(trace)
        started = monotonic()
        try:
            with build_opener(RejectRedirects()).open(request, timeout=60) as response:
                value = json.load(response)
            if not isinstance(value, dict):
                raise PolicyFailure("response_error")
            trace["usage"] = _usage(value.get("usage"))
            trace["returned_model"] = value.get("model") if isinstance(value.get("model"), str) else None
            try:
                content = value["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise PolicyFailure("response_error") from exc
            if not isinstance(content, str):
                raise PolicyFailure("response_error")
            trace["response"] = content
            return content
        except HTTPException as exc:
            trace["error_type"] = type(exc).__name__
            raise PolicyFailure("transport_error") from exc
        except (ValueError, OSError) as exc:
            trace["error_type"] = type(exc).__name__
            raise
        finally:
            trace["elapsed_seconds"] = monotonic() - started


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise ValueError("Model endpoint redirects are refused; configure the final endpoint URL")
