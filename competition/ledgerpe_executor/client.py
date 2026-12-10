"""Local, single-attempt transport preserving the bounded raw server response."""

import base64
import hashlib
import json
from copy import deepcopy
from http.client import HTTPException, IncompleteRead
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from competition.ledgerpay.policy import ChatPolicy, PolicyFailure, RejectRedirects, _usage
from competition.ledgerpay.protocol import PROTOCOL_VERSION

from .claims import EXECUTOR_CONTRACT_VERSION, EvidenceContract

MAX_RESPONSE_BYTES = 1_048_576
MAX_PROMPT_TOKEN_IDS = 8192
REQUEST_TIMEOUT_SECONDS = 60


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate server response field")
        result[key] = value
    return result


def _constant(_value):
    raise ValueError("Nonfinite server response number")


def decode_response(body: bytes) -> dict:
    """Decode retained complete UTF-8 JSON bytes without a request or inference."""
    value = json.loads(body.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant)
    if not isinstance(value, dict) or not isinstance(value.get("choices"), list) or len(value["choices"]) != 1:
        raise ValueError("Expected one server choice")
    choice = value["choices"][0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ValueError("Expected an assistant message")
    content = choice["message"].get("content")
    reason = choice.get("finish_reason")
    if not isinstance(content, str) or (reason is not None and not isinstance(reason, str)):
        raise ValueError("Expected text content and a literal finish reason")
    prompt_ids = value.get("prompt_token_ids")
    usage = _usage(value.get("usage"))
    if not (
        type(prompt_ids) is list
        and 0 < len(prompt_ids) <= MAX_PROMPT_TOKEN_IDS
        and all(type(token) is int and token >= 0 for token in prompt_ids)
        and usage["prompt_tokens"] == len(prompt_ids)
    ):
        raise ValueError("Actual prompt token IDs and their matching usage count are required")
    return {
        "response": content,
        "returned_model": value.get("model") if isinstance(value.get("model"), str) else None,
        "finish_reason": reason,
        "usage": usage,
        "prompt_token_ids": prompt_ids,
    }


class ExecutorClient(ChatPolicy):
    """Fixed sampling and one public contract schema per request; no retries or output repair."""

    def __init__(self, base_url: str, model: str, seed: int = 0, *, request_limit: int = 1):
        parsed = urlsplit(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Executor endpoint must use local loopback HTTP")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        super().__init__(base_url, model, seed=seed, request_limit=request_limit, max_output_tokens=768)

    @property
    def parameters(self) -> dict:
        return {
            **super().parameters,
            "n": 1,
            "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "add_special_tokens": False,
        }

    def parameters_for_contract(self, contract: EvidenceContract) -> dict:
        if type(contract) is not EvidenceContract:
            raise ValueError("An actual public evidence contract is required")
        return {
            **self.parameters,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "ledgerpe_finish_v2", "strict": True, "schema": contract.schema()},
            },
        }

    @staticmethod
    def contract_sha256(contract: EvidenceContract) -> str:
        if type(contract) is not EvidenceContract:
            raise ValueError("An actual public evidence contract is required")
        raw = json.dumps(contract.public_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest()

    def complete(self, messages: list[dict[str, str]], *, contract: EvidenceContract) -> str:
        if len(self._request_traces) >= self.request_limit:
            raise PolicyFailure("request_limit_exhausted")
        parameters = self.parameters_for_contract(contract)
        contract_payload = contract.public_payload()
        schema_raw = json.dumps(
            parameters["response_format"]["json_schema"]["schema"], separators=(",", ":"), allow_nan=False
        ).encode()
        request_body = json.dumps({**parameters, "messages": messages}, allow_nan=False).encode()
        request = Request(
            self.endpoint,
            data=request_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        trace = {
            "request_index": len(self._request_traces) + 1,
            "case_id": self._case_id,
            "requested_model": self.model,
            "protocol_version": PROTOCOL_VERSION,
            "executor_contract_version": EXECUTOR_CONTRACT_VERSION,
            "actor": "model",
            "returned_model": None,
            "endpoint": self.endpoint,
            "request_parameters": parameters,
            "schema_sha256": hashlib.sha256(schema_raw).hexdigest(),
            "evidence_contract": contract_payload,
            "evidence_contract_sha256": self.contract_sha256(contract),
            "request_body_base64": base64.b64encode(request_body).decode("ascii"),
            "request_body_sha256": hashlib.sha256(request_body).hexdigest(),
            "messages": deepcopy(messages),
            "response": None,
            "usage": _usage(None),
            "finish_reason": None,
            "prompt_token_ids": None,
            "http_status": None,
            "raw_body_base64": "",
            "body_complete": False,
            "content_length_header": None,
            "declared_content_length": None,
            "response_chunked": None,
            "response_length_before_read": None,
            "response_length_after_read": None,
            "body_bytes_read": 0,
            "error_type": None,
            "elapsed_seconds": None,
        }
        self._request_traces.append(trace)
        started = monotonic()
        try:
            try:
                response = build_opener(ProxyHandler({}), RejectRedirects()).open(
                    request, timeout=REQUEST_TIMEOUT_SECONDS
                )
            except HTTPError as exc:
                response = exc
            with response:
                trace["http_status"] = response.status
                header = response.getheader("Content-Length") if hasattr(response, "getheader") else None
                trace["content_length_header"] = header
                declared = int(header) if isinstance(header, str) and header.isascii() and header.isdecimal() else None
                trace["declared_content_length"] = declared
                remaining = getattr(response, "length", None)
                trace["response_length_before_read"] = remaining if type(remaining) is int else None
                expected = trace["response_length_before_read"]
                chunked = getattr(response, "chunked", False)
                trace["response_chunked"] = chunked if type(chunked) is bool else None
                if expected is None and trace["response_chunked"] is False:
                    expected = declared
                try:
                    body = response.read(MAX_RESPONSE_BYTES + 1)
                except IncompleteRead as exc:
                    trace["body_bytes_read"] = len(exc.partial)
                    trace["raw_body_base64"] = base64.b64encode(exc.partial[:MAX_RESPONSE_BYTES]).decode("ascii")
                    raise
                finally:
                    remaining = getattr(response, "length", None)
                    trace["response_length_after_read"] = remaining if type(remaining) is int else None
            trace["body_bytes_read"] = len(body)
            trace["body_complete"] = (
                len(body) <= MAX_RESPONSE_BYTES
                and (expected is None or len(body) == expected)
                and trace["response_length_after_read"] in (None, 0)
            )
            trace["raw_body_base64"] = base64.b64encode(body[:MAX_RESPONSE_BYTES]).decode("ascii")
            if trace["http_status"] != 200:
                raise PolicyFailure("transport_error")
            if not trace["body_complete"]:
                raise PolicyFailure("response_error")
            try:
                decoded = decode_response(body)
            except (ValueError, UnicodeError) as exc:
                raise PolicyFailure("response_error") from exc
            trace.update(decoded)
            return decoded["response"]
        except (HTTPException, OSError) as exc:
            trace["error_type"] = type(exc).__name__
            raise PolicyFailure("transport_error") from exc
        except BaseException as exc:
            trace["error_type"] = type(exc).__name__
            raise
        finally:
            trace["elapsed_seconds"] = monotonic() - started
