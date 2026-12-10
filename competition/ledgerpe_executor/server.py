"""An owned server lifecycle with an explicitly attested request-level decoder."""

import base64
import hashlib
import importlib.metadata
import json
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from competition.ledgerpay.domain import Disposition, NextAction, Settlement
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.model_reference import MODEL, REVISION
from competition.ledgerpay.policy import RejectRedirects
from competition.ledgerpay.serve_evaluate import (
    PORT,
    URL,
    RuntimeDeadline,
    stop_process_group,
    verify_server_identity,
)
from competition.ledgerpay.serve_evaluate import (
    server_command as base_server_command,
)
from competition.ledgerpe_aggregation.scoring import write_report
from competition.ledgerpe_assisted.data import read_json

from .acquisition import acquire
from .claims import EXECUTOR_CONTRACT_VERSION, EvidenceContract, build_evidence_contract
from .prompt import decision_messages
from .schema import finish_schema

ENGINE_CONFIG = {"backend": "xgrammar", "disable_any_whitespace": True}
ENGINE_ARGUMENTS = ["--structured-outputs-config", json.dumps(ENGINE_CONFIG, separators=(",", ":"))]
SERVED_ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
ATTESTATION_PURPOSE = "ledgerpe_executor_native_decoder_package"
TOKENIZATION_KWARGS = {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}
CAPACITY_ADDITIONAL_CALL_KWARGS = {"return_dict": False}
NATIVE_ENVELOPE_PURPOSE = "ledgerpe_executor_rendering_dynamic_decoder_native"
TEMPLATE_PATH = Path("/inputs/native-tokenizer/chat_template.jinja")
TEMPLATE_DESCRIPTOR = {
    "bytes": 18683,
    "sha256": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
}
RENDERING_ARGUMENTS = [
    "--chat-template",
    str(TEMPLATE_PATH),
    "--chat-template-content-format",
    "string",
    "--enable-tokenizer-info-endpoint",
]
RENDERER_SOURCE_FILES = frozenset(
    {
        "transformers/tokenization_utils_base.py",
        "transformers/utils/chat_template_utils.py",
        "transformers/models/gemma/tokenization_gemma.py",
        "vllm/tokenizers/__init__.py",
        "vllm/tokenizers/hf.py",
        "vllm/renderers/hf.py",
        "vllm/renderers/chat_utils.py",
        "vllm/renderers/params.py",
        "vllm/renderers/base.py",
        "vllm/renderers/online_renderer.py",
        "vllm/entrypoints/openai/chat_completion/protocol.py",
        "vllm/entrypoints/openai/chat_completion/serving.py",
        "vllm/entrypoints/serve/tokenize/protocol.py",
        "vllm/entrypoints/serve/tokenize/serving.py",
        "vllm/entrypoints/serve/tokenize/api_router.py",
        "vllm/entrypoints/launchers/api_server/app_state.py",
        "vllm/entrypoints/launchers/cli_args.py",
    }
)
SYNTHETIC_PROBES = (
    ("user_only", ({"role": "user", "content": "Tokenizer validation only."},)),
    (
        "system_user",
        (
            {"role": "system", "content": "Tokenizer validation only."},
            {"role": "user", "content": "Return one short response."},
        ),
    ),
)
WIRE_CAP = 1024**2
MAX_NATIVE_ATTESTATION_BYTES = 2 * 1024**2
CAPACITY_PREFIX_FIELDS = frozenset(
    {
        "kind",
        "id",
        "prompt_tokens",
        "output_tokens",
        "fits",
        "messages_sha256",
        "prompt_token_ids",
        "prompt_token_ids_sha256",
        "evidence_contract_sha256",
        "ordered_schema",
        "minimum_output_tokens",
        "max_empty_rationale_output_tokens",
        "output_probe_count",
        "output_bodies_sha256",
    }
)
READINESS_SECONDS = 600
STOP_PORT_SECONDS = 5


def _require(value, reason):
    if not value:
        raise ValueError(reason)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _descriptor(row):
    return (
        type(row) is dict
        and set(row) == {"bytes", "sha256"}
        and type(row["bytes"]) is int
        and row["bytes"] > 0
        and isinstance(row["sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is not None
    )


def _verify_component_attestation(raw: bytes, expected_sha256: str, image_id: str) -> dict:
    """Verify externally pinned actual evidence; a proposed or absent proof cannot serve.

    The caller must bind this literal raw proof in the admitted runtime plan.
    These checks do not turn an operator-created dictionary into native evidence.
    """
    _require(
        type(raw) is bytes and 0 < len(raw) <= MAX_NATIVE_ATTESTATION_BYTES,
        "Actual bounded native attestation required",
    )
    _require(_sha(raw) == expected_sha256, "Native attestation raw bytes differ from the external pin")
    record = read_json(raw)
    _require(
        type(record) is dict
        and type(record.get("schema")) is int
        and record["schema"] == 1
        and record.get("purpose") == ATTESTATION_PURPOSE
        and record.get("status") == "passed"
        and record.get("actual_native_execution") is True
        and record.get("cpu_only") is True
        and record.get("model_inference_performed") is False
        and record.get("weights_loaded") is False
        and record.get("image_id") == image_id
        and record.get("model") == MODEL
        and record.get("revision") == REVISION,
        "Actual pinned-image CPU decoder proof is missing or incomplete",
    )
    schema_raw = json.dumps(finish_schema(), separators=(",", ":"), allow_nan=False).encode()
    _require(
        _same(record.get("ordered_schema"), {"bytes": len(schema_raw), "sha256": _sha(schema_raw)})
        and _same(record.get("engine_config"), ENGINE_CONFIG)
        and _same(record.get("server_cli_tokens"), ENGINE_ARGUMENTS),
        "Native proof uses another ordered schema or engine configuration",
    )
    _require(
        record.get("actual_cli_checked") is False
        and record.get("actual_engine_or_server_checked") is False
        and record.get("engine_config_type_validated") is True
        and _same(record.get("planned_server_cli_tokens"), ENGINE_ARGUMENTS)
        and record.get("actual_server_cli_and_effective_backend_required_before_generation") is True,
        "CPU proof must preserve the separate actual server CLI and effective-backend requirement",
    )
    checks = record.get("checks", {})
    _require(type(checks) is dict, "Native checks must be an object")
    _require(
        all(
            checks.get(name) is True
            for name in (
                "installed_versions_and_source_verified",
                "request_schema_preserved",
                "schema_compiled",
                "plain_requests_unconstrained",
                "tokenizer_template_verified",
            )
        ),
        "Native decoder, normalization or plain-request checks did not pass",
    )
    versions, sources = record.get("installed_versions", {}), record.get("installed_source_files", {})
    _require(type(versions) is dict and type(sources) is dict, "Native package identities must be objects")
    _require(
        versions.get("vllm") == "0.32.0"
        and type(versions.get("xgrammar")) is str
        and bool(versions["xgrammar"])
        and type(sources) is dict
        and any(name.startswith("vllm/") for name in sources)
        and any(name.startswith("xgrammar/") for name in sources)
        and all(
            type(name) is str
            and not Path(name).is_absolute()
            and all(not part.startswith(".") for part in Path(name).parts)
            and _descriptor(row)
            for name, row in sources.items()
        ),
        "Native installed package/source identities are incomplete",
    )
    assets = record.get("served_assets", {})
    _require(
        type(assets) is dict
        and set(assets) == set(SERVED_ASSETS)
        and all(_descriptor(row) for row in assets.values()),
        "Native tokenizer, configuration and pristine template descriptors required",
    )
    signature = record.get("config_tokenizer_signature")
    _require(
        type(signature) is dict
        and signature.get("model_type") == "gemma4"
        and type(signature.get("vocab_size")) is int
        and signature["vocab_size"] > 0
        and type(signature.get("root")) is dict
        and type(signature.get("text")) is dict,
        "Native vocabulary and special-token signature required",
    )
    _require(
        _same(record.get("tokenization_kwargs"), TOKENIZATION_KWARGS)
        and type(versions.get("transformers")) is str
        and bool(versions["transformers"])
        and type(record.get("source_inventory_sha256")) is str
        and re.fullmatch(r"[0-9a-f]{64}", record["source_inventory_sha256"]),
        "Native proof must bind the pristine renderer and actual source closure",
    )
    renderer = record.get("actual_synthetic_renderer")
    _require(
        type(renderer) is dict and _same(renderer.get("additional_call_kwargs"), CAPACITY_ADDITIONAL_CALL_KWARGS),
        "Native renderer must attest the explicit token-ID list return contract",
    )
    return record


def token_ids_sha256(ids):
    _require(_valid_ids(ids), "Bounded exact integer token IDs required")
    return _sha(json.dumps(ids, separators=(",", ":"), allow_nan=False).encode())


def _valid_ids(value):
    return type(value) is list and 0 < len(value) <= 8192 and all(type(x) is int and 0 <= x < 2**31 for x in value)


def rendering_contract():
    return {
        "template": {"path": str(TEMPLATE_PATH), **TEMPLATE_DESCRIPTOR},
        "content_format": "string",
        "chat_template_kwargs": {"enable_thinking": False},
        "add_generation_prompt": True,
        "continue_final_message": False,
        "add_special_tokens": False,
        "payment_return_token_ids": True,
        "plain_canary_ids_via_served_prefix_proof": True,
        "manual_tokenization_kwargs": dict(TOKENIZATION_KWARGS),
        "manual_additional_call_kwargs": dict(CAPACITY_ADDITIONAL_CALL_KWARGS),
    }


def verify_decoder_attestation(raw: bytes, expected_sha256: str, image_id: str) -> dict:
    """Normalize a NEW native proof; the retained component never attests the I renderer."""
    _require(
        type(raw) is bytes and 0 < len(raw) <= MAX_NATIVE_ATTESTATION_BYTES and _sha(raw) == expected_sha256,
        "Actual bounded new native envelope required",
    )
    record = read_json(raw)
    _require(
        type(record) is dict
        and type(record.get("schema")) is int
        and record["schema"] == 2
        and record.get("purpose") == NATIVE_ENVELOPE_PURPOSE
        and record.get("status") == "passed"
        and record.get("image_id") == image_id
        and record.get("actual_native_execution") is True
        and record.get("cpu_only") is True
        and record.get("weights_loaded") is False
        and record.get("model_inference_performed") is False,
        "New native renderer proof missing",
    )
    component = record.get("component")
    _require(
        type(component) is dict
        and set(component) == {"raw_utf8", "bytes", "sha256"}
        and type(component["raw_utf8"]) is str
        and _descriptor({k: component[k] for k in ("bytes", "sha256")}),
        "Retained immutable component bytes required",
    )
    component_raw = component["raw_utf8"].encode()
    _require(len(component_raw) == component["bytes"], "Component lexical bytes differ")
    common = _verify_component_attestation(component_raw, component["sha256"], image_id)
    versions, sources = record.get("installed_versions"), record.get("installed_source_files")
    _require(
        type(versions) is dict
        and type(sources) is dict
        and all(
            type(k) is str and re.fullmatch("[A-Za-z0-9_.-]+", k) and type(v) is str and 0 < len(v) <= 256
            for k, v in versions.items()
        )
        and all(versions.get(k) == v for k, v in common["installed_versions"].items())
        and all(_same(sources.get(k), v) for k, v in common["installed_source_files"].items())
        and set(sources) >= RENDERER_SOURCE_FILES
        and all(
            type(k) is str
            and not Path(k).is_absolute()
            and Path(k).as_posix() == k
            and all(not part.startswith(".") for part in Path(k).parts)
            and Path(k).parts[0] in versions
            and _descriptor(v)
            for k, v in sources.items()
        ),
        "New native proof must pin all old and actual renderer/parser sources",
    )
    proof = record.get("prospective_rendering")
    checks = (
        "installed_renderer_sources_verified",
        "actual_vendor_renderer_executed",
        "chat_prompt_token_ids_supported",
        "dynamic_request_schemas_preserved",
        "dynamic_schemas_compiled",
        "plain_requests_unconstrained",
    )
    _require(
        type(proof) is dict
        and _same(proof.get("rendering_contract"), rendering_contract())
        and proof.get("actual_live_frontend_checked") is False
        and type(proof.get("checks")) is dict
        and set(proof["checks"]) == set(checks)
        and all(proof["checks"][k] is (k != "actual_vendor_renderer_executed") for k in checks),
        "Native proof cannot replace actual served frontend verification",
    )
    probes = proof.get("synthetic_probes")
    _require(type(probes) is list and len(probes) == 2, "Both native system/user and user-only probes required")
    for row, (name, messages) in zip(probes, SYNTHETIC_PROBES, strict=True):
        _require(
            type(row) is dict
            and set(row) == {"name", "messages", "manual_token_ids", "renderer_token_ids"}
            and row["name"] == name
            and _same(row["messages"], list(messages))
            and _valid_ids(row["manual_token_ids"])
            and row["renderer_token_ids"] is None,
            "Native manual prefix proof or honest renderer scope differs",
        )
    component_renderer = common["actual_synthetic_renderer"]
    _require(
        type(component_renderer.get("rendered_token_count")) is int
        and component_renderer["rendered_token_count"] == len(probes[0]["manual_token_ids"])
        and component_renderer.get("rendered_token_ids_sha256") == token_ids_sha256(probes[0]["manual_token_ids"]),
        "New native proof must preserve the original component user-only token golden",
    )
    capability = proof.get("capability_cases")
    _require(
        type(capability) is dict
        and set(capability)
        == {
            "positive_count",
            "positive_accepted",
            "negative_count",
            "negative_rejected",
            "probe_source_sha256",
            "executor_contract_version",
        }
        and all(
            type(capability[k]) is int
            for k in (
                "positive_count",
                "positive_accepted",
                "negative_count",
                "negative_rejected",
                "executor_contract_version",
            )
        )
        and 6 <= capability["positive_count"] == capability["positive_accepted"] <= 2048
        and 20 <= capability["negative_count"] == capability["negative_rejected"] <= 2048
        and capability["executor_contract_version"] == EXECUTOR_CONTRACT_VERSION
        and type(capability["probe_source_sha256"]) is str
        and re.fullmatch("[0-9a-f]{64}", capability["probe_source_sha256"]),
        "Actual native positive and mutation-negative capabilities required",
    )
    frontend = record.get("frontend_source_files")
    _require(
        type(frontend) is dict
        and set(frontend) == {"competition/ledgerpe_executor/claims.py", "competition/ledgerpe_executor/schema.py"}
        and all(_descriptor(x) for x in frontend.values()),
        "Actual native frontend source identities required",
    )
    schema_proofs = proof.get("dynamic_schema_proofs")
    _require(
        type(schema_proofs) is list and 0 < len(schema_proofs) <= 64, "Actual dynamic schema native proofs required"
    )
    for row in schema_proofs:
        _require(
            type(row) is dict
            and set(row)
            == {
                "contract_raw_utf8",
                "contract_sha256",
                "schema_raw_utf8",
                "schema_sha256",
                "preserved_schema_sha256",
                "compiled",
            }
            and type(row["schema_raw_utf8"]) is str
            and 0 < len(row["schema_raw_utf8"].encode()) <= 1024**2
            and _sha(row["schema_raw_utf8"].encode()) == row["schema_sha256"] == row["preserved_schema_sha256"]
            and row["compiled"] is True,
            "Native dynamic request schema/compiler identity differs",
        )
        _require(
            type(row["contract_raw_utf8"]) is str
            and 0 < len(row["contract_raw_utf8"].encode()) <= 1024**2
            and _sha(row["contract_raw_utf8"].encode()) == row["contract_sha256"],
            "Native public contract bytes differ",
        )
        payload = read_json(row["contract_raw_utf8"].encode())
        _require(
            type(payload) is dict
            and set(payload)
            == {
                "executor_contract_version",
                "evidence_ids",
                "settlements",
                "allowed_dispositions",
                "unverified_leg_ids",
            }
            and type(payload["executor_contract_version"]) is int
            and payload["executor_contract_version"] == EXECUTOR_CONTRACT_VERSION,
            "Native contract version or fields differ",
        )
        contract = EvidenceContract(
            tuple(payload["evidence_ids"]),
            tuple(Settlement(**x) for x in payload["settlements"]),
            tuple(Disposition(x) for x in payload["allowed_dispositions"]),
            tuple(payload["unverified_leg_ids"]),
        )
        _require(
            _same(contract.public_payload(), payload)
            and json.dumps(contract.schema(), separators=(",", ":"), allow_nan=False) == row["schema_raw_utf8"],
            "Native schema is not the actual dynamic claims factory output",
        )
    _require(
        type(record.get("source_inventory_sha256")) is str
        and re.fullmatch("[0-9a-f]{64}", record["source_inventory_sha256"]),
        "New native source closure pin required",
    )
    return {
        **common,
        "native_envelope_schema": 2,
        "native_envelope_purpose": NATIVE_ENVELOPE_PURPOSE,
        "component_attestation_sha256": component["sha256"],
        "prospective_rendering": proof,
        "native_attestation_sha256": expected_sha256,
        "frontend_source_files": frontend,
        "installed_versions": versions,
        "installed_source_files": sources,
        "source_inventory_sha256": record["source_inventory_sha256"],
    }


def verify_installed_packages(attestation: dict, *, observations: dict | None = None) -> dict:
    """Compare the worker's actual installed versions/files before starting a server."""
    receipt = observations if observations is not None else {}
    receipt.update(matched=False, versions={}, files={}, resolved_files={})
    for package, expected in attestation["installed_versions"].items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            receipt["missing_package"] = package
            raise ValueError("A native-attested installed package is missing") from None
        receipt["versions"][package] = actual
        _require(actual == expected, "Installed package version differs from native proof")
    for relative, row in attestation["installed_source_files"].items():
        name = Path(relative)
        _require(
            name.as_posix() == relative and name.parts[0] in attestation["installed_versions"],
            "Native source file has no attested package",
        )
        distribution = importlib.metadata.distribution(name.parts[0])
        path = Path(distribution.locate_file(relative)).resolve(strict=True)
        receipt["resolved_files"][relative] = str(path)
        _require(path.is_file() and path.stat().st_size == row["bytes"], "Installed source file is missing or resized")
        digest, total = hashlib.sha256(), 0
        with path.open("rb") as stream:
            while block := stream.read(min(1024**2, row["bytes"] + 1 - total)):
                total += len(block)
                digest.update(block)
                _require(total <= row["bytes"], "Installed source file grew beyond native proof")
        actual = {"bytes": total, "sha256": digest.hexdigest()}
        receipt["files"][relative] = actual
        _require(_same(actual, row), "Installed source file differs from native proof")
    receipt["matched"] = True
    return receipt


def config_tokenizer_signature(raw: bytes) -> dict:
    """Compare model vocabulary/token IDs, allowing irrelevant config serialization differences."""
    value = read_json(raw)
    _require(type(value) is dict and value.get("model_type") == "gemma4", "Expected pinned Gemma configuration")
    text = value.get("text_config", value)
    _require(
        type(text) is dict and type(text.get("vocab_size")) is int and text["vocab_size"] > 0,
        "Model vocabulary size is missing",
    )
    result = {
        "model_type": value["model_type"],
        "text_model_type": text.get("model_type"),
        "vocab_size": text["vocab_size"],
    }
    for location, config in (("root", value), ("text", text)):
        tokens = {}
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            item = config.get(key)
            _require(
                item is None
                or type(item) is int
                and item >= 0
                or type(item) is list
                and all(type(token) is int and token >= 0 for token in item),
                "Model special-token identities are invalid",
            )
            tokens[key] = item
        result[location] = tokens
    return result


def verify_model_config(directory: Path, attestation: dict, expected_config: dict) -> dict:
    """Bind a model's own config bytes and compatibility with the common BASE tokenizer."""
    directory = Path(directory)
    _require(directory.is_dir() and directory.resolve() == directory, "Canonical local model root required")
    _require(_descriptor(expected_config), "Actual model config must have its own lineage descriptor")
    path = directory / "config.json"
    _require(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 256 * 1024,
        "Bounded regular model config required",
    )
    raw = path.read_bytes()
    actual = {"bytes": len(raw), "sha256": _sha(raw)}
    _require(_same(actual, expected_config), "Model config differs from its own lineage")
    signature = config_tokenizer_signature(raw)
    _require(
        _same(signature, attestation.get("config_tokenizer_signature")),
        "Model vocabulary or special-token IDs differ from the common BASE tokenizer",
    )
    return {"file": actual, "config_tokenizer_signature": signature}


def verify_served_assets(directory: Path, attestation: dict, *, trusted_asset_root: Path | None = None) -> dict:
    """Hash the common BASE tokenizer/config/template actually selected by the server CLI."""
    directory = Path(directory)
    _require(directory.is_dir() and directory.resolve() == directory, "Canonical local model root required")
    actual = {}
    expected = {**attestation["served_assets"]}
    for name in SERVED_ASSETS:
        path = directory / name
        row = expected[name]
        allowed_link = trusted_asset_root is not None and path.resolve().is_relative_to(trusted_asset_root.resolve())
        _require(
            path.is_file() and (not path.is_symlink() or allowed_link) and path.stat().st_size == row["bytes"],
            "Served tokenizer/config/template file is missing, escaped or resized",
        )
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
        actual[name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    _require(_same(actual, expected), "Actual served assets differ from their native/model proof")
    config = directory / "config.json"
    _require(config.stat().st_size <= 256 * 1024, "Model config exceeds its metadata bound")
    signature = config_tokenizer_signature(config.read_bytes())
    _require(
        _same(signature, attestation.get("config_tokenizer_signature")),
        "Served vocabulary or special-token IDs differ from the native tokenizer proof",
    )
    return {"files": actual, "config_tokenizer_signature": signature}


def load_capacity_tokenizer(directory: Path, attestation: dict):
    """Use the native-attested local renderer; never fetch tokenizer or model files."""
    _require(
        importlib.metadata.version("transformers") == attestation["installed_versions"]["transformers"],
        "Capacity renderer library differs from native attestation",
    )
    tokenizer_class = importlib.import_module("transformers").AutoTokenizer
    return tokenizer_class.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)


def capacity_prefixes(cases, canary_rows):
    """Yield only the selected public-session prompts, without reading expected labels."""
    for item in cases:
        session = InvestigationSession(item)
        snapshot = acquire(session)
        _require(not snapshot.failed, "Capacity acquisition failed on the actual public session")
        contract = build_evidence_contract(session.case, snapshot)
        yield "payment", session.case.case_id, decision_messages(session.case, snapshot, contract), 768, contract
    for row in canary_rows or ():
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        messages = [
            {"role": "user", "content": f"{row['question']}\n{options}\nReply with exactly one letter: A, B, C, or D."}
        ]
        yield "canary", row["id"], messages, 8, None


def _output_bodies(kind, contract):
    if kind == "canary":
        _require(contract is None, "Canary must remain unconstrained plain ABCD")
        return list("ABCD")
    _require(kind == "payment" and type(contract) is EvidenceContract, "Public typed evidence contract required")
    return [
        json.dumps(
            {
                "action": "finish",
                "settlements": [asdict(x) for x in contract.settlements],
                "disposition": disposition.value,
                "next_action": action.value,
                "evidence_ids": list(contract.evidence_ids),
                "rationale": "",
            },
            separators=(",", ":"),
            allow_nan=False,
        )
        for disposition in contract.allowed_dispositions
        for action in NextAction
    ]


def minimum_output_metadata(tokenizer, kind, contract):
    """Measure all empty-rationale decisions; never select a model decision or promise arbitrary rationale fit."""
    bodies = _output_bodies(kind, contract)
    lengths = []
    for body in bodies:
        ids = tokenizer.encode(body, add_special_tokens=False)
        _require(_valid_ids(ids), "Output size probe must return bounded exact integer tokens")
        lengths.append(len(ids) + 1)  # Conservative single completion-end-token allowance.
    return {
        "minimum_output_tokens": min(lengths),
        "max_empty_rationale_output_tokens": max(lengths),
        "output_probe_count": len(bodies),
        "output_bodies_sha256": _sha(json.dumps(bodies, separators=(",", ":"), allow_nan=False).encode()),
    }


def _contract_metadata(kind, contract):
    if kind == "canary":
        _require(contract is None, "Plain canary cannot receive a financial contract")
        return {"evidence_contract_sha256": None, "ordered_schema": None}
    _require(type(contract) is EvidenceContract, "Public typed financial contract required")
    schema_raw = json.dumps(contract.schema(), separators=(",", ":"), allow_nan=False).encode()
    return {
        "evidence_contract_sha256": _sha(
            json.dumps(contract.public_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ),
        "ordered_schema": {"bytes": len(schema_raw), "sha256": _sha(schema_raw)},
    }


def capacity_prefix_record(tokenizer, kind, identifier, messages, output_tokens, contract=None):
    ids = tokenizer.apply_chat_template(messages, **TOKENIZATION_KWARGS, **CAPACITY_ADDITIONAL_CALL_KWARGS)
    _require(
        type(ids) is list and ids and all(type(token) is int and token >= 0 for token in ids),
        "Capacity renderer did not return exact token IDs",
    )
    output = minimum_output_metadata(tokenizer, kind, contract)
    row = {
        "kind": kind,
        "id": identifier,
        "prompt_tokens": len(ids),
        "output_tokens": output_tokens,
        "fits": len(ids) + output_tokens <= 8192 and output["max_empty_rationale_output_tokens"] <= output_tokens,
        "messages_sha256": _sha(json.dumps(messages, sort_keys=True, allow_nan=False).encode()),
        "prompt_token_ids": ids,
        "prompt_token_ids_sha256": token_ids_sha256(ids),
        **_contract_metadata(kind, contract),
        **output,
    }
    verify_capacity_prefix_record(row)
    return row


def verify_capacity_prefix_record(row):
    _require(
        type(row) is dict
        and set(row) == CAPACITY_PREFIX_FIELDS
        and row["kind"] in ("payment", "canary")
        and type(row["id"]) is str
        and row["id"]
        and _valid_ids(row["prompt_token_ids"])
        and type(row["prompt_tokens"]) is int
        and row["prompt_tokens"] == len(row["prompt_token_ids"])
        and row["prompt_token_ids_sha256"] == token_ids_sha256(row["prompt_token_ids"])
        and type(row["output_tokens"]) is int
        and row["output_tokens"] == (768 if row["kind"] == "payment" else 8),
        "Exact capacity prefix/IDs/output contract differs",
    )
    for key in ("messages_sha256", "output_bodies_sha256"):
        _require(type(row[key]) is str and re.fullmatch("[0-9a-f]{64}", row[key]), "Capacity digest missing")
    _require(
        all(
            type(row[k]) is int
            for k in ("minimum_output_tokens", "max_empty_rationale_output_tokens", "output_probe_count")
        )
        and 0 < row["minimum_output_tokens"] <= row["max_empty_rationale_output_tokens"] <= 8192
        and type(row["fits"]) is bool
        and row["fits"]
        is (
            row["prompt_tokens"] + row["output_tokens"] <= 8192
            and row["max_empty_rationale_output_tokens"] <= row["output_tokens"]
        ),
        "Capacity output feasibility or context bound differs",
    )
    if row["kind"] == "payment":
        _require(
            type(row["evidence_contract_sha256"]) is str
            and re.fullmatch("[0-9a-f]{64}", row["evidence_contract_sha256"])
            and _descriptor(row["ordered_schema"])
            and row["ordered_schema"]["bytes"] <= 1024**2
            and 18 <= row["output_probe_count"] <= 36
            and row["output_probe_count"] % 9 == 0,
            "Per-payment dynamic schema/minimum-output identity missing",
        )
    else:
        _require(
            row["evidence_contract_sha256"] is None
            and row["ordered_schema"] is None
            and row["output_probe_count"] == 4,
            "Plain canary profile differs",
        )
    return row


def capacity_metadata(plan, contract, manifest_sha256, attestation, asset_proof, case_count, canary_count):
    return {
        "schema": 1,
        "status": "running",
        "complete": False,
        "passed": False,
        "benchmark": plan["dataset_verification"]["benchmark_id"],
        "split": plan["split"],
        "plan_sha256": plan["sha256"],
        "protocol_sha256": plan["protocol_sha256"],
        "manifest_sha256": manifest_sha256,
        "evaluation_contract_sha256": _sha(
            json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ),
        "native_attestation_sha256": plan["native_attestation"]["sha256"],
        "ordered_schema": attestation["ordered_schema"],
        "ordered_schema_scope": "common_finish_field_template_not_per_request_schema",
        "executor_contract_version": EXECUTOR_CONTRACT_VERSION,
        "rendering_contract": rendering_contract(),
        "output_feasibility_scope": "all_allowed_empty_rationale_decisions_plus_one_end_token_not_all_rationales",
        "tokenizer_assets": asset_proof,
        "tokenization_kwargs": TOKENIZATION_KWARGS,
        "additional_call_kwargs": CAPACITY_ADDITIONAL_CALL_KWARGS,
        "context_tokens": 8192,
        "payment_output_tokens": 768,
        "canary_output_tokens": 8,
        "planned_payment_prefixes": case_count,
        "planned_canary_prefixes": canary_count,
        "prefixes": [],
        "model_calls": 0,
        "truncation": False,
        "expected_labels_used": False,
    }


def verify_capacity(record, plan, cases, canary_rows, *, inputs, attestation):
    """Check public prefix hashes and typed bounds; actual HTTP usage must corroborate lengths.

    This metadata check performs no tokenization or model call. The independent
    reviewer separately requires complete raw-server-usage coverage before a seal.
    """
    assets = verify_served_assets(inputs / "native-tokenizer", attestation)
    expected = capacity_metadata(
        plan,
        plan["dataset_verification"]["evaluation_contract"],
        plan["dataset_verification"]["manifest_sha256"],
        attestation,
        assets,
        len(cases),
        0 if canary_rows is None else len(canary_rows),
    )
    actual_prefixes = list(capacity_prefixes(cases, canary_rows))
    rows = record.get("prefixes")
    _require(type(rows) is list and len(rows) == len(actual_prefixes), "Capacity prefix denominator differs")
    for row, (kind, identifier, messages, output_tokens, contract) in zip(rows, actual_prefixes, strict=True):
        verify_capacity_prefix_record(row)
        _require(
            type(row) is dict
            and type(row.get("prompt_tokens")) is int
            and 0 < row["prompt_tokens"] <= 8192 - output_tokens,
            "Capacity prompt length is invalid or exceeds context",
        )
        expected["prefixes"].append(
            {
                "kind": kind,
                "id": identifier,
                "prompt_tokens": row["prompt_tokens"],
                "output_tokens": output_tokens,
                "fits": True,
                "messages_sha256": _sha(json.dumps(messages, sort_keys=True, allow_nan=False).encode()),
                "prompt_token_ids": row["prompt_token_ids"],
                "prompt_token_ids_sha256": row["prompt_token_ids_sha256"],
                **_contract_metadata(kind, contract),
                "minimum_output_tokens": row["minimum_output_tokens"],
                "max_empty_rationale_output_tokens": row["max_empty_rationale_output_tokens"],
                "output_probe_count": len(_output_bodies(kind, contract)),
                "output_bodies_sha256": _sha(
                    json.dumps(_output_bodies(kind, contract), separators=(",", ":"), allow_nan=False).encode()
                ),
            }
        )
    expected.update(status="passed", complete=True, passed=True)
    _require(_same(record, expected), "Capacity metadata, public prompt hashes or typed bounds differ")


def server_command(model: str, alias: str) -> list[str]:
    return [*base_server_command(model, alias), *ENGINE_ARGUMENTS, *RENDERING_ARGUMENTS]


def _tokenize_payload(alias, messages):
    return {
        "model": alias,
        "messages": messages,
        "add_generation_prompt": True,
        "continue_final_message": False,
        "add_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "return_token_strs": False,
    }


def _request_wire(path, payload, timeout):
    """Bounded loopback metadata only; retain raw failure bodies before validation."""
    body = b"" if payload is None else json.dumps(payload, allow_nan=False).encode()
    _require(len(body) <= WIRE_CAP, "Bounded frontend request required")
    method = "GET" if payload is None else "POST"
    request = Request(
        URL + path,
        data=None if payload is None else body,
        method=method,
        headers={} if payload is None else {"Content-Type": "application/json"},
    )
    result = {
        "method": method,
        "path": path,
        "request_body_base64": base64.b64encode(body).decode("ascii"),
        "request_bytes": len(body),
        "request_sha256": _sha(body),
        "http_status": None,
        "body_base64": "",
        "body_bytes": 0,
        "body_sha256": _sha(b""),
        "complete": False,
        "error_type": None,
        "content_length_header": None,
        "declared_content_length": None,
        "response_chunked": None,
        "response_length_before_read": None,
        "response_length_after_read": None,
    }
    try:
        try:
            response = build_opener(ProxyHandler({}), RejectRedirects()).open(request, timeout=timeout)
        except HTTPError as exc:
            response = exc
        with response:
            result["http_status"] = response.status
            header = response.getheader("Content-Length")
            result["content_length_header"] = header
            declared = int(header) if type(header) is str and header.isascii() and header.isdecimal() else None
            result["declared_content_length"] = declared
            before = getattr(response, "length", None)
            result["response_length_before_read"] = before if type(before) is int else None
            chunked = getattr(response, "chunked", False)
            result["response_chunked"] = chunked if type(chunked) is bool else None
            expected = result["response_length_before_read"]
            if expected is None and result["response_chunked"] is False:
                expected = declared
            try:
                raw = response.read(WIRE_CAP + 1)
            except IncompleteRead as exc:
                raw = exc.partial
                result["error_type"] = type(exc).__name__
            finally:
                after = getattr(response, "length", None)
                result["response_length_after_read"] = after if type(after) is int else None
            result["complete"] = (
                result["error_type"] is None
                and len(raw) <= WIRE_CAP
                and (expected is None or len(raw) == expected)
                and result["response_length_after_read"] in (None, 0)
            )
            result.update(
                body_base64=base64.b64encode(raw[:WIRE_CAP]).decode("ascii"),
                body_bytes=len(raw),
                body_sha256=_sha(raw[:WIRE_CAP]),
            )
    except (HTTPException, OSError) as exc:
        result["error_type"] = type(exc).__name__
    return result


def _wire_value(wire, path, payload):
    fields = {
        "method",
        "path",
        "request_body_base64",
        "request_bytes",
        "request_sha256",
        "http_status",
        "body_base64",
        "body_bytes",
        "body_sha256",
        "complete",
        "error_type",
        "content_length_header",
        "declared_content_length",
        "response_chunked",
        "response_length_before_read",
        "response_length_after_read",
    }
    _require(type(wire) is dict and set(wire) == fields, "Complete raw frontend wire evidence required")
    _require(type(wire["request_body_base64"]) is str, "Raw frontend request missing")
    try:
        body = base64.b64decode(wire["request_body_base64"], validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError("Invalid frontend request encoding") from exc
    _require(
        wire["method"] == ("GET" if payload is None else "POST")
        and wire["path"] == path
        and len(body) <= WIRE_CAP
        and wire["request_body_base64"] == base64.b64encode(body).decode("ascii")
        and type(wire["request_bytes"]) is int
        and wire["request_bytes"] == len(body)
        and wire["request_sha256"] == _sha(body),
        "Actual frontend request differs",
    )
    _require(
        body == b"" if payload is None else _same(read_json(body), payload),
        "Actual frontend request JSON differs",
    )
    _require(type(wire["body_base64"]) is str, "Raw frontend response missing")
    try:
        raw = base64.b64decode(wire["body_base64"], validate=True)
    except (ValueError, base64.binascii.Error) as exc:
        raise ValueError("Invalid frontend response encoding") from exc
    header = wire["content_length_header"]
    _require(header is None or type(header) is str, "Raw frontend length header missing")
    declared = int(header) if type(header) is str and header.isascii() and header.isdecimal() else None
    before, after, chunked = (
        wire["response_length_before_read"],
        wire["response_length_after_read"],
        wire["response_chunked"],
    )
    _require(
        type(wire["declared_content_length"]) is type(declared)
        and wire["declared_content_length"] == declared
        and all(x is None or type(x) is int and x >= 0 for x in (before, after))
        and type(chunked) is bool
        and (not chunked or before is None and after is None),
        "Actual frontend framing metadata differs",
    )
    expected = before if before is not None else declared if chunked is False else None
    complete = (
        len(raw) <= WIRE_CAP
        and (expected is None or len(raw) == expected)
        and after in (None, 0)
        and wire["error_type"] is None
    )
    _require(wire["complete"] is complete, "Frontend completeness contradicts measured framing")
    _require(
        len(raw) <= WIRE_CAP
        and base64.b64encode(raw).decode("ascii") == wire["body_base64"]
        and type(wire["body_bytes"]) is int
        and wire["body_bytes"] == len(raw)
        and wire["body_sha256"] == _sha(raw)
        and type(wire["http_status"]) is int
        and wire["http_status"] == 200
        and wire["complete"] is True
        and wire["error_type"] is None,
        "Actual complete HTTP200 frontend response required",
    )
    value = read_json(raw)
    _require(type(value) is dict, "Frontend response must be a JSON object")
    return value


def _verify_tokenize_wire(wire, alias, messages, expected_ids):
    value = _wire_value(wire, "/tokenize", _tokenize_payload(alias, messages))
    _require(
        set(value) == {"tokens", "count", "max_model_len", "token_strs"}
        and value["token_strs"] is None
        and _valid_ids(expected_ids)
        and _valid_ids(value.get("tokens"))
        and value["tokens"] == expected_ids
        and type(value.get("count")) is int
        and value["count"] == len(expected_ids)
        and type(value.get("max_model_len")) is int
        and value["max_model_len"] == 8192,
        "Actual served prompt token IDs differ; no offset is allowed",
    )
    return {"prompt_tokens": len(expected_ids), "prompt_token_ids_sha256": token_ids_sha256(expected_ids)}


def verify_rendering_identity(identity, attestation):
    """Reverify retained live template/probe bytes; no HTTP or saved PASS shortcut."""
    proof = identity.get("served_rendering")
    _require(
        type(proof) is dict
        and set(proof) == {"schema", "rendering_contract", "native_attestation_sha256", "tokenizer_info", "probes"}
        and type(proof["schema"]) is int
        and proof["schema"] == 1
        and _same(proof["rendering_contract"], rendering_contract())
        and proof["native_attestation_sha256"]
        == identity["native_attestation_sha256"]
        == attestation["native_attestation_sha256"],
        "Actual live rendering identity missing",
    )
    command = identity.get("command")
    _require(type(command) is list and all(type(x) is str for x in command), "Actual server command required")
    for flag, value in (("--chat-template", str(TEMPLATE_PATH)), ("--chat-template-content-format", "string")):
        _require(
            command.count(flag) == 1
            and command.index(flag) + 1 < len(command)
            and command[command.index(flag) + 1] == value,
            "Actual rendering override differs",
        )
    _require(command.count("--enable-tokenizer-info-endpoint") == 1, "Actual template inspection must be enabled")
    value = _wire_value(proof["tokenizer_info"], "/tokenizer_info", None)
    template = value.get("chat_template")
    _require(
        type(template) is str
        and {"bytes": len(template.encode()), "sha256": _sha(template.encode())}
        == attestation["served_assets"]["chat_template.jinja"]
        == TEMPLATE_DESCRIPTOR,
        "Actual resolved served template differs from pristine BASE",
    )
    rows = proof["probes"]
    _require(type(rows) is list and len(rows) == 2, "Actual system/user and user-only probes required")
    for row, (name, messages) in zip(rows, SYNTHETIC_PROBES, strict=True):
        _require(
            type(row) is dict
            and set(row) == {"name", "messages", "manual_token_ids", "wire"}
            and row["name"] == name
            and _same(row["messages"], list(messages)),
            "Actual probe identity differs",
        )
        native = next(x for x in attestation["prospective_rendering"]["synthetic_probes"] if x["name"] == name)
        _require(
            _valid_ids(row["manual_token_ids"]) and row["manual_token_ids"] == native["manual_token_ids"],
            "Actual probe does not match new native renderer proof",
        )
        _verify_tokenize_wire(row["wire"], identity["alias"], row["messages"], row["manual_token_ids"])
    return {
        "schema": 1,
        "rendering_contract": rendering_contract(),
        "native_attestation_sha256": identity["native_attestation_sha256"],
        "raw_proof_sha256": _sha(json.dumps(proof, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()),
        "actual_template": dict(TEMPLATE_DESCRIPTOR),
        "verified_probe_count": 2,
    }


def _record_live_rendering(identity, attestation, tokenizer, output):
    proof = {
        "schema": 1,
        "rendering_contract": rendering_contract(),
        "native_attestation_sha256": identity["native_attestation_sha256"],
        "tokenizer_info": {},
        "probes": [],
    }
    identity["served_rendering"] = proof
    proof["tokenizer_info"] = _request_wire("/tokenizer_info", None, 30)
    write_report(output, identity)
    for name, messages in SYNTHETIC_PROBES:
        messages = list(messages)
        ids = tokenizer.apply_chat_template(messages, **TOKENIZATION_KWARGS, **CAPACITY_ADDITIONAL_CALL_KWARGS)
        proof["probes"].append(
            {
                "name": name,
                "messages": messages,
                "manual_token_ids": ids,
                "wire": _request_wire("/tokenize", _tokenize_payload(identity["alias"], messages), 30),
            }
        )
        write_report(output, identity)
    verify_rendering_identity(identity, attestation)


def verify_served_prefix_evidence(record, capacity, alias):
    """Check every retained actual frontend request/response against admitted manual IDs."""
    _require(
        type(record) is dict
        and set(record) == {"schema", "alias", "capacity_sha256", "rendering_contract", "prefixes"}
        and type(record["schema"]) is int
        and record["schema"] == 1
        and record["alias"] == alias
        and _same(record["rendering_contract"], rendering_contract())
        and record["capacity_sha256"]
        == _sha(json.dumps(capacity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()),
        "Actual served common-prefix proof differs",
    )
    rows = record["prefixes"]
    _require(
        type(rows) is list and len(rows) == len(capacity["prefixes"]), "Complete served prefix denominator required"
    )
    _require(
        len({(x["kind"], x["id"]) for x in capacity["prefixes"]}) == len(rows), "Duplicate common prefix identity"
    )
    summary = []
    for row, expected in zip(rows, capacity["prefixes"], strict=True):
        verify_capacity_prefix_record(expected)
        _require(expected["fits"] is True, "Only context/output-admitted prefixes may be attested")
        _require(
            type(row) is dict
            and set(row) == {"kind", "id", "messages", "wire"}
            and row["kind"] == expected["kind"]
            and row["id"] == expected["id"]
            and _sha(json.dumps(row["messages"], sort_keys=True, allow_nan=False).encode())
            == expected["messages_sha256"],
            "Actual served prefix/message identity differs",
        )
        counts = _verify_tokenize_wire(row["wire"], alias, row["messages"], expected["prompt_token_ids"])
        summary.append(
            {"kind": row["kind"], "id": row["id"], "messages_sha256": expected["messages_sha256"], **counts}
        )
    return {
        "schema": 1,
        "alias": alias,
        "capacity_sha256": record["capacity_sha256"],
        "raw_proof_sha256": _sha(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()),
        "prefixes": summary,
    }


def verify_served_prefixes(alias, prefixes, capacity, *, timeout_seconds=30, observations=None):
    _require(
        type(timeout_seconds) in (int, float) and not isinstance(timeout_seconds, bool) and 0 < timeout_seconds <= 30,
        "Bounded frontend timeout required",
    )
    record = observations if observations is not None else {}
    _require(type(record) is dict and not record, "Fresh served-prefix proof accumulator required")
    record.update(
        {
            "schema": 1,
            "alias": alias,
            "capacity_sha256": _sha(
                json.dumps(capacity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ),
            "rendering_contract": rendering_contract(),
            "prefixes": [],
        }
    )
    _require(len(prefixes) == len(capacity["prefixes"]), "All common prefixes must be checked before generation")
    for prefix, expected in zip(prefixes, capacity["prefixes"], strict=True):
        kind, identifier, messages = prefix[:3]
        verify_capacity_prefix_record(expected)
        _require(
            expected["fits"] is True
            and kind == expected["kind"]
            and identifier == expected["id"]
            and _sha(json.dumps(messages, sort_keys=True, allow_nan=False).encode()) == expected["messages_sha256"],
            "Common prefix must match admitted manual capacity before HTTP",
        )
        record["prefixes"].append(
            {
                "kind": kind,
                "id": identifier,
                "messages": messages,
                "wire": _request_wire("/tokenize", _tokenize_payload(alias, messages), timeout_seconds),
            }
        )
        _verify_tokenize_wire(record["prefixes"][-1]["wire"], alias, messages, expected["prompt_token_ids"])
    verify_served_prefix_evidence(record, capacity, alias)
    return record


def verify_decoder_identity(info: dict) -> dict:
    effective = info.get("vllm_config", {}).get("structured_outputs_config")
    _require(
        type(effective) is dict
        and effective.get("backend") == "xgrammar"
        and effective.get("disable_any_whitespace") is True,
        "Actual server has another structured-output backend or whitespace policy",
    )
    return effective


def _port_open():
    with socket.socket() as connection:
        connection.settimeout(0.2)
        return connection.connect_ex(("127.0.0.1", PORT)) == 0


def _get_json(path, timeout):
    with build_opener(ProxyHandler({}), RejectRedirects()).open(Request(URL + path), timeout=timeout) as response:
        raw = response.read(1024**2 + 1)
    _require(len(raw) <= 1024**2, "Serving identity exceeds its metadata bound")
    value = read_json(raw)
    _require(type(value) is dict, "Serving identity must be an object")
    return value


def _process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rpartition(") ")[2].split()
        return {
            "pid": pid,
            "ppid": int(fields[1]),
            "pgrp": int(fields[2]),
            "session": int(fields[3]),
            "start_time_ticks": int(fields[19]),
            "state": fields[0],
        }
    except (OSError, ValueError, IndexError):
        return None


@contextmanager
def running_server(
    model,
    alias,
    output,
    environment,
    image_id,
    *,
    attestation_raw,
    attestation_sha256,
    tokenizer_root=Path("/inputs/native-tokenizer"),
):
    """Own one server group; no model warmup, grammar fallback or automatic restart."""
    attestation = verify_decoder_attestation(attestation_raw, attestation_sha256, image_id)
    _require(not _port_open(), "Loopback serving port is already occupied")
    command = server_command(model, alias)
    identity = {
        "schema": 1,
        "alias": alias,
        "model_root": model,
        "image_id": image_id,
        "command": command,
        "vllm_version": None,
        "installed_package_verification": {},
        "native_attestation_sha256": attestation_sha256,
        "requested_structured_outputs_config": ENGINE_CONFIG,
        "ready": False,
        "stopped": False,
        "port_free_before": True,
        "port_free_after": None,
    }
    identity_path, log_path = output / "serving-identity-base.json", output / "server-base.log"
    _require(not any(p.exists() or p.is_symlink() for p in (identity_path, log_path)), "Fresh server reports required")
    process, failure, cleanup_error = None, None, None
    with log_path.open("xb") as log:
        try:
            identity["installed_package_verification"] = verify_installed_packages(
                attestation, observations=identity["installed_package_verification"]
            )
            _require(tokenizer_root == TEMPLATE_PATH.parent, "Only the fixed admitted BASE renderer input may serve")
            identity["rendering_assets"] = verify_served_assets(tokenizer_root, attestation)
            tokenizer = load_capacity_tokenizer(tokenizer_root, attestation)
            identity["vllm_version"] = importlib.metadata.version("vllm")
            _require(identity["vllm_version"] == "0.32.0", "Pinned vLLM version required")
            process = subprocess.Popen(
                command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            identity["pid"] = process.pid
            identity["process_identity"] = _process_identity(process.pid)
            _require(
                identity["process_identity"] is not None
                and identity["process_identity"]["pgrp"] == process.pid
                and identity["process_identity"]["session"] == process.pid,
                "Serving process did not own a new process group/session",
            )
            write_report(identity_path, identity)
            deadline = time.monotonic() + READINESS_SECONDS
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Serving process exited before readiness")
                if time.monotonic() >= deadline:
                    raise RuntimeDeadline("Serving readiness exceeded its bound")
                try:
                    responses = [
                        _get_json(path, max(0.01, min(30, deadline - time.monotonic())))
                        for path in ("/v1/models", "/version", "/server_info?config_format=json")
                    ]
                except OSError:
                    time.sleep(min(1, max(0, deadline - time.monotonic())))
                    continue
                models, version, info = responses
                identity.update(models=models, server_version=version, server_info=info)
                verify_server_identity(models, version, info, alias, model)
                identity["effective_structured_outputs_config"] = verify_decoder_identity(info)
                write_report(identity_path, identity)
                break
            _record_live_rendering(identity, attestation, tokenizer, identity_path)
            identity["ready"] = True
            write_report(identity_path, identity)
            yield identity
        except BaseException as exc:
            failure = exc
            identity["failure_type"] = type(exc).__name__
            raise
        finally:
            try:
                if process is not None:
                    stop_process_group(process)
                    identity.update(stopped=True, returncode=process.returncode)
                stop_deadline = time.monotonic() + STOP_PORT_SECONDS
                while _port_open() and time.monotonic() < stop_deadline:
                    time.sleep(0.05)
                identity["port_free_after"] = not _port_open()
                _require(identity["port_free_after"], "Serving workers retained the loopback port")
            except BaseException as exc:
                cleanup_error = exc
                identity["cleanup_failure_type"] = type(exc).__name__
            finally:
                write_report(identity_path, identity)
            if cleanup_error is not None and failure is None:
                raise cleanup_error
