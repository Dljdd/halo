"""Actual public-image CPU decoder proof; no SDK, server, model or evaluation data."""

import argparse
import base64
import dataclasses
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import io
import json
import marshal
import os
import sys
import tokenize
import traceback
import types
from pathlib import Path

COMPONENT_SHA = "8d659c3c1fa369b7b6f72be1fe94a5799225e0039f23c8a379658273de6b8655"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
FILE_CAP = 2 * 1024**2
OUTPUT_CAP = 2 * 1024**2


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def descriptor(raw):
    return {"bytes": len(raw), "sha256": sha(raw)}


def read(path, cap=FILE_CAP):
    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("Canonical regular explicit input required")
    if path.resolve() != path:
        raise ValueError("Input aliases forbidden")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    if len(raw) > cap:
        raise ValueError("Bounded input exceeded")
    return raw


def decoded(raw):
    def pairs(rows):
        result = {}
        for name, value in rows:
            if name in result:
                raise ValueError("Duplicate JSON field")
            result[name] = value
        return result

    return json.loads(
        raw,
        object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


def verify_files(root, inventory):
    root = Path(root)
    if (
        root.resolve() != root
        or root.is_symlink()
        or not root.is_dir()
        or type(inventory) is not dict
        or not inventory
    ):
        raise ValueError("Explicit source root and inventory required")
    for name, expected in inventory.items():
        path = Path(name)
        if path.is_absolute() or path.as_posix() != name or any(x in (".", "..") for x in path.parts):
            raise ValueError("Noncanonical inventory path")
        raw = read(root / path)
        if descriptor(raw) != expected:
            raise ValueError("Staged source/helper pin differs")
    return sha(json.dumps(inventory, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pin(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def stable_code_constant(value):
    """Typed immutable CodeType constants; no marshal interning/reference flags."""
    if value is None or value is Ellipsis:
        return {"type": "none" if value is None else "ellipsis"}
    if type(value) in (bool, int, str):
        return {"type": type(value).__name__, "value": value}
    if type(value) is float:
        return {"type": "float", "hex": value.hex()}
    if type(value) is complex:
        return {"type": "complex", "real": value.real.hex(), "imag": value.imag.hex()}
    if type(value) is bytes:
        return {"type": "bytes", "hex": value.hex()}
    if isinstance(value, types.CodeType):
        return stable_code_payload(value)
    if type(value) is tuple:
        return {"type": "tuple", "items": [stable_code_constant(item) for item in value]}
    if type(value) is frozenset:
        return {"type": "frozenset", "items": sorted([stable_code_constant(item) for item in value], key=canonical)}
    raise ValueError("Unsupported immutable code constant: " + type(value).__name__)


def stable_code_payload(code):
    """Same immutable live-code scope as the old guard, without marshal representation state."""
    return {
        "type": "code",
        "co_code": code.co_code.hex(),
        "co_consts": [stable_code_constant(item) for item in code.co_consts],
        **{
            name: getattr(code, name)
            for name in (
                "co_argcount",
                "co_posonlyargcount",
                "co_kwonlyargcount",
                "co_nlocals",
                "co_stacksize",
                "co_flags",
                "co_name",
                "co_qualname",
                "co_filename",
                "co_firstlineno",
            )
        },
        **{name: list(getattr(code, name)) for name in ("co_names", "co_varnames", "co_freevars", "co_cellvars")},
        "co_exceptiontable": code.co_exceptiontable.hex(),
        "co_linetable": code.co_linetable.hex(),
    }


def stable_live_code_sha256(call):
    code = getattr(getattr(call, "__func__", call), "__code__", None)
    return pin(canonical(stable_code_payload(code)))["sha256"] if code is not None else None


CODE_IDENTITY_CONTRACT = "typed-immutable-CodeType-tree-v1-no-marshal-intern-flags"


def compiled_code_candidates(code):
    yield code
    for item in code.co_consts:
        if isinstance(item, types.CodeType):
            yield from compiled_code_candidates(item)


def verify_compiled_callable(value, module_raw, module_path, expected_descriptor):
    """Compile pinned module bytes without executing; compare exact live CodeType tree."""
    if descriptor(module_raw) != expected_descriptor:
        raise ValueError("Expected callable source bytes differ from recorded module pin")
    call = getattr(value, "__func__", value)
    actual_code = getattr(call, "__code__", None)
    if actual_code is None:
        raise ValueError("Actual Python callable CodeType required")
    if actual_code.co_filename != str(module_path) or call.__qualname__ != actual_code.co_qualname:
        raise ValueError("Actual callable qualname/code origin differs")
    # No module exec/import occurs here. Match the actual source location as well as
    # qualname: @overload may produce several same-name code objects in one file.
    compiled = compile(module_raw, str(module_path), "exec", dont_inherit=True, optimize=sys.flags.optimize)
    candidates = [
        item
        for item in compiled_code_candidates(compiled)
        if item.co_qualname == call.__qualname__ and item.co_firstlineno == actual_code.co_firstlineno
    ]
    if len(candidates) != 1:
        raise ValueError("Exact recorded-source callable location is absent or ambiguous")
    expected_code = candidates[0]
    expected_hash = pin(canonical(stable_code_payload(expected_code)))["sha256"]
    actual_hash = stable_live_code_sha256(call)
    if actual_hash != expected_hash:
        raise ValueError("Actual live code differs from independently compiled pinned source")
    encoding, _ = tokenize.detect_encoding(io.BytesIO(module_raw).readline)
    lines = module_raw.decode(encoding).splitlines(keepends=True)
    expected_source = "".join(inspect.getblock(lines[expected_code.co_firstlineno - 1 :]))
    actual_source = inspect.getsource(value)
    if actual_source != expected_source:
        raise ValueError("Actual callable source differs from recorded module source block")
    return {
        "contract": CODE_IDENTITY_CONTRACT,
        "expected_derivation": "compile-exact-pinned-module-bytes-no-execution",
        "expected_live_code_sha256": expected_hash,
        "actual_live_code_sha256": actual_hash,
        "equal": True,
        "module_file": {"path": str(module_path), **expected_descriptor},
        "qualname": call.__qualname__,
        "first_line": expected_code.co_firstlineno,
        "callable_source": descriptor(actual_source.encode("utf-8")),
        "expected_callable_source": descriptor(expected_source.encode("utf-8")),
        "compile_context": {
            "python_version": sys.version,
            "implementation": sys.implementation.name,
            "cache_tag": sys.implementation.cache_tag,
            "optimization": sys.flags.optimize,
            "dont_inherit": True,
        },
    }


def callable_receipt(value):
    source = inspect.getsourcefile(value) or inspect.getfile(value)
    path = Path(source).resolve()
    result = {
        "module": value.__module__,
        "qualname": value.__qualname__,
        "path": str(path),
        **descriptor(read(path)),
    }
    code = getattr(value, "__code__", None)
    if code is not None:
        result["historical_marshal_live_code_sha256_diagnostic"] = sha(marshal.dumps(code))
        result["live_code_sha256"] = stable_live_code_sha256(value)
        result["live_code_fingerprint_contract"] = CODE_IDENTITY_CONTRACT
    return result


def verify_callable_origin(value, expected_path, expected_descriptor, package):
    """Link the callable actually used to its verified installed Python source."""
    path = Path(expected_path)
    receipt = callable_receipt(value)
    if (
        receipt["module"].split(".")[0] != package
        or receipt["path"] != str(path)
        or path.resolve() != path
        or {key: receipt[key] for key in ("bytes", "sha256")} != expected_descriptor
    ):
        raise ValueError("Actual callable differs from verified installed source")
    module = sys.modules.get(receipt["module"])
    if module is None or getattr(module, "__file__", None) != str(path):
        raise ValueError("Actual callable module origin differs from installed source")
    code = getattr(value, "__code__", None)
    if code is not None and code.co_filename != str(path):
        raise ValueError("Actual callable code origin differs from installed source")
    return receipt


def verify_loaded_vendor_sources(sources):
    """Bind relevant already-loaded vendor modules without forbidding legitimate preloads."""
    checked = {}
    for name, expected in sources.items():
        module_name = name[:-3].replace("/", ".")
        if module_name.endswith(".__init__"):
            module_name = module_name[: -len(".__init__")]
        module = sys.modules.get(module_name)
        if module is None:
            continue
        path = Path(importlib.metadata.distribution(name.split("/")[0]).locate_file(name)).resolve()
        if getattr(module, "__file__", None) != str(path) or descriptor(read(path)) != expected:
            raise ValueError("Imported vendor module differs from verified installed file")
        checked[module_name] = {"path": str(path), **expected}
    return checked


def source_receipts(names):
    records = {}
    for name in sorted(names):
        package = name.split("/")[0]
        path = Path(importlib.metadata.distribution(package).locate_file(name)).resolve()
        records[name] = descriptor(read(path))
    return records


def persist(path, value):
    raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    if len(raw) > OUTPUT_CAP:
        raise ValueError("Probe output exceeds bounded metadata cap")
    partial = path.with_name(path.name + ".partial")
    with partial.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(partial, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def assert_project_modules(source_root, inventory):
    """Check the actual imported file for every project module, including namespace paths."""
    root = Path(source_root)
    checked = {}
    for name, module in tuple(sys.modules.items()):
        if name != "competition" and not name.startswith("competition."):
            continue
        if module is None:
            raise ValueError("Unresolved loaded project module")
        relative = Path(*name.split("."))
        source = getattr(module, "__file__", None)
        if source is None:
            locations = tuple(getattr(module, "__path__", ()))
            expected = root / relative
            if not locations or any(Path(path) != expected or Path(path).resolve() != expected for path in locations):
                raise ValueError("Project namespace escaped registered source root")
            checked[name] = {"namespace_paths": [str(expected)]}
            continue
        path = Path(source)
        allowed = (relative.with_suffix(".py"), relative / "__init__.py")
        matched = next((item for item in allowed if path == root / item), None)
        if matched is None or path.resolve() != path or matched.as_posix() not in inventory:
            raise ValueError("Loaded project module escaped registered source inventory")
        expected = inventory[matched.as_posix()]
        if descriptor(read(path)) != expected:
            raise ValueError("Loaded project module source hash differs")
        spec = getattr(module, "__spec__", None)
        if spec is None or spec.name != name or spec.origin != str(path):
            raise ValueError("Loaded project module import origin differs")
        checked[name] = {"path": str(path), **expected}
    return checked


def load_frontend(source_root, inventory, helper_root, helper_inventory):
    """Reject ambient project modules and execute only the explicitly verified helper."""
    if any(name == "competition" or name.startswith("competition.") for name in sys.modules):
        raise ValueError("Preloaded project modules forbidden before probe imports")
    if "SYNTHETIC" in sys.modules:
        raise ValueError("Preloaded synthetic helper forbidden")
    verify_files(source_root, inventory)
    verify_files(helper_root, helper_inventory)
    sys.path.insert(0, str(source_root))
    importlib.invalidate_caches()
    modules = {
        name: importlib.import_module(name)
        for name in (
            "competition.ledgerpe_executor.server",
            "competition.ledgerpe_executor.claims",
            "competition.ledgerpay.protocol",
        )
    }
    helper = Path(helper_root) / "SYNTHETIC.py"
    spec = importlib.util.spec_from_file_location("SYNTHETIC", helper)
    if spec is None or spec.loader is None or spec.origin != str(helper):
        raise ValueError("Synthetic helper import origin differs before execution")
    module = importlib.util.module_from_spec(spec)
    if Path(module.__file__) != helper or descriptor(read(helper)) != helper_inventory["SYNTHETIC.py"]:
        raise ValueError("Synthetic helper path or hash differs before execution")
    sys.modules["SYNTHETIC"] = module
    spec.loader.exec_module(module)
    if Path(module.__file__) != helper or descriptor(read(helper)) != helper_inventory["SYNTHETIC.py"]:
        raise ValueError("Executed synthetic helper differs")
    imported = assert_project_modules(source_root, inventory)
    return modules, module, imported


def production_request(contract, messages):
    """Construct current production parameters and wire bytes, without completing a request."""
    if contract is None:
        from competition.ledgerpay.policy import (  # noqa: PLC0415 - Optional verified frontend.
            ChatPolicy,
        )

        client = ChatPolicy(
            "http://127.0.0.1:8000/v1",
            "ledgerpe-i-native-synthetic",
            api_key_env="",
            seed=0,
            request_limit=24,
            max_output_tokens=8,
        )
        parameters = client.parameters
    else:
        from competition.ledgerpe_executor.client import (  # noqa: PLC0415 - Optional verified frontend.
            ExecutorClient,
        )

        client = ExecutorClient("http://127.0.0.1:8000/v1", "ledgerpe-i-native-synthetic", seed=0)
        parameters = client.parameters_for_contract(contract)
    payload = {**parameters, "messages": messages}
    wire = json.dumps(payload, allow_nan=False).encode()
    if client.request_traces:
        raise ValueError("CPU fixture unexpectedly completed a transport request")
    return payload, wire


def execute(inputs, result):
    if (
        set(inputs)
        != {
            "schema",
            "image_id",
            "source_root",
            "source_files",
            "source_inventory_sha256",
            "helper_files",
            "component_path",
            "component_sha256",
            "tokenizer_path",
            "public_component_output",
        }
        or type(inputs["schema"]) is not int
        or inputs["schema"] != 1
        or inputs["image_id"] != IMAGE
    ):
        raise ValueError("Exact native probe input contract required")
    result["code_identity_observer"] = {
        "revision": "public-native-r2",
        "contract": CODE_IDENTITY_CONTRACT,
        "historical_marshal_is_diagnostic_only": True,
    }
    result["stage"] = "source_before_project_import"
    actual = verify_files(inputs["source_root"], inputs["source_files"])
    if actual != inputs["source_inventory_sha256"]:
        raise ValueError("Whole registered source digest differs")
    helper = Path(__file__).resolve().parent
    if set(inputs["helper_files"]) != {"PROBE.py", "SYNTHETIC.py"}:
        raise ValueError("Exact two helper sources required")
    verify_files(helper, inputs["helper_files"])
    raw = read(Path(inputs["component_path"]))
    if inputs["component_sha256"] != COMPONENT_SHA or sha(raw) != COMPONENT_SHA:
        raise ValueError("Historical component raw bytes differ")
    component = decoded(raw)
    modules, synthetic, imported = load_frontend(
        inputs["source_root"], inputs["source_files"], helper, inputs["helper_files"]
    )
    server = modules["competition.ledgerpe_executor.server"]
    claims = modules["competition.ledgerpe_executor.claims"]
    EXECUTOR_CONTRACT_VERSION = claims.EXECUTOR_CONTRACT_VERSION
    contract_violations = claims.contract_violations
    parse_action = modules["competition.ledgerpay.protocol"].parse_action
    examples, negatives = synthetic.examples, synthetic.negatives
    result["actual_imported_project_modules"] = imported
    native = server._verify_component_attestation(raw, COMPONENT_SHA, IMAGE)
    result.update(
        historical_component_reference=descriptor(raw),
        source_inventory_sha256=actual,
        frontend_source_files={
            name: inputs["source_files"][name]
            for name in (
                "competition/ledgerpe_executor/claims.py",
                "competition/ledgerpe_executor/schema.py",
            )
        },
    )
    result["stage"] = "actual_installed_packages"
    versions = {name: importlib.metadata.version(name) for name in component["installed_versions"] if name != "modal"}
    expected_versions = {name: value for name, value in component["installed_versions"].items() if name != "modal"}
    if versions != expected_versions:
        raise ValueError("Installed versions differ from actual historical component")
    sources = source_receipts(
        set(component["installed_source_files"]) | set(server.RENDERER_SOURCE_FILES) | {"xgrammar/matcher.py"}
    )
    if any(sources[name] != expected for name, expected in component["installed_source_files"].items()):
        raise ValueError("Actual historical installed source changed")
    result.update(installed_versions=versions, installed_source_files=sources)
    try:
        deployment_version = importlib.metadata.version("modal")
    except importlib.metadata.PackageNotFoundError:
        deployment_version = None
    result["deployment_sdk_observation"] = {"modal": deployment_version, "required_by_probe": False}

    def bound_callable(label, value, relative):
        path = Path(importlib.metadata.distribution(relative.split("/")[0]).locate_file(relative)).resolve()
        receipt = verify_callable_origin(value, path, sources[relative], relative.split("/")[0])
        receipt["independent_compilation"] = verify_compiled_callable(value, read(path), path, sources[relative])
        previous = component.get("actual_callables", {}).get(label)
        receipt["historical_marshal_comparison_diagnostic"] = {
            "historical": previous.get("live_code_sha256") if previous is not None else None,
            "actual": receipt.get("historical_marshal_live_code_sha256_diagnostic"),
            "admission_gate": False,
        }
        return receipt

    result["stage"] = "actual_native_request_and_config_types"
    torch = importlib.import_module("torch")
    if torch.cuda.is_initialized():
        raise ValueError("CUDA already initialized")
    request_type = importlib.import_module("vllm.entrypoints.openai.chat_completion.protocol").ChatCompletionRequest
    backend = importlib.import_module("vllm.v1.structured_output.backend_xgrammar")
    config_type = importlib.import_module("vllm.config.structured_outputs").StructuredOutputsConfig
    result["actual_imported_vendor_modules"] = verify_loaded_vendor_sources(sources)
    engine_config = config_type(**server.ENGINE_CONFIG)
    if engine_config.backend != "xgrammar" or engine_config.disable_any_whitespace is not True:
        raise ValueError("Actual typed decoder config differs")
    result["actual_callables"] = {
        "ChatCompletionRequest.to_sampling_params": bound_callable(
            "ChatCompletionRequest.to_sampling_params",
            request_type.to_sampling_params,
            "vllm/entrypoints/openai/chat_completion/protocol.py",
        ),
        "validate_xgrammar_grammar": bound_callable(
            "validate_xgrammar_grammar",
            backend.validate_xgrammar_grammar,
            "vllm/v1/structured_output/backend_xgrammar.py",
        ),
    }
    result["stage"] = "actual_installed_frontend_protocol_fields"
    token_protocol = importlib.import_module("vllm.entrypoints.serve.tokenize.protocol")
    response_fields = set(token_protocol.TokenizeResponse.model_fields)
    if response_fields != {"count", "max_model_len", "tokens", "token_strs"}:
        raise ValueError("Actual tokenize response schema differs")
    token_request = token_protocol.TokenizeChatRequest.model_validate(
        {
            "model": "ledgerpe-i-native-synthetic",
            "messages": [dict(x) for x in server.SYNTHETIC_PROBES[1][1]],
            "add_generation_prompt": True,
            "continue_final_message": False,
            "add_special_tokens": False,
            "return_token_strs": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    for key, expected in {
        "add_generation_prompt": True,
        "continue_final_message": False,
        "add_special_tokens": False,
        "return_token_strs": False,
    }.items():
        if getattr(token_request, key) is not expected:
            raise ValueError("Actual tokenize request flag differs")
    chat_parameters = token_request.build_chat_params("manual-placeholder-template", "string")
    if chat_parameters.chat_template_content_format != "string" or chat_parameters.chat_template_kwargs != {
        "enable_thinking": False,
        "add_generation_prompt": True,
        "continue_final_message": False,
    }:
        raise ValueError("Actual tokenize chat parameters differ")
    response_dump = token_protocol.TokenizeResponse(count=1, max_model_len=8192, tokens=[1]).model_dump()
    if set(response_dump) != response_fields or response_dump["token_strs"] is not None:
        raise ValueError("Actual tokenize response dump shape differs")
    if "return_token_ids" not in request_type.model_fields:
        raise ValueError("Actual chat request lacks prompt token-ID support")
    token_chat = request_type.model_validate(
        {
            "model": "ledgerpe-i-native-synthetic",
            "messages": [dict(x) for x in server.SYNTHETIC_PROBES[1][1]],
            "return_token_ids": True,
            "add_generation_prompt": True,
            "continue_final_message": False,
            "add_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    if token_chat.return_token_ids is not True:
        raise ValueError("Actual chat request discarded prompt token-ID flag")
    frontend_type = importlib.import_module("vllm.entrypoints.launchers.cli_args").BaseFrontendArgs
    frontend_fields = {field.name for field in dataclasses.fields(frontend_type)}
    required_flags = {
        "chat_template",
        "chat_template_content_format",
        "enable_tokenizer_info_endpoint",
    }
    if not required_flags <= frontend_fields:
        raise ValueError("Actual frontend flag definitions missing")
    result["actual_frontend_protocol_introspection"] = {
        "TokenizeResponse_fields": sorted(response_fields),
        "synthetic_response_model_dump": response_dump,
        "TokenizeChatRequest_dump": token_request.model_dump(),
        "ChatCompletionRequest_return_token_ids_preserved": True,
        "frontend_flag_definitions": sorted(required_flags),
        "actual_cli_parser_or_route_or_server_executed": False,
    }
    result["actual_imported_vendor_modules"] = verify_loaded_vendor_sources(sources)
    result["stage"] = "actual_BASE_tokenizer_manual_synthetic_prefixes"
    tokenizer_path = Path(inputs["tokenizer_path"])
    for name, expected in native["served_assets"].items():
        cap = 64 * 1024**2 if name == "tokenizer.json" else FILE_CAP
        if descriptor(read(tokenizer_path / name, cap)) != expected:
            raise ValueError("Actual BASE tokenizer asset differs")
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        str(tokenizer_path), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.chat_template != (tokenizer_path / "chat_template.jinja").read_text():
        raise ValueError("Pristine BASE template differs")
    result["actual_callables"]["Tokenizer.apply_chat_template"] = bound_callable(
        "Tokenizer.apply_chat_template",
        tokenizer.apply_chat_template,
        "transformers/tokenization_utils_base.py",
    )
    result["actual_callables"]["Tokenizer.encode"] = bound_callable(
        "Tokenizer.encode", tokenizer.encode, "transformers/tokenization_utils_base.py"
    )
    result["actual_imported_vendor_modules"] = verify_loaded_vendor_sources(sources)
    probes = []
    for name, messages in server.SYNTHETIC_PROBES:
        actual_messages = [dict(x) for x in messages]
        ids = tokenizer.apply_chat_template(
            actual_messages,
            **server.TOKENIZATION_KWARGS,
            **server.CAPACITY_ADDITIONAL_CALL_KWARGS,
        )
        if type(ids) is not list or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise ValueError("Manual tokenizer did not return exact flat token IDs")
        probes.append(
            {
                "name": name,
                "messages": actual_messages,
                "manual_token_ids": ids,
                "renderer_token_ids": None,
            }
        )
    result["stage"] = "actual_xgrammar_dynamic_request_compile_and_match"
    xgr = importlib.import_module("xgrammar")
    vocab_size = decoded(read(tokenizer_path / "config.json"))["text_config"]["vocab_size"]
    result["actual_callables"].update(
        {
            "TokenizerInfo.from_huggingface": bound_callable(
                "TokenizerInfo.from_huggingface",
                xgr.TokenizerInfo.from_huggingface,
                "xgrammar/tokenizer_info.py",
            ),
            "GrammarCompiler.compile_json_schema": bound_callable(
                "GrammarCompiler.compile_json_schema",
                xgr.GrammarCompiler.compile_json_schema,
                "xgrammar/compiler.py",
            ),
            "GrammarMatcher.accept_string": bound_callable(
                "GrammarMatcher.accept_string",
                xgr.GrammarMatcher.accept_string,
                "xgrammar/matcher.py",
            ),
        }
    )
    result["actual_imported_vendor_modules"] = verify_loaded_vendor_sources(sources)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    envs = importlib.import_module("vllm.envs")
    compiler = xgr.GrammarCompiler(
        info,
        max_threads=4,
        cache_enabled=True,
        cache_limit_bytes=envs.VLLM_XGRAMMAR_CACHE_MB * 1024**2,
    )

    def accepted(grammar, text):
        matcher = xgr.GrammarMatcher(grammar, terminate_without_stop_token=True)
        return bool(matcher.accept_string(text)) and bool(matcher.is_completed()) and bool(matcher.is_terminated())

    cases = examples()
    proofs = []
    results = []
    first = None
    result["capability_case_results"] = results
    for name, contract, body in cases:
        schema = contract.schema()
        schema_raw = compact(schema)
        _payload, wire = production_request(contract, [dict(x) for x in server.SYNTHETIC_PROBES[1][1]])
        result.setdefault("actual_request_wire_proofs", []).append(
            {
                "name": name,
                "request_body_base64": base64.b64encode(wire).decode("ascii"),
                "request_body_sha256": sha(wire),
                "parameters_source": "ExecutorClient.parameters_for_contract",
            }
        )
        request = request_type.model_validate(decoded(wire))
        if request.n != 1 or request.return_token_ids is not True or request.add_special_tokens is not False:
            raise ValueError("Actual native request lost production executor flags")
        sampling = request.to_sampling_params(max_tokens=768, default_sampling_params={})
        preserved = compact(sampling.structured_outputs.json)
        if preserved != schema_raw or sampling.max_tokens != 768:
            raise ValueError("Actual Pydantic/sampling schema changed ordered bytes")
        backend.validate_xgrammar_grammar(sampling)
        result["actual_native_execution"] = True
        result.setdefault("dynamic_schema_attempts", []).append(
            {"name": name, "schema_sha256": sha(schema_raw), "stage": "compiling"}
        )
        grammar = compiler.compile_json_schema(schema_raw.decode(), any_whitespace=False, separators=(",", ":"))
        text = compact(body).decode()
        if contract_violations(text, contract) or not accepted(grammar, text):
            raise ValueError("Actual grammar rejected faithful manual positive")
        parse_action(text)
        result["dynamic_schema_attempts"][-1]["stage"] = "compiled_and_positive_accepted"
        contract_raw = compact(contract.public_payload())
        proofs.append(
            {
                "contract_raw_utf8": contract_raw.decode(),
                "contract_sha256": sha(contract_raw),
                "schema_raw_utf8": schema_raw.decode(),
                "schema_sha256": sha(schema_raw),
                "preserved_schema_sha256": sha(preserved),
                "compiled": True,
            }
        )
        results.append(
            {
                "name": name,
                "expected_accepted": True,
                "actual_accepted": True,
                "response_sha256": sha(text.encode()),
            }
        )
        if first is None:
            first = grammar
    for name, text in negatives(cases[0]):
        actual_accepted = accepted(first, text)
        results.append(
            {
                "name": name,
                "expected_accepted": False,
                "actual_accepted": actual_accepted,
                "response_sha256": sha(text.encode()),
            }
        )
        if actual_accepted:
            result["capability_case_results"] = results
            raise ValueError("Actual grammar accepted constrained response mutation")
    _plain_payload, plain_wire = production_request(None, [dict(x) for x in server.SYNTHETIC_PROBES[0][1]])
    result["actual_plain_request_wire_proof"] = {
        "request_body_base64": base64.b64encode(plain_wire).decode("ascii"),
        "request_body_sha256": sha(plain_wire),
        "parameters_source": "ChatPolicy.parameters",
    }
    plain = request_type.model_validate(decoded(plain_wire))
    if plain.to_sampling_params(max_tokens=8, default_sampling_params={}).structured_outputs is not None:
        raise ValueError("Plain canary-style request unexpectedly constrained")
    if torch.cuda.is_initialized():
        raise ValueError("Probe initialized CUDA")
    if verify_files(inputs["source_root"], inputs["source_files"]) != actual:
        raise ValueError("Registered source changed during native probe")
    result.update(
        status="passed",
        stage="complete",
        prospective_rendering={
            "rendering_contract": server.rendering_contract(),
            "actual_live_frontend_checked": False,
            "checks": {
                "installed_renderer_sources_verified": True,
                "actual_vendor_renderer_executed": False,
                "chat_prompt_token_ids_supported": True,
                "dynamic_request_schemas_preserved": True,
                "dynamic_schemas_compiled": True,
                "plain_requests_unconstrained": True,
            },
            "synthetic_probes": probes,
            "dynamic_schema_proofs": proofs,
            "capability_cases": {
                "positive_count": len(cases),
                "positive_accepted": len(cases),
                "negative_count": 20,
                "negative_rejected": 20,
                "probe_source_sha256": sha(read(Path(__file__).resolve())),
                "executor_contract_version": EXECUTOR_CONTRACT_VERSION,
            },
        },
        capability_case_results=results,
        actual_cli_checked=False,
        actual_engine_or_server_checked=False,
        CUDA_initialized=False,
    )
    # A new component records these actual checks; the historical component stays unchanged.
    ordered_schema = compact(server.finish_schema())
    ordered_request = request_type.model_validate(
        {
            "model": "ledgerpe-public-native-synthetic",
            "messages": [{"role": "user", "content": "Schema validation only."}],
            "temperature": 0,
            "max_tokens": 768,
            "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "ledgerpe_finish_v1", "strict": True, "schema": server.finish_schema()},
            },
        }
    )
    ordered_sampling = ordered_request.to_sampling_params(max_tokens=768, default_sampling_params={})
    if compact(ordered_sampling.structured_outputs.json) != ordered_schema:
        raise ValueError("Actual common ordered schema changed during request normalization")
    backend.validate_xgrammar_grammar(ordered_sampling)
    if compiler.compile_json_schema(ordered_schema.decode(), any_whitespace=False, separators=(",", ":")) is None:
        raise ValueError("Actual common ordered schema did not compile")
    if torch.cuda.is_initialized():
        raise ValueError("Public component probe initialized CUDA")
    signature = server.config_tokenizer_signature(read(tokenizer_path / "config.json"))
    if signature != native["config_tokenizer_signature"]:
        raise ValueError("Actual public tokenizer vocabulary or special-token signature changed")
    public_component = {
        "schema": 1,
        "purpose": server.ATTESTATION_PURPOSE,
        "status": "passed",
        "image_id": IMAGE,
        "model": server.MODEL,
        "revision": server.REVISION,
        "actual_native_execution": True,
        "cpu_only": True,
        "model_inference_performed": False,
        "weights_loaded": False,
        "actual_cli_checked": False,
        "actual_engine_or_server_checked": False,
        "actual_server_cli_and_effective_backend_required_before_generation": True,
        "engine_config_type_validated": True,
        "ordered_schema": descriptor(ordered_schema),
        "engine_config": dict(server.ENGINE_CONFIG),
        "server_cli_tokens": list(server.ENGINE_ARGUMENTS),
        "planned_server_cli_tokens": list(server.ENGINE_ARGUMENTS),
        "checks": {
            name: True
            for name in (
                "installed_versions_and_source_verified",
                "request_schema_preserved",
                "schema_compiled",
                "plain_requests_unconstrained",
                "tokenizer_template_verified",
            )
        },
        "installed_versions": dict(versions),
        "installed_source_files": dict(sources),
        "served_assets": {
            name: descriptor(read(tokenizer_path / name, 64 * 1024**2 if name == "tokenizer.json" else FILE_CAP))
            for name in server.SERVED_ASSETS
        },
        "config_tokenizer_signature": signature,
        "tokenization_kwargs": dict(server.TOKENIZATION_KWARGS),
        "source_inventory_sha256": actual,
        "actual_synthetic_renderer": {
            "additional_call_kwargs": dict(server.CAPACITY_ADDITIONAL_CALL_KWARGS),
            "rendered_token_count": len(probes[0]["manual_token_ids"]),
            "rendered_token_ids_sha256": server.token_ids_sha256(probes[0]["manual_token_ids"]),
            "synthetic_manual_messages_sha256": sha(compact(probes[0]["messages"])),
        },
        "actual_callables": dict(result["actual_callables"]),
        "code_identity_observer": dict(result["code_identity_observer"]),
        "deployment_sdk_observation": result["deployment_sdk_observation"],
        "historical_component_reference": descriptor(raw),
    }
    public_raw = json.dumps(public_component, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    server._verify_component_attestation(public_raw, sha(public_raw), IMAGE)
    persist(Path(inputs["public_component_output"]), public_component)
    result["component"] = {"raw_utf8": public_raw.decode(), **descriptor(public_raw)}
    result["actual_imported_project_modules"] = assert_project_modules(inputs["source_root"], inputs["source_files"])
    result["actual_imported_vendor_modules"] = verify_loaded_vendor_sources(sources)
    envelope_raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    server.verify_decoder_attestation(envelope_raw, sha(envelope_raw), IMAGE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    sys.dont_write_bytecode = True
    result = {
        "schema": 2,
        "purpose": "ledgerpe_executor_rendering_dynamic_decoder_native",
        "status": "failed",
        "image_id": IMAGE,
        "actual_native_execution": False,
        "cpu_only": True,
        "weights_loaded": False,
        "model_inference_performed": False,
        "actual_cli_checked": False,
        "actual_engine_or_server_checked": False,
        "stage": "input_metadata",
    }
    try:
        execute(decoded(read(args.inputs)), result)
    except BaseException as exc:
        result.update(
            status="failed",
            error_type=type(exc).__name__,
            failure_frames=[
                {"filename": x.filename, "function": x.name, "line": x.lineno}
                for x in traceback.extract_tb(exc.__traceback__)[-8:]
            ],
        )
        traceback.print_exc()
    finally:
        persist(args.output, result)
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
