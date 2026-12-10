"""Verify historical provenance and active source identities without native execution."""

import ast
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from archives import HISTORICAL_PUBLIC42, NATIVE_REFERENCE

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent


def pin(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def dump(node):
    return ast.dump(node, include_attributes=False)


def functions(module):
    return {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}


def module_without_top_imports(raw):
    tree = ast.parse(raw)
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    return tree


def verify_observer_delta(original_raw, observed_raw):
    original, observed = ast.parse(original_raw), ast.parse(observed_raw)
    old_funcs, observed_funcs = functions(original), functions(observed)
    additions = {
        "canonical",
        "pin",
        "stable_code_constant",
        "stable_code_payload",
        "stable_live_code_sha256",
        "compiled_code_candidates",
        "verify_compiled_callable",
    }
    assert set(observed_funcs) - set(old_funcs) == additions
    assert set(old_funcs) <= set(observed_funcs)
    expected_receipt = ast.get_source_segment(original_raw.decode(), old_funcs["callable_receipt"]).replace(
        'result["live_code_sha256"] = sha(marshal.dumps(code))',
        'result["historical_marshal_live_code_sha256_diagnostic"] = sha(marshal.dumps(code))\n'
        '        result["live_code_sha256"] = stable_live_code_sha256(value)\n'
        '        result["live_code_fingerprint_contract"] = CODE_IDENTITY_CONTRACT',
    )
    assert dump(observed_funcs["callable_receipt"]) == dump(ast.parse(expected_receipt).body[0])
    old_exec, observed_exec = old_funcs["execute"], observed_funcs["execute"]
    old_bound, observed_bound = functions(old_exec)["bound_callable"], functions(observed_exec)["bound_callable"]
    expected_bound = """def bound_callable(label, value, relative):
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
"""
    assert dump(observed_bound) == dump(ast.parse(expected_bound).body[0])
    observer_assignment = ast.parse(
        'result["code_identity_observer"] = {"revision": "public-native-r2", "contract": CODE_IDENTITY_CONTRACT, '
        '"historical_marshal_is_diagnostic_only": True}'
    ).body[0]
    assert sum(dump(node) == dump(observer_assignment) for node in observed_exec.body) == 1
    observed_exec.body = [
        old_bound if node is observed_bound else node
        for node in observed_exec.body
        if dump(node) != dump(observer_assignment)
    ]
    component = next(
        node.value
        for node in observed_exec.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "public_component"
    )
    positions = [
        index
        for index, key in enumerate(component.keys)
        if isinstance(key, ast.Constant) and key.value == "code_identity_observer"
    ]
    assert len(positions) == 1
    position = positions[0]
    assert dump(component.values[position]) == dump(
        ast.parse('dict(result["code_identity_observer"])', mode="eval").body
    )
    del component.keys[position], component.values[position]
    for name in old_funcs:
        actual = old_funcs[name] if name == "callable_receipt" else observed_funcs[name]
        assert dump(actual) == dump(old_funcs[name]), name


def verify_helper_cohort(directory):
    inputs = json.loads((directory / "inputs.json").read_bytes())
    contract = json.loads((directory / "proof-contract.json").read_bytes())
    assert pin((directory / "PROBE.py").read_bytes()) == contract["probe"]
    assert pin((directory / "inputs.json").read_bytes()) == contract["inputs"]
    for name, expected in inputs["helper_files"].items():
        assert pin((directory / name).read_bytes()) == expected
    assert pin((directory / "historical-component.json").read_bytes())["sha256"] == inputs["component_sha256"]
    return inputs, contract


def verify_source_inventory(directory, inputs):
    for name, expected in inputs["source_files"].items():
        relative = Path(name)
        assert not relative.is_absolute() and ".." not in relative.parts
        assert pin((directory / relative).read_bytes()) == expected, name
    inventory_raw = json.dumps(inputs["source_files"], sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(inventory_raw).hexdigest() == inputs["source_inventory_sha256"]


def verify_native_consumers(historical, active):
    server_name = "competition/ledgerpe_executor/server.py"
    evaluator_name = "competition/ledgerpe_public/evaluate.py"
    old_server = functions(ast.parse((historical / server_name).read_bytes()))
    server = functions(ast.parse((active / server_name).read_bytes()))
    for name in ("_verify_component_attestation", "verify_decoder_attestation"):
        assert dump(server[name]) == dump(old_server[name]), name
    old_evaluator = functions(ast.parse((historical / evaluator_name).read_bytes()))
    evaluator = functions(ast.parse((active / evaluator_name).read_bytes()))
    assert dump(evaluator["select_native_proof"]) == dump(old_evaluator["select_native_proof"])
    for name in ("competition/ledgerpe_executor/claims.py", "competition/ledgerpe_executor/schema.py"):
        assert (active / name).read_bytes() == (historical / name).read_bytes(), name


def main():
    with tempfile.TemporaryDirectory(prefix="ledgerpe-native-contract-") as temporary:
        references = NATIVE_REFERENCE.extract(Path(temporary) / "reference")
        historical = HISTORICAL_PUBLIC42.extract(Path(temporary) / "public42")
        original_inputs, _ = verify_helper_cohort(references / "r1")
        observed_inputs, observed_contract = verify_helper_cohort(references / "r8")
        active_inputs, active_contract = verify_helper_cohort(ROOT)
        normalized_observed = json.loads(json.dumps(observed_inputs))
        normalized_observed["helper_files"]["PROBE.py"] = original_inputs["helper_files"]["PROBE.py"]
        assert normalized_observed == original_inputs
        assert (references / "r1/SYNTHETIC.py").read_bytes() == (references / "r8/SYNTHETIC.py").read_bytes()
        verify_observer_delta((references / "r1/PROBE.py").read_bytes(), (references / "r8/PROBE.py").read_bytes())
        assert dump(module_without_top_imports((ROOT / "PROBE.py").read_bytes())) == dump(
            module_without_top_imports((references / "r8/PROBE.py").read_bytes())
        )
        assert dump(module_without_top_imports((ROOT / "SYNTHETIC.py").read_bytes())) == dump(
            module_without_top_imports((references / "r8/SYNTHETIC.py").read_bytes())
        )
        assert len(active_inputs["source_files"]) == 34
        assert set(active_inputs["source_files"]) == set(observed_inputs["source_files"])
        normalized = dict(active_inputs)
        for name in ("helper_files", "source_files", "source_inventory_sha256"):
            normalized[name] = observed_inputs[name]
        assert normalized == observed_inputs
        assert original_inputs["source_files"] == observed_inputs["source_files"]
        verify_source_inventory(historical, observed_inputs)
        verify_source_inventory(SOURCE, active_inputs)
        verify_native_consumers(historical, SOURCE)
        assert (ROOT / "historical-component.json").read_bytes() == (
            references / "r8/historical-component.json"
        ).read_bytes()
        assert (
            active_contract["scientific_equivalence"]["installed_versions"]
            == observed_contract["scientific_equivalence"]["installed_versions"]
        )
        result = {
            "status": "SOURCE_CONTRACT_REVIEW_PASSED_NOT_NEW_NATIVE_EVIDENCE",
            "checks": {
                "historical_R1_and_actual_R8_helper_bytes_preserved": True,
                "historical_R8_scientific_execute_AST_exact_except_original_observer_delta": True,
                "active_probe_and_synthetic_AST_exact_except_top_import_placement": True,
                "all34_historical_and_all34_active_source_pins_verified": True,
                "actual_native_validators_and_public_equivalence_consumer_AST_exact": True,
                "native_bound_claims_and_schema_bytes_unchanged": True,
            },
            "historical_R8_probe": observed_contract["probe"],
            "historical_R8_inputs": observed_contract["inputs"],
            "active_probe": active_contract["probe"],
            "active_inputs": active_contract["inputs"],
            "active_source_inventory_sha256": active_inputs["source_inventory_sha256"],
            "historical_archives_are_active_runtime": False,
            "new_actual_native_execution_performed": False,
            "native_imports": 0,
            "provider_calls": 0,
            "model_calls": 0,
        }
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
