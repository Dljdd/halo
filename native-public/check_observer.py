"""Small stdlib-only observer checks; never execute the native probe."""

import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

from archives import NATIVE_REFERENCE


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    root = Path(__file__).resolve().parent
    probe = load(root / "PROBE.py", "public_r2_source_only_observer_test")
    original = (root.parent / "recipes/k96/native/kdata.py").read_text()
    historical = NATIVE_REFERENCE.verified_files()["r8/PROBE.py"].decode()
    current = (root / "PROBE.py").read_text()
    utility_names = ("canonical", "pin", "stable_code_constant", "stable_code_payload", "stable_live_code_sha256")

    def functions(text):
        return {
            n.name: ast.dump(n, include_attributes=False)
            for n in ast.parse(text).body
            if isinstance(n, ast.FunctionDef)
        }

    old_functions, new_functions = functions(original), functions(current)
    historical_functions = functions(historical)
    assert all(old_functions[name] == new_functions[name] == historical_functions[name] for name in utility_names)
    checks = {"K001d_and_actual_R8_utility_five_function_ASTs_exact": True}
    with tempfile.TemporaryDirectory(prefix="ledgerpe-public-observer-") as directory:
        path = Path(directory) / "fixture.py"
        raw = b'def observed(value):\n    return ("runtime literal with spaces! 394813", value + 7)\n\nclass Bound:\n    @classmethod\n    def call(cls, value):\n        return value * 3\n'
        path.write_bytes(raw)
        fixture = load(path, "public_r2_observer_fixture")
        expected = probe.descriptor(raw)
        before = probe.verify_compiled_callable(fixture.observed, raw, path, expected)
        sys.intern(fixture.observed.__code__.co_consts[1])
        after = probe.verify_compiled_callable(fixture.observed, raw, path, expected)
        assert before["actual_live_code_sha256"] == after["actual_live_code_sha256"]
        checks["same_code_sys_intern_stable_and_independent_compile_matches"] = True
        bound = probe.verify_compiled_callable(fixture.Bound.call, raw, path, expected)
        assert bound["equal"] is True
        checks["actual_classmethod_independent_compile_matches"] = True
        base = fixture.observed.__code__

        def rejected(label, code=None, source=raw, descriptor=expected):
            if code is not None:
                fixture.observed.__code__ = code
            try:
                probe.verify_compiled_callable(fixture.observed, source, path, descriptor)
            except ValueError:
                checks[label] = True
            else:
                raise AssertionError(label + " was admitted")
            finally:
                fixture.observed.__code__ = base

        rejected("changed_bytecode_rejected", base.replace(co_code=base.co_code + b"\x09\x00"))
        constants = list(base.co_consts)
        constants[1] = "changed runtime constant"
        rejected("changed_constant_rejected", base.replace(co_consts=tuple(constants)))
        changed = raw.replace(b"value + 7", b"value + 8")
        rejected("changed_source_against_recorded_pin_rejected", source=changed)
        rejected(
            "changed_source_even_with_new_pin_rejects_old_live_code",
            source=changed,
            descriptor=probe.descriptor(changed),
        )
        assert all(checks.values())
    forbidden = ["torch", "transformers", "vllm", "xgrammar", "modal"]
    assert not any(name in sys.modules for name in forbidden)
    result = {
        "status": "STDLIB_OBSERVER_CHECKS_PASSED_NOT_NATIVE_PROOF",
        "checks": checks,
        "native_imports": 0,
        "provider_calls": 0,
        "model_calls": 0,
        "protected_payload_operations": 0,
        "actual_public_image_execution": False,
    }
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
