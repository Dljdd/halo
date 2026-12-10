"""Model-free custody/mask unit checks; these are never a native runtime receipt."""

import ast
import copy
import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "native"))
kdata = importlib.import_module("kdata")
local_actor = importlib.import_module("local_actor")
prepare = importlib.import_module("prepare")
run_local = importlib.import_module("run_local")


def digest(node):
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def require_builtin_dict(tree):
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and node.id == "dict" and isinstance(node.ctx, (ast.Store, ast.Del))
                or isinstance(node, ast.arg) and node.arg == "dict"
                or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == "dict"
                or isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) == "dict"):
            raise ValueError("The builtin dict is shadowed")


def restore_keyword_dict(function, scope):
    """Reverse only the three declared keyword-only dict syntax edits; compare all other AST nodes unchanged."""
    result = copy.deepcopy(function)
    assignments = [node for node in ast.walk(result) if isinstance(node, ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == scope["assignment"]]
    if len(assignments) != 1 or not scope["keyword_only_no_unpacking"]:
        raise ValueError("One declared keyword-only assignment required")
    assignment = assignments[0]
    value = assignment.value
    if (not isinstance(value, ast.Dict) or any(not isinstance(key, ast.Constant) or type(key.value) is not str for key in value.keys)
            or [key.value for key in value.keys] != scope["ordered_keys"]):
        raise ValueError("Exact historical ordered keys and no unpacking required")
    assignment.value = ast.Call(func=ast.Name(id="dict", ctx=ast.Load()), args=[],
        keywords=[ast.keyword(arg=key.value, value=expression) for key, expression in zip(value.keys, value.values, strict=True)])
    return result


def restore_check_row_leading_imports(function, scope):
    """Restore only check_row's exact four leading imports; full gold AST comparison follows."""
    if function.name != "check_row" or scope["function"] != "check_row" or not scope["only_leading_contiguous_ImportFrom_group"]:
        raise ValueError("Only check_row leading imports are admitted")
    result = copy.deepcopy(function)
    group = []
    for node in result.body:
        if not isinstance(node, ast.ImportFrom):
            break
        group.append(node)
    if len(group) != 4 or any(isinstance(node, (ast.Import, ast.ImportFrom))
            for statement in result.body[len(group):] for node in ast.walk(statement)):
        raise ValueError("Exactly four leading imports and no nonleading imports required")
    def descriptor(node):
        if any(alias.name == "*" for alias in node.names):
            raise ValueError("Star imports forbidden")
        return {"module": node.module, "level": node.level,
                "aliases": [[alias.name, alias.asname] for alias in node.names]}
    actual = [descriptor(node) for node in group]
    expected = scope["historical_order"]
    if sorted(json.dumps(value, sort_keys=True) for value in actual) != sorted(json.dumps(value, sort_keys=True) for value in expected):
        raise ValueError("Exact historical modules, levels and aliases required")
    result.body[:4] = [group[actual.index(value)] for value in expected]
    return result


class Row:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values[:]


class Matrix:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, key):
        return Row(self.values[key])

    def __setitem__(self, key, value):
        row, column = key
        self.values[row][column] = value


def stock(features):
    size = max(len(row["input_ids"]) for row in features)
    ids, attention, labels = [], [], []
    for row in features:
        values = row["input_ids"]
        pad = size - len(values)
        ids.append(values + [0] * pad)
        attention.append([1] * len(values) + [0] * pad)
        labels.append([-100, -100] + values[2:] + [-100] * pad)
    return {
        "input_ids": Matrix(ids),
        "attention_mask": Matrix(attention),
        "labels": Matrix(labels),
        "position_ids": Matrix([list(range(size)) for _ in features]),
    }


def proof(ids, chosen):
    labels = [-100, -100] + ids[2:]
    return {
        "input_ids_sha256": kdata.pin(kdata.canonical(ids))["sha256"],
        "stock_labels_sha256": kdata.pin(kdata.canonical(labels))["sha256"],
        "selected_tokens": [{"index": i} for i in chosen],
        "selected_labels_sha256": kdata.pin(
            kdata.canonical([value if i in chosen else -100 for i, value in enumerate(labels)])
        )["sha256"],
    }


class SourceTests(unittest.TestCase):
    def test_original_scientific_sources(self):
        contract = json.loads((ROOT / "scientific-ast-contract.json").read_bytes())
        historical_raw = (ROOT / "historical-scientific-ast-contract.json").read_bytes()
        self.assertEqual(prepare.pin(historical_raw), {"bytes": 5489, "sha256": "f26c76d3babcf8cf08ce9bf730c64b9b9f27b41402d61e683748c46da4c00194"})
        self.assertEqual(prepare.pin(historical_raw), contract["historical_scientific_contract"])
        historical = json.loads(historical_raw)
        for key, value in historical.items():
            self.assertEqual(contract[key], value, key)
        self.assertEqual(prepare.file_pin(ROOT / "native/native_train.py"), contract["portable_native_train"])
        native_tree = ast.parse((ROOT / "native/native_train.py").read_text())
        non_imports = ast.Module(body=[node for node in native_tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))], type_ignores=[])
        self.assertEqual(digest(non_imports), contract["historical_native_train_non_import_AST"])
        self.assertEqual(prepare.file_pin(ROOT / "native/weights.py"), contract["actual_weights"])
        tree = ast.parse((ROOT / "native/kdata.py").read_text())
        require_builtin_dict(tree)
        nodes = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for name, expected in contract["exact_kdata_AST"].items():
            node = nodes[name]
            if name in contract["keyword_dict_syntax_equivalence_scope"]:
                node = restore_keyword_dict(node, contract["keyword_dict_syntax_equivalence_scope"][name])
            if name == "check_row":
                node = restore_check_row_leading_imports(node, contract["check_row_leading_import_order_scope"])
            self.assertEqual(digest(node), expected, name)
        for name, scope in contract["keyword_dict_syntax_equivalence_scope"].items():
            restored = restore_keyword_dict(nodes[name], scope)
            if name == "check_row":
                restored = restore_check_row_leading_imports(restored, contract["check_row_leading_import_order_scope"])
            self.assertEqual(digest(restored), scope["historical_full_function_AST"], name)
        setup = restore_keyword_dict(nodes["setup"], contract["keyword_dict_syntax_equivalence_scope"]["setup"])
        tail = setup.body
        start = next(index for index, node in enumerate(tail) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "recipe_raw" for target in node.targets))
        self.assertEqual(digest(ast.Module(body=tail[start:], type_ignores=[])), contract["setup_scientific_tail_AST"])
        for name, expected in contract["portable_K_source_files"].items():
            self.assertEqual(prepare.file_pin(ROOT / "source" / name), expected)

    def test_scoped_dict_normalizer_rejects_order_and_shadowing(self):
        contract = json.loads((ROOT / "scientific-ast-contract.json").read_bytes())
        tree = ast.parse((ROOT / "native/kdata.py").read_text())
        node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "runtime_identity")
        scope = contract["keyword_dict_syntax_equivalence_scope"]["runtime_identity"]
        wrong = copy.deepcopy(node)
        assignment = next(node for node in ast.walk(wrong) if isinstance(node, ast.Assign)
            and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "calls")
        assignment.value.keys.reverse()
        assignment.value.values.reverse()
        with self.assertRaisesRegex(ValueError, "ordered keys"):
            restore_keyword_dict(wrong, scope)
        with self.assertRaisesRegex(ValueError, "shadowed"):
            require_builtin_dict(ast.parse("dict = object()"))
        events = []
        values = [object(), object()]
        def take(index):
            events.append(index)
            return values[index]
        historical_keyword_constructor = dict
        before = historical_keyword_constructor(alpha=take(0), beta=take(1))
        first_events = list(events)
        events.clear()
        after = {"alpha": take(0), "beta": take(1)}
        self.assertEqual(events, first_events)
        self.assertEqual(list(before), list(after))
        self.assertTrue(all(before[key] is after[key] for key in before))

    def test_import_order_normalizer_rejects_alias_module_and_nonleading_changes(self):
        contract = json.loads((ROOT / "scientific-ast-contract.json").read_bytes())
        tree = ast.parse((ROOT / "native/kdata.py").read_text())
        node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "check_row")
        scope = contract["check_row_leading_import_order_scope"]
        for field in ("module", "alias", "level"):
            wrong = copy.deepcopy(node)
            if field == "module":
                wrong.body[0].module += "_changed"
            elif field == "alias":
                wrong.body[0].names[0].asname = "changed"
            else:
                wrong.body[0].level = 1
            with self.assertRaisesRegex(ValueError, "Exact historical"):
                restore_check_row_leading_imports(wrong, scope)
        wrong = copy.deepcopy(node)
        wrong.body.insert(1, ast.Pass())
        with self.assertRaisesRegex(ValueError, "leading imports"):
            restore_check_row_leading_imports(wrong, scope)
        wrong = copy.deepcopy(node)
        wrong.body.append(copy.deepcopy(wrong.body[0]))
        with self.assertRaisesRegex(ValueError, "nonleading imports"):
            restore_check_row_leading_imports(wrong, scope)

    def test_fresh_fixed_seed_corpus_matches_all_four_original_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "corpus"
            result = subprocess.run([sys.executable, "-B", str(ROOT / "generate_data.py"), "--output", str(output)],
                cwd=ROOT, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            manifest_raw = (ROOT / "frozen-data-manifest.json").read_bytes()
            expected = json.loads(manifest_raw)["files"]
            self.assertEqual(prepare.file_pin(output / "manifest.json"), prepare.pin(manifest_raw))
            for name in ("train.jsonl", "internal_ce.jsonl", "row-metadata.jsonl"):
                self.assertEqual(prepare.file_pin(output / name), {key: expected[name][key] for key in ("bytes", "sha256")}, name)

    def test_mask_keeps_native_inputs_and_excludes_header_constants_padding(self):
        features = [{"input_ids": [11, 12, 13, 14, 15, 16]}, {"input_ids": [21, 22, 23, 24]}]
        base = stock(copy.deepcopy(features))
        result = kdata.DecisionValueCollator(
            stock, [proof(features[0]["input_ids"], {4, 5}), proof(features[1]["input_ids"], {3})]
        )(copy.deepcopy(features))
        for name in ("input_ids", "attention_mask", "position_ids"):
            self.assertEqual(result[name].values, base[name].values)
        self.assertEqual(
            result["labels"].values, [[-100, -100, -100, -100, 15, 16], [-100, -100, -100, 24, -100, -100]]
        )

    def test_stock_mask_drift_fails(self):
        ids = [11, 12, 13, 14]
        row = proof(ids, {3})
        row["stock_labels_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "stock batch labels differ"):
            kdata.DecisionValueCollator(stock, [row])([{"input_ids": ids}])

    def test_value_cannot_select_header_token(self):
        ids = [11, 12, 13, 14]
        with self.assertRaisesRegex(ValueError, "outside native assistant"):
            kdata.DecisionValueCollator(stock, [proof(ids, {0})])([{"input_ids": ids}])

    def test_character_spans_and_tampered_metadata(self):
        target = '{"disposition":"settled","next_action":"reconcile","copy":"settled"}'
        row = {"prompt": [{"content": target}]}
        spans = [
            {
                "field": name,
                "start": target.index('"' + name + '":"') + len(name) + 4,
                "end": target.index('"' + name + '":"') + len(name) + 4 + len(value),
                "value": value,
            }
            for name, value in [("disposition", "settled"), ("next_action", "reconcile")]
        ]
        self.assertEqual(kdata.value_spans(row, {"decision_value_spans": spans})[1], spans)
        bad = copy.deepcopy(spans)
        bad[0]["start"] -= 1
        with self.assertRaisesRegex(ValueError, "exactly the two"):
            kdata.value_spans(row, {"decision_value_spans": bad})

    def test_wrong_cpu_status_rejected_before_native_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bake").mkdir()
            receipt = root / "bake/receipt.json"
            receipt.write_text('{"status":"PROJECTED"}')
            with self.assertRaisesRegex(ValueError, "Actual same-source/data"):
                local_actor.checked_cpu({"cpu_receipt": kdata.file_pin(receipt)}, root, {})

    def test_missing_hub_identity_is_explicit(self):
        req = json.loads((ROOT / "input-requirements.json").read_bytes())
        self.assertIsNone(req["E500_public_hub"]["repo_id"])
        self.assertIsNone(req["E500_public_hub"]["revision"])
        self.assertTrue(req["E500_public_hub"]["local_input_required"])
        self.assertEqual(
            req["adapter_files"]["adapter_model.safetensors"]["sha256"],
            "01c3ce84f7f84f6e73bb4ccc8f49738ed12b93f41cd40570f189acf6f9d39b7a",
        )

    def test_model_free_imports(self):
        self.assertFalse({"torch", "transformers", "halo", "datasets", "modal"} & set(sys.modules))
        prepared = {
            "paths": {"training_output": "/scratch/K/training"},
            "base_snapshot": "/cache/base",
            "stock_merge_command": ["halo", "run", "merge-peft-adapters", "--output_dir", "/scratch/K/merged"],
        }
        stock_command, audit = run_local.merge_commands(prepared, Path("/scratch/K"))
        self.assertEqual(stock_command[0:3], ["halo", "run", "merge-peft-adapters"])
        self.assertIn("--expected-checkpoint-step", audit)
        self.assertIn("96", audit)


if __name__ == "__main__":
    unittest.main()
