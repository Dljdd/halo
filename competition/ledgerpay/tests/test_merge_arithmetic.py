"""Offline structural audit tests; real torch arithmetic is not exercised here."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition.ledgerpay import merge_arithmetic as audit


class Reader:
    def __init__(self, keys):
        self._keys = keys

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def keys(self):
        return self._keys


def geometry():
    full = {5, 11, 17, 23, 29}
    layers = ["full_attention" if i in full else "sliding_attention" for i in range(30)]
    modules = {
        f"model.language_model.layers.{i}.self_attn.{projection}_proj"
        for i in range(30)
        for projection in ("q", "k", "o") + (() if i in full else ("v",))
    }
    weights = {module + ".weight": "shard" for module in modules}
    config = {
        "text_config": {
            "num_kv_shared_layers": 0,
            "attention_k_eq_v": True,
            "layer_types": layers,
        }
    }
    return config, weights, modules


def adapter_config():
    return {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "base_model_name_or_path": audit.MODEL,
        "revision": audit.REVISION,
        "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }


class StructuralTests(unittest.TestCase):
    def test_structural_snapshot_is_explicit_and_not_complete(self):
        snapshot = {
            "status": "structural_snapshot",
            "purpose": "pre_arithmetic_structural_snapshot",
            "arithmetic_verified": False,
            "plan": {"arithmetic_audit": {"required": True}, "model": audit.MODEL, "revision": audit.REVISION},
            "source_checkpoint": {"passed": True, "global_step": 100},
            "merged": {"structural_verified": True},
        }
        audit.verify_snapshot(snapshot, 100)
        for changes in ({"status": "complete"}, {"arithmetic_verified": True}, {"purpose": "export"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit.verify_snapshot(snapshot | changes, 100)
        with self.assertRaises(ValueError):
            audit.verify_snapshot(snapshot, 20)
        snapshot["plan"]["arithmetic_audit"]["required"] = False
        with self.assertRaises(ValueError):
            audit.verify_snapshot(snapshot, 100)

    def test_installed_source_identity_fails_on_mutation_and_wrong_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            locations = {name: root / name for name in audit.SOURCE_PINS}
            for name, path in locations.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            fake_pins = {name: audit.sha(path) for name, path in locations.items()}
            halo_init = root / "halo/__init__.py"
            specs = {
                "halo": SimpleNamespace(origin=str(halo_init)),
                "peft.utils.other": SimpleNamespace(origin=str(locations["peft/utils/other.py"])),
            }
            with (
                patch.object(audit, "SOURCE_PINS", fake_pins),
                patch.object(audit, "LoraLinear", object()),
                patch.object(audit.importlib.metadata, "version", side_effect=audit.SOURCE_VERSIONS.__getitem__),
                patch.object(audit.importlib.util, "find_spec", side_effect=specs.__getitem__),
                patch.object(audit.inspect, "getfile", return_value=str(locations["peft/tuners/lora/layer.py"])),
            ):
                result = audit.source_identity()
                self.assertTrue(result["verified"])
                self.assertEqual(set(result["files"]), set(fake_pins))
                locations["peft/tuners/lora/layer.py"].write_text("changed")
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    audit.source_identity()
            with (
                patch.object(audit.importlib.metadata, "version", return_value="other"),
                self.assertRaisesRegex(ValueError, "version"),
            ):
                audit.source_identity()

    def test_all_230_adapter_keys_map_independently(self):
        _, _, modules = geometry()
        keys = [f"base_model.model.{module}.lora_{half}.weight" for module in modules for half in "AB"]
        with patch.object(audit, "safe_open", return_value=Reader(keys)):
            pairs = audit.adapter_pairs(Path("adapter"), adapter_config())
        self.assertEqual(len(pairs), 115)
        self.assertEqual(sum(map(len, pairs.values())), 230)
        self.assertEqual(set(pairs), modules)

    def test_missing_tensor_fails(self):
        with (
            patch.object(audit, "safe_open", return_value=Reader([])),
            self.assertRaisesRegex(ValueError, "230"),
        ):
            audit.adapter_pairs(Path("adapter"), adapter_config())

    def test_unsupported_adapter_semantics_fail_before_read(self):
        for field, value in (
            ("use_dora", True),
            ("fan_in_fan_out", True),
            ("r", 8),
            ("revision", "main"),
        ):
            config = adapter_config() | {field: value}
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "plain rank16"),
            ):
                audit.adapter_pairs(Path("not-opened"), config)

    def test_five_full_attention_k_equals_v_layers(self):
        config, weights, pairs = geometry()
        result = audit.verify_alias_scope(config, weights, pairs)
        self.assertEqual(result["full_attention_k_used_as_v_layers"], [5, 11, 17, 23, 29])
        self.assertFalse(result["inference_alias_execution_verified"])

    def test_separate_full_attention_v_rejected(self):
        config, weights, pairs = geometry()
        weights["model.language_model.layers.5.self_attn.v_proj.weight"] = "shard"
        with self.assertRaisesRegex(ValueError, "separate V"):
            audit.verify_alias_scope(config, weights, pairs)

    def test_missing_sliding_v_and_unknown_layer_rejected(self):
        config, weights, pairs = geometry()
        del weights["model.language_model.layers.0.self_attn.v_proj.weight"]
        with self.assertRaisesRegex(ValueError, "V projection"):
            audit.verify_alias_scope(config, weights, pairs)
        config, weights, pairs = geometry()
        config["text_config"]["layer_types"][0] = "unknown"
        with self.assertRaisesRegex(ValueError, "layer type"):
            audit.verify_alias_scope(config, weights, pairs)

    def test_inventory_hash_mutation_and_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "x"
            path.write_bytes(b"x")
            inventory = {"x": {"bytes": 1, "sha256": audit.sha(path)}}
            audit.verify_inventory(root, inventory)
            path.write_bytes(b"y")
            with self.assertRaisesRegex(ValueError, "differs"):
                audit.verify_inventory(root, inventory)
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                audit.verify_inventory(root, {"../x": inventory["x"]})

    def test_missing_index_tensor_and_unindexed_shard_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "model-00001-of-00001.safetensors"
            (root / name).touch()
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": name}}))
            with patch.object(audit, "safe_open", return_value=Reader(["x"])):
                self.assertEqual(audit.index(root), {"x": name})
            with (
                patch.object(audit, "safe_open", return_value=Reader([])),
                self.assertRaisesRegex(ValueError, "incomplete"),
            ):
                audit.index(root)
            (root / "model.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "Shard files differ"):
                audit.index(root)


if __name__ == "__main__":
    unittest.main()
