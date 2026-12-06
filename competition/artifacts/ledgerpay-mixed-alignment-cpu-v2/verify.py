"""Verify the archived native CPU proof bindings without datasets, assets, SDK or account access."""

import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    inventory = json.loads((root / "inventory.json").read_text())
    actual_names = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()} - {"inventory.json"}
    assert actual_names == set(inventory["files"])
    for name, row in inventory["files"].items():
        path = root / name
        assert path.stat().st_size == row["bytes"] and sha(path) == row["sha256"]
    result = json.loads((root / "actual-result.json").read_text())
    plan = json.loads((root / "reviewed-plan.json").read_text())
    assert result["plan"] == plan
    expected_plan = "a328a2b026a3870162005a7c176da25da3dce74bb6e182158449054abd2b2e68"
    assert plan["sha256"] == expected_plan
    canonical = {key: value for key, value in plan.items() if key != "sha256"}
    assert (
        hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        == expected_plan
    )
    assert sha(root / "controller.py") == plan["launcher_sha256"]
    assert sha(root / "check.py") == plan["input_inventory"]["ledgerpay-mixed-alignment-cpu-v2-check.py"]
    assert result["status"] == "passed" and result["gpu_used"] is False and result["weights_loaded"] is False
    assert result["model_quality_validated"] is False
    assert set(result["attempts"]) == set(result["proofs"]) == {"100", "500"}
    bundle = json.loads((root / "training-bundle-inventory.json").read_text())
    assert (
        bundle["sha256"]
        == plan["bundle_inventory_sha256"]
        == "a9e4d545c391fe2dc27b06562135d34258aa9a59e7426df209880f16176b56fa"
    )
    for name, row in bundle["files"].items():
        assert plan["input_inventory"]["bundle/" + name] == row["sha256"]
    for steps in (100, 500):
        key = str(steps)
        config_path = root / f"effective-config-{steps}.json"
        config = json.loads(config_path.read_text())
        assert config == plan["effective_configs"][key]["config"]
        assert config["max_steps"] == steps and config["eval_steps"] == (100 if steps == 500 else 10)
        assert sha(config_path) == plan["input_inventory"][f"effective-config-{steps}.json"]
        digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        proof, attempt = result["proofs"][key], result["attempts"][key]
        assert digest == plan["effective_configs"][key]["gpu_config_sha256"] == proof["gpu_config_sha256"]
        assert attempt["passed"] is True and attempt["returncode"] == 0 and attempt["timed_out"] is False
        assert proof["passed"] is True and proof["decision_rows"] == 2518 and proof["source_cases"] == 1079
        assert proof["split_row_counts"] == {"train": 2011, "test": 507}
        assert proof["split_case_counts"] == {"train": 863, "test": 216}
        assert (
            proof["source_sha256"]
            == plan["source_sha256"]
            == "7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f"
        )
        assert proof["bundle_inventory_sha256"] == bundle["sha256"]
        assert proof["verifier_sha256"] == bundle["files"]["competition/ledgerpay/training_alignment.py"]["sha256"]
        assert proof["supervision_contract"] == "native_final_assistant_marker_json_terminator"
        assert proof["production_and_training_prefix_byte_and_token_equal"] is True
        assert proof["historical_turns_unchanged"] is True and proof["native_include_marker"] is True
        assert proof["actor_marker_token_count"] == 7
        assert (
            proof["gpu_used"] is False
            and proof["weights_loaded"] is False
            and proof["model_quality_validated"] is False
        )
        for name, size in (("production_batch", 1), ("padding_batch", 4)):
            batch = proof[name]
            assert batch["passed"] is True and batch["batch_size"] == size
            assert batch["decision_rows"] == batch["terminators_supervised"] == 2518
            assert batch["ownership_mismatches"] == 0
            assert batch["actor_marker_tokens_supervised"] == 2518 * 7
    offline = json.loads((root / "offline-verification.json").read_text())
    assert offline["plan_sha256"] == expected_plan and offline["source_free_deserialization"] is True
    assert offline["native_proof_executed"] is False and offline["remote_jobs"] == 0
    historical = json.loads((root / "historical-v1/historical-receipt.json").read_text())
    assert historical["status"] == "retired_without_execution" and historical["jobs"] == 0
    assert historical["native_proof_executed"] is False
    return {
        "status": "verified",
        "configurations": 2,
        "unique_cases": 1079,
        "unique_decisions": 2518,
        "decisions_checked_per_configuration": 2518,
        "model_quality_claimed": False,
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(__file__).parent), sort_keys=True))  # noqa: T201 - standalone audit result.
