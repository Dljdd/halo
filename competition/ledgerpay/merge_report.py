"""Pure tensor-report validation shared by export and serving deployments."""

import math
import re


def validate_arithmetic_report(
    report: dict,
    *,
    model: str,
    revision: str,
    checkpoint_step: int,
    base_receipt_sha256: str,
    structural_snapshot_sha256: str,
) -> dict:
    source_files = {
        "halo/checkpoint/tools/adapter_stream_merge.py": {
            "bytes": 34145,
            "sha256": "7aa610f17152d637cad846344ccb0d627eeb935cf7d136e40fa2ff49c9f3b6a7",
        },
        "halo/models/peft_adapters.py": {
            "bytes": 12005,
            "sha256": "d4e043ace77cbcec0d166365ae2bfb9a1a7525d6afbdba3d32379085ee13b3d8",
        },
        "peft/tuners/lora/layer.py": {
            "bytes": 136909,
            "sha256": "330c4c3ca13f25421097fb8f1d2f5cb73c1c92ca497a52c9399461f162e8ed1a",
        },
        "peft/utils/other.py": {
            "bytes": 91381,
            "sha256": "ef3a46f386961443cad22ebf9bf767e5574ff710bcdf0c8408a3141f13528762",
        },
    }
    shared_layers = [5, 11, 17, 23, 29]
    expected_targets = {
        f"model.language_model.layers.{layer}.self_attn.{projection}_proj.weight"
        for layer in range(30)
        for projection in ("q", "k", "o", "v")
        if projection != "v" or layer not in shared_layers
    }

    if not isinstance(report, dict):
        raise ValueError("Arithmetic audit report must be a JSON object")

    def digest(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None

    if (
        not digest(base_receipt_sha256)
        or not digest(structural_snapshot_sha256)
        or type(checkpoint_step) is not int
        or checkpoint_step < 1
        or type(report.get("schema")) is not int
        or report["schema"] != 1
        or report.get("purpose") != "merge_tensor_arithmetic_audit"
        or report.get("status") != "tensor_arithmetic_verified"
        or report.get("complete") is not True
        or report.get("arithmetic_verified") is not True
        or report.get("model") != model
        or report.get("revision") != revision
        or type(report.get("checkpoint_step")) is not int
        or report["checkpoint_step"] != checkpoint_step
        or report.get("base_integrity_receipt_sha256") != base_receipt_sha256
        or report.get("merge_provenance_sha256") != structural_snapshot_sha256
        or report.get("numerical_forward_equivalence_established") is not False
        or type(report.get("stock_peft_reference_requested")) is not bool
    ):
        raise ValueError("Required arithmetic audit is incomplete or belongs to different reviewed inputs")
    counts = {
        "adapter_tensors_consumed": 230,
        "adapted_projection_count": 115,
        "unadapted_tensor_count": 898,
        "tensor_count": 1013,
    }
    if any(type(report.get(key)) is not int or report[key] != value for key, value in counts.items()):
        raise ValueError("Arithmetic audit tensor and adapter coverage changed")
    identity = report.get("source_identity")
    if (
        not isinstance(identity, dict)
        or set(identity) != {"verified", "versions", "files"}
        or identity.get("verified") is not True
        or identity.get("versions") != {"halo": "1.3.0", "peft": "0.22.0"}
        or identity.get("files") != source_files
    ):
        raise ValueError("Arithmetic audit did not verify the pinned Halo and PEFT implementation sources")
    alias = report.get("alias_scope")
    if (
        not isinstance(alias, dict)
        or type(alias.get("num_kv_shared_layers")) is not int
        or alias["num_kv_shared_layers"] != 0
        or alias.get("attention_k_eq_v") is not True
        or alias.get("full_attention_k_used_as_v_layers") != shared_layers
        or any(type(value) is not int for value in alias["full_attention_k_used_as_v_layers"])
        or alias.get("inference_alias_execution_verified") is not False
    ):
        raise ValueError(
            "Arithmetic audit changed the pinned five-layer K-equals-V geometry or claimed inference proof"
        )
    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) != 1013:
        raise ValueError("Arithmetic audit must retain every tensor result")
    keys, targets, adapters, unadapted = set(), set(), set(), 0
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("key"), str)
            or not row["key"]
            or row["key"] in keys
            or row.get("bitwise_equal") is not True
            or not digest(row.get("base_sha256"))
            or not digest(row.get("merged_sha256"))
            or not isinstance(row.get("shape"), list)
            or any(type(size) is not int or size < 0 for size in row["shape"])
            or not isinstance(row.get("dtype"), str)
            or row["dtype"]
            not in {"BOOL", "U8", "I8", "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "I64", "U64", "F64"}
        ):
            raise ValueError("Arithmetic audit contains a missing, duplicate or mismatched tensor result")
        keys.add(row["key"])
        elements = math.prod(row["shape"])
        if row.get("kind") == "unadapted":
            if (
                row["key"] in expected_targets
                or type(row.get("elements")) is not int
                or row["elements"] != elements
                or row["base_sha256"] != row["merged_sha256"]
            ):
                raise ValueError("An unadapted tensor changed or hides an adapter target")
            unadapted += 1
            continue
        expected_keys = {
            half: "base_model.model." + row["key"].removesuffix(".weight") + f".lora_{half}.weight"
            for half in ("A", "B")
        }
        if (
            row.get("kind") != "adapted"
            or row["key"] not in expected_targets
            or row.get("adapter_keys") != expected_keys
            or row.get("analytic_bitwise_equal") is not True
            or row.get("finite") is not True
            or row.get("dtype") != "BF16"
            or len(row["shape"]) != 2
            or not all(size > 0 for size in row["shape"])
            or elements * 4 > 128 * 1024**2
            or type(row.get("scaling")) not in (int, float)
            or row["scaling"] != 2.0
            or not digest(row.get("expected_sha256"))
            or row["expected_sha256"] != row["merged_sha256"]
            or type(row.get("max_abs_stored_dtype_error")) not in (int, float)
            or row["max_abs_stored_dtype_error"] != 0
            or row.get("stock_peft_bitwise_equal") is not None
            and type(row["stock_peft_bitwise_equal"]) is not bool
        ):
            raise ValueError("An adapted tensor failed the exact analytic stock-fold criterion")
        for field in ("stored_update_nonzero_elements", "float32_delta_nonzero_elements"):
            if type(row.get(field)) is not int or not 0 <= row[field] <= elements:
                raise ValueError("Adapted update counts are invalid")
        maximum = row.get("float32_delta_absmax")
        if type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum < 0:
            raise ValueError("Adapted update magnitude is invalid")
        targets.add(row["key"])
        adapters.update(expected_keys.values())
    if targets != expected_targets or len(adapters) != 230 or unadapted != 898:
        raise ValueError("Arithmetic audit does not cover all 115 projections and 230 adapter tensors")
    return report
