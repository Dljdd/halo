"""Read TRAIN inputs and existing aggregate receipts only; never load final cases or invoke generators."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from semantic_structure import signature

from competition.ledgerpay import compositional_freeze, training_alignment
from competition.ledgerpay.compositional_freeze import _identifiers, causal_signature


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


base = Path("/workspace/halo-private/competition/artifacts/ledgerpay-primitive-curriculum-62001-audit")
legacy = Path("/tmp/ledgerpay-submission-artifacts/data/train.jsonl")
primitive = Path("/tmp/ledgerpay-primitive-curriculum-62001-deduplicated/source-trajectories.jsonl")
combined = Path("/tmp/ledgerpay-mixed-training-1079-v1/source-trajectories.jsonl")
paths = {"legacy600": legacy, "primitive479": primitive, "combined1079": combined}
raw = {name: path.read_bytes() for name, path in paths.items()}
expected = {
    "legacy600": "22e34faab2e08c539731a52fd3e5998963bd3b9375e93b1073be7a5b4f608791",
    "primitive479": "a3d90d4ab7d2246a42877f05da0ae494f65dea12c17f4ba2589332349b7f7c94",
    "combined1079": "7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f",
}
assert all(sha(raw[name]) == digest for name, digest in expected.items())
assert raw["combined1079"] == raw["legacy600"] + raw["primitive479"]
lines = {name: value.splitlines(keepends=True) for name, value in raw.items()}
rows = {name: [json.loads(line) for line in group] for name, group in lines.items()}
assert {name: len(group) for name, group in rows.items()} == {
    "legacy600": 600,
    "primitive479": 479,
    "combined1079": 1079,
}
ids = {name: [training_alignment.trajectory_case_id(row) for row in group] for name, group in rows.items()}
assert all(len(group) == len(set(group)) for group in ids.values())
assert not set(ids["legacy600"]) & set(ids["primitive479"])


def visible(row):
    case, evidence = None, []
    for message in row["prompt"]:
        if message["role"] == "user":
            payload = json.loads(message["content"])
            case = payload.get("case", case)
            evidence.extend(payload.get("observation", {}).get("evidence", []))
    assert case is not None
    return {"case": case, "evidence_store": evidence}


visible_rows = {name: [visible(row) for row in group] for name, group in rows.items()}
original = {name: [causal_signature(row) for row in group] for name, group in visible_rows.items()}
strong = {name: [signature(row) for row in group] for name, group in visible_rows.items()}
original_common = set(original["legacy600"]) & set(original["primitive479"])
strong_common = set(strong["legacy600"]) & set(strong["primitive479"])
intercomponent = {
    "scope": "actual visible TRAIN cases plus observed evidence only; no final fixture access",
    "case_id_intersection_count": len(set(ids["legacy600"]) & set(ids["primitive479"])),
    "all_identifier_intersection_count": len(
        _identifiers(visible_rows["legacy600"]) & _identifiers(visible_rows["primitive479"])
    ),
    "identical_original_line_count": len(set(lines["legacy600"]) & set(lines["primitive479"])),
    "frozen_signature_intersection_count": len(original_common),
    "supplemental_signature_intersection_count": len(strong_common),
    "case_counts_with_supplemental_overlap": {
        name: sum(item in strong_common for item in strong[name]) for name in ("legacy600", "primitive479")
    },
    "training_case_ids_with_supplemental_overlap": {
        name: [case_id for case_id, item in zip(ids[name], strong[name], strict=True) if item in strong_common]
        for name in ("legacy600", "primitive479")
    },
    "component_unique_signature_counts": {
        name: {"frozen": len(set(original[name])), "supplemental": len(set(strong[name]))}
        for name in ("legacy600", "primitive479")
    },
}
# Reproduce the existing split, then independently check its public hash-sort rule.
splits = training_alignment.case_splits(rows["combined1079"], validation_cases=216, seed=42)
splitids = {name: [training_alignment.trajectory_case_id(row) for row in group] for name, group in splits.items()}
ordered = sorted(ids["combined1079"], key=lambda case_id: (hashlib.sha256(f"42:{case_id}".encode()).digest(), case_id))
assert splitids == {"train": ordered[216:], "test": ordered[:216]}
manifest_path = Path("/tmp/ledgerpay-mixed-training-1079-v1/case-split-manifest.json")
manifest = json.loads(manifest_path.read_text())
assert (
    manifest["source_sha256"] == expected["combined1079"]
    and manifest["split_seed"] == 42
    and manifest["validation_cases"] == 216
)
byid = dict(zip(ids["combined1079"], lines["combined1079"], strict=True))
decisions = {
    name: [item for row in group for item in training_alignment.decision_rows(row)] for name, group in splits.items()
}
assert (
    len(splits["train"]) == 863
    and len(splits["test"]) == 216
    and len(decisions["train"]) == 2011
    and len(decisions["test"]) == 507
)
for name in splits:
    declared = manifest["splits"][name]
    assert declared["case_ids"] == splitids[name] and declared["case_count"] == len(splitids[name])
    assert declared["decision_rows"] == len(decisions[name])
    assert declared["original_line_sha256"] == {case_id: sha(byid[case_id]) for case_id in splitids[name]}
assert not set(splitids["train"]) & set(splitids["test"])
assert not {sha(canonical(row)) for row in decisions["train"]} & {sha(canonical(row)) for row in decisions["test"]}

# Compose the prior final-overlap clearance without reopening final examples or gold.
legacy_teacher = json.loads(Path("/tmp/ledgerpay-training-data-audit.json").read_text())
assert legacy_teacher["dataset_sha256"] == expected["legacy600"]
assert legacy_teacher["all_rows_match_current_rules_teacher_and_visible_protocol"] is True
assert legacy_teacher["all_teacher_rows_canonically_successful"] is True
for name, digest in legacy_teacher["provenance"]["core_source_hashes"].items():
    assert sha(Path("/workspace/halo-private/competition/ledgerpay", name).read_bytes()) == digest
auditpath = base / "filtered479-audit.json"
exclusionspath = base / "filtered479-exclusions.json"
normalizerpath = base / "normalizer-freeze.json"
audit = json.loads(auditpath.read_text())
exclusions = json.loads(exclusionspath.read_text())
normalizer = json.loads(normalizerpath.read_text())
assert audit["status"] == "passed" and audit["training_cleared"] is True
assert exclusions["input_files"]["source"]["sha256"] == expected["primitive479"]
assert exclusions["prior_input_files"]["old_train"]["sha256"] == expected["legacy600"]
assert exclusions["exclusion_count"] == 0 and exclusions["exclude_training_case_ids"] == []
assert (
    audit["normalizer_sha256"]
    == exclusions["normalizer_sha256"]
    == normalizer["source_sha256"]
    == "aa7e39f38d4906166f65e246b45bbaecb36b8adb00dff8037052c31ab7e5afd6"
)
assert sha(Path("/audit/semantic_structure.py").read_bytes()) == normalizer["source_sha256"]
assert (
    sha(Path(compositional_freeze.__file__).read_bytes())
    == normalizer["underlying_frozen_signature_source_sha256"]
    == "155236a5ad26e0a4f71e6ad70e69a5e3baa8538f4b2f8a6ad32464b84dc00572"
)
metrics = (
    "identifier_intersections",
    "frozen_structural_signature_intersections",
    "supplemental_signature_intersections",
    "input_cases_with_supplemental_overlap",
    "final_cases_with_supplemental_overlap",
)
for record, count in ((audit["actual_train_overlap"], 479), (audit["prior_overlap"]["complete_old_train600"], 600)):
    assert record["case_count"] == count and all(record[key] == 0 for key in metrics)
assert audit["final_manifest_sha256"] == "b308ab2f3e729773cefa07826747a9f3dd8a15382270952eea1ad91421a1e05e"
# Hash metadata only; do not parse any final scenario, case or gold file.
assert (
    sha(Path("/tmp/ledgerpay-compositional-final-v1/frozen_eval_manifest.json").read_bytes())
    == audit["final_manifest_sha256"]
)
assert (
    sha(
        Path(
            "/workspace/halo-private/competition/artifacts/ledgerpay-compositional-v1/execution-protocol.json"
        ).read_bytes()
    )
    == "c8e0f7769748f1cf26d82eced64c878f7ab478d8fce1d4065e85fc4f948c884d"
)

actions = {
    name: Counter(json.loads(row["prompt"][-1]["content"])["next_action"] for row in group)
    for name, group in splits.items()
}
result = {
    "schema": 1,
    "status": "passed_fixed_bytes_and_final_clearance_with_disclosed_training_primitive_reuse",
    "scope": "TRAIN-only byte/split/signature audit; final overlap is logical composition of immutable prior aggregate receipts",
    "model_calls": 0,
    "api_calls": 0,
    "remote_jobs": 0,
    "new_rows_generated": 0,
    "final_cases_or_gold_loaded": False,
    "final_source_text_inspected": False,
    "sources": {
        name: {"path": str(paths[name]), "sha256": sha(raw[name]), "bytes": len(raw[name]), "cases": len(rows[name])}
        for name in paths
    },
    "producer_receipt_sha256": sha(Path("/tmp/ledgerpay-mixed-training-1079-v1-receipt.json").read_bytes()),
    "source_policy": {
        "row_schema": "exactly prompt containing visible protocol messages",
        "protocol_source_sha256": sha(Path("/workspace/halo-private/competition/ledgerpay/protocol.py").read_bytes()),
        "all_existing_trajectory_validator_checks_passed": 1079,
        "new_generation_or_deduplication_performed": False,
    },
    "composition": {
        "exact_legacy600_then_filtered479_bytes": True,
        "rows_preserved": 1079,
        "case_ids_unique": 1079,
        "source_rows_validated_with_existing_protocol": 1079,
    },
    "intercomponent_train_overlap": {
        **intercomponent,
        "interpretation": "Intentional reuse of known teaching primitives; not final-data overlap. Exact1079 mixture and fixed42/216 split retained without deduplication or reselection.",
    },
    "case_group_split": {
        "seed": 42,
        "validation_cases": 216,
        "split_helper_source_sha256": sha(Path(training_alignment.__file__).read_bytes()),
        "manifest_sha256": sha(manifest_path.read_bytes()),
        "independent_hash_sort_reproduced": True,
        "train_cases": 863,
        "validation_case_count": 216,
        "train_decisions": 2011,
        "validation_decisions": 507,
        "case_id_overlap_count": 0,
        "decision_row_overlap_count": 0,
        "original_line_hashes_match_manifest": True,
        "train_actions": dict(actions["train"]),
        "validation_actions": dict(actions["test"]),
        "validation_missing_source_actions": sorted(set(actions["train"]) - set(actions["test"])),
        "validation_scope": "known-family teacher-forced CE only; case-disjoint is not structurally independent or final/generalization evidence",
    },
    "prior_final_clearance_closure": {
        "old600_clearance_receipt_field": "filtered479-audit.json:prior_overlap.complete_old_train600",
        "old600_source_binding_field": "filtered479-exclusions.json:prior_input_files.old_train",
        "primitive479_clearance_receipt_field": "filtered479-audit.json:actual_train_overlap",
        "receipt_sha256": sha(auditpath.read_bytes()),
        "source_binding_receipt_sha256": sha(exclusionspath.read_bytes()),
        "normalizer_freeze_sha256": sha(normalizerpath.read_bytes()),
        "normalizer_source_sha256": normalizer["source_sha256"],
        "underlying_signature_source_sha256": normalizer["underlying_frozen_signature_source_sha256"],
        "same_final_manifest_sha256": audit["final_manifest_sha256"],
        "same_execution_protocol_sha256": "c8e0f7769748f1cf26d82eced64c878f7ab478d8fce1d4065e85fc4f948c884d",
        "conclusion": "Both unchanged components have zero identifier/original/supplemental signature overlap with the same frozen final pool; their exact union retains those zero intersections.",
        "final_pool_recomputed": False,
        "normalizers_changed": False,
        "legacy_teacher_integrity_receipt_sha256": sha(Path("/tmp/ledgerpay-training-data-audit.json").read_bytes()),
        "legacy_teacher_source_binding_sha256": expected["legacy600"],
        "legacy_teacher_visible_evidence_and_core_policy_identity_validated": True,
        "complete_old600_receipt_clarification": "complete-old600-audit.json concerns EVAL600 only; complete TRAIN600 is instead bound by the c197 audit+exclusion pair.",
        "prior_overlap_field_clarification": "Those fields compare each prior dataset with final, not the479component with oldTRAIN600.",
    },
    "limitations": [
        "Signature normalization is a conservative structural screen, not universal semantic independence.",
        "1079 unique case IDs count dataset rows, not1079 independent causal problems; training primitive reuse is disclosed.",
        "Only the untouched blind compositional final pool is the unseen-composition gate; it was not scored or loaded here.",
        "Case grouping prevents exact-case/prefix leakage; it does not make validation a holdout of all causal primitives.",
        "No Arrow export/runtime collator proof, model quality, training job or candidate-selection authorization is established.",
    ],
}
out = Path("/tmp/ledgerpay-independent-mixed-training-1079-audit.json")
out.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
sys.stdout.write(
    json.dumps(
        {
            "receipt": str(out),
            "sha256": sha(out.read_bytes()),
            "status": result["status"],
            "cases": 1079,
            "intercomponent_signature_intersections": len(original_common),
            "intercomponent_supplemental_intersections": len(strong_common),
            "intercomponent_identifier_intersections": intercomponent["all_identifier_intersection_count"],
            "train_cases": 863,
            "validation_cases": 216,
            "decisions": 2518,
            "final_cases_loaded": False,
            "model_calls": 0,
        }
    )
    + "\n"
)
