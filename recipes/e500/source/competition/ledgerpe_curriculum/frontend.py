"""Selected correct assistant targets with whole-world composition-grouped CE splits."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from competition.ledgerpay import arithmetic_prompt, training_alignment
from competition.ledgerpay.domain import Diagnosis, Lookup
from competition.ledgerpay.protocol import parse_action
from competition.ledgerpe_assisted import training
from competition.ledgerpe_curriculum import composition, curriculum
from competition.ledgerpe_evaluation.data import decode_scenario

REPRESENTATION = "ledgerpe-selected-curriculum-v1"
SPLIT_SEED = 42
MIN_GROUPS = 10


def _need(value, reason):
    if not value:
        raise ValueError(reason)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _decode(raw):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            _need(name not in result, "Duplicate curriculum JSON field")
            result[name] = value
        return result

    def invalid(value):
        raise ValueError("Nonfinite curriculum JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def _indices(value, count):
    _need(type(value) in (list, tuple), "Selected action ordinals must be a sequence")
    _need(all(type(index) is int and 0 <= index < count for index in value), "Invalid action ordinal")
    _need(list(value) == sorted(set(value)), "Action ordinals must be unique and increasing")
    return list(value)


def selected_rows(record):
    """Rebuild the canonical witness and select prefixes without expanding other assistant turns."""
    record = curriculum.validate_example(deepcopy(record))
    assisted, transformation = training.transform_trajectory(record["original"])
    _need(
        _canonical(assisted) == _canonical(record["assisted"])
        and _canonical(transformation) == _canonical(record["transformation_audit"]),
        "Assisted trajectory or transformation audit differs from reconstruction",
    )
    messages = assisted["prompt"]
    count = (len(messages) - 1) // 2
    history = _indices(record["history_only_action_indices"], count)
    selected = _indices(record["supervised_action_indices"], count)
    _need(selected and history + selected == list(range(count)), "Every post-history decision must be selected")
    _need(selected[-1] == count - 1, "The correct final finish must be selected")
    _need(isinstance(parse_action(messages[-1]["content"]), Diagnosis), "Complete correct finish required")
    for index in history:
        original = record["original"]["prompt"][2 + 2 * index]["content"]
        _need(
            isinstance(parse_action(original), Lookup) and messages[2 + 2 * index]["content"] == original,
            "History-only lookups must retain their original raw action bytes",
        )
    rows = [{"prompt": deepcopy(messages[: 3 + 2 * index])} for index in selected]
    _need(_canonical(rows) == _canonical(record["supervised_rows"]), "Selected decision rows differ")
    return record, rows


def _components(records, signatures):
    parents = list(range(len(records)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, record in enumerate(records):
        for key in (
            ("world", record["world_id"]),
            ("case", record["case_id"]),
            ("composition", signatures[index]),
            ("intervention", record["group_id"]),
        ):
            if key in seen:
                parents[find(index)] = find(seen[key])
            else:
                seen[key] = index
    groups = defaultdict(list)
    for index in range(len(records)):
        groups[find(index)].append(index)
    result = []
    for members in groups.values():
        identity = {
            "world_ids": sorted({records[i]["world_id"] for i in members}),
            "case_ids": sorted({records[i]["case_id"] for i in members}),
            "composition_signatures": sorted({signatures[i] for i in members}),
            "intervention_group_ids": sorted({records[i]["group_id"] for i in members}),
        }
        result.append({"group_id": _sha(_canonical(identity)), "identity": identity, "source_indices": members})
    return sorted(
        result,
        key=lambda group: (
            _sha(_canonical({"split_seed": SPLIT_SEED, "group": group["identity"]})),
            group["group_id"],
        ),
    )


def _source_pins():
    modules = {
        "frontend": Path(__file__),
        "curriculum": Path(curriculum.__file__),
        "composition": Path(composition.__file__),
        "D_transform": Path(training.__file__),
        "arithmetic_prompt": Path(arithmetic_prompt.__file__),
        "native_alignment": Path(training_alignment.__file__),
    }
    return {name: _sha(path.read_bytes()) for name, path in modules.items()}


def prepare_training(source: bytes, source_sha256: str):
    """Reconstruct all selected rows; split ten percent of connected groups before row expansion.

    Arrow's split named ``test`` is internal teacher-forced CE validation, never a
    prospective competition TEST. Actual native token ownership remains unverified.
    """
    _need(type(source) is bytes and source, "Nonempty raw curriculum source required")
    _need(
        type(source_sha256) is str and re.fullmatch("[0-9a-f]{64}", source_sha256) and _sha(source) == source_sha256,
        "Raw curriculum source SHA256 differs",
    )
    raw_lines = source.splitlines(keepends=True)
    _need(all(line.strip() for line in raw_lines), "Blank curriculum source row")
    records, signatures, scenarios, variant_identifiers = [], [], [], []
    worlds, case_worlds, variant_ids = {}, {}, set()
    for raw in raw_lines:
        record = curriculum.validate_example(_decode(raw))
        world = decode_scenario(record["world"])
        fingerprint = _sha(_canonical(record["world"]))
        for identities, key in ((worlds, record["world_id"]), (case_worlds, record["case_id"])):
            _need(
                key not in identities or identities[key] == fingerprint, "One world/case ID denotes different worlds"
            )
            identities[key] = fingerprint
        signature = composition.composition_signature(world.case, world.evidence_store)
        variant_id = _sha(
            _canonical({"original": record["original"], "selected": record["supervised_action_indices"]})
        )
        _need(variant_id not in variant_ids, "Duplicate curriculum history variant")
        variant_ids.add(variant_id)
        records.append(record)
        signatures.append(signature)
        scenarios.append(world)
        variant_identifiers.append(variant_id)
    # Assign entire components before selecting or expanding any training prefixes.
    groups = _components(records, signatures)
    _need(len(groups) >= MIN_GROUPS, "At least ten connected composition groups required")
    validation_count = max(1, (len(groups) + 9) // 10)
    _need(validation_count < len(groups), "Both internal CE and TRAIN groups required")
    partitions = {"train": groups[validation_count:], "test": groups[:validation_count]}
    rows_by_variant, variants, coverage = [], [], Counter()
    for index, (raw, record) in enumerate(zip(raw_lines, records, strict=True)):
        record, rows = selected_rows(record)
        world, signature, variant_id = scenarios[index], signatures[index], variant_identifiers[index]
        rows_by_variant.append(rows)
        history = list(record["history_only_action_indices"])
        selected = list(record["supervised_action_indices"])
        variants.append(
            {
                "source_index": index,
                "variant_id": variant_id,
                "case_id": record["case_id"],
                "world_id": record["world_id"],
                "composition_signature": signature,
                "intervention_group_id": record["group_id"],
                "raw_source_line_sha256": _sha(raw),
                "validated_record_sha256": _sha(_canonical(record)),
                "original_message_sha256": [
                    _sha(message["content"].encode()) for message in record["original"]["prompt"]
                ],
                "assisted_message_sha256": [
                    _sha(message["content"].encode()) for message in record["assisted"]["prompt"]
                ],
                "history_only_action_indices": history,
                "selected_action_indices": selected,
                "history_only_raw_action_sha256": [
                    _sha(record["original"]["prompt"][2 + 2 * i]["content"].encode()) for i in history
                ],
                "selected_row_sha256": [_sha(_canonical(row)) for row in rows],
            }
        )
        coverage["variants"] += 1
        coverage["selected_decisions"] += len(rows)
        coverage["excluded_history_actions"] += len(history)
        coverage["history_only_action_occurrences_in_selected_rows"] += len(history) * len(rows)
        coverage["flow:" + str(world.case.flow)] += 1
        coverage["legs:" + str(len(world.case.legs))] += 1
        for row in rows:
            action = parse_action(row["prompt"][-1]["content"])
            coverage["selected_lookup" if isinstance(action, Lookup) else "selected_finish"] += 1
    splits, summaries = {}, {}
    for split, selected_groups in partitions.items():
        indices = [index for group in selected_groups for index in group["source_indices"]]
        # No all-assistant expansion: only previously reconstructed selected prefixes enter Arrow.
        splits[split] = [deepcopy(row) for index in indices for row in rows_by_variant[index]]
        summaries[split] = {
            "purpose": "supervised_TRAIN"
            if split == "train"
            else "internal_teacher_forced_CE_only_not_competition_TEST",
            "group_ids": [group["group_id"] for group in selected_groups],
            "source_variant_indices": indices,
            "variant_ids": [variants[index]["variant_id"] for index in indices],
            "case_ids": sorted({records[index]["case_id"] for index in indices}),
            "case_count": len({records[index]["case_id"] for index in indices}),
            "variant_count": len(indices),
            "row_count": len(splits[split]),
            "ordered_row_sha256": [_sha(_canonical(row)) for row in splits[split]],
        }
    selected_source = b"".join(_canonical(row) + b"\n" for rows in rows_by_variant for row in rows)
    manifest = {
        "schema": 1,
        "representation": REPRESENTATION,
        "original_source_sha256": source_sha256,
        "source_sha256": _sha(selected_source),
        "source_format": "selected_assisted_decision_rows",
        "split_seed": SPLIT_SEED,
        "partition_unit": "connected_world_case_composition_intervention_group",
        "validation_policy": "max(1,ceil(connected_groups/10)); minimum10groups; seed42SHA256canonicalgroupidentity",
        "connected_group_count": len(groups),
        "validation_group_count": validation_count,
        "composition_signature_version": composition.SIGNATURE_VERSION,
        "native_supervision_contract": training_alignment.SUPERVISION_CONTRACT,
        "native_all_row_proof_executed": False,
        "source_pins": _source_pins(),
        "splits": summaries,
    }
    audit = {
        "schema": 1,
        "source_sha256": source_sha256,
        "variants": variants,
        "groups": groups,
        "coverage": dict(sorted(coverage.items())),
        "selected_source_sha256": _sha(selected_source),
        "past_unselected_actions_excluded_from_positive_rows": True,
        "native_token_mask_proof_performed": False,
        "no_case_or_composition_split_overlap": True,
    }
    return manifest, splits, audit, selected_source
