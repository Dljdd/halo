"""Fixed K mixed-leg TRAIN/internal-CE construction and decision-value character spans."""

import hashlib
import json
from collections import Counter
from dataclasses import asdict

from competition.ledgerpay.domain import Flow
from competition.ledgerpe_k.cases import MODES, build_world
from competition.ledgerpe_k.frontend import build_example

PARTITIONS = {
    2: ((0, 0), (0, 1)),
    3: ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)),
    4: (
        (0, 0, 0, 0),
        (0, 0, 0, 1),
        (0, 0, 1, 0),
        (0, 0, 1, 1),
        (0, 1, 0, 0),
        (0, 1, 0, 1),
        (0, 1, 1, 0),
        (0, 1, 1, 1),
    ),
}
MIXTURE = {"train": {2: 16, 3: 16, 4: 64}, "internal_ce": {2: 8, 3: 8, 4: 32}}
NAMESPACES = {"train": "ledgerpe-K-TRAIN", "internal_ce": "ledgerpe-K-internal-CE"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def decision_spans(target):
    """Return [start,end) content spans, excluding JSON quotes, in ASCII target characters."""
    if not target.isascii():
        raise ValueError("K decision targets must keep ASCII character/byte coordinates identical")
    value = json.loads(target)
    if json.dumps(value, separators=(",", ":"), allow_nan=False) != target:
        raise ValueError("Unchanged compact ordered target serialization required")
    offset, spans = 1, []
    for index, (name, item) in enumerate(value.items()):
        if index:
            offset += 1
        offset += len(json.dumps(name)) + 1
        encoded = json.dumps(item, separators=(",", ":"), allow_nan=False)
        if name in ("disposition", "next_action"):
            if type(item) is not str or encoded != '"' + item + '"':
                raise ValueError("Plain ASCII decision string required")
            span = {"field": name, "start": offset + 1, "end": offset + len(encoded) - 1, "value": item}
            if target[span["start"] : span["end"]] != item:
                raise ValueError("Decision-value character span differs")
            spans.append(span)
        offset += len(encoded)
    if offset != len(target) - 1 or [row["field"] for row in spans] != ["disposition", "next_action"]:
        raise ValueError("Exact two decision-value spans required")
    return spans


def partition_of(legs):
    names = {}
    return tuple(names.setdefault(leg.network, len(names)) for leg in legs)


def build_corpus(seed):
    """Generate exactly one fixed schedule; every target must pass or the entire build fails."""
    if type(seed) is not int or seed != 730202:
        raise ValueError("Prospectively fixed K seed730202 required")
    splits, metadata, summaries = {}, [], {}
    world_sets, prefix_sets = {}, {}
    for split, mixture in MIXTURE.items():
        rows, worlds, prefix_labels = [], set(), {}
        actions, dispositions, flows, legs_seen, networks, partitions = (Counter() for _ in range(6))
        per_action_partitions = {mode: Counter() for mode in MODES}
        case_ids = set()
        for mode_index, mode in enumerate(MODES):
            ordinal = 0
            for leg_count, count in mixture.items():
                for slot in range(count):
                    index = len(rows)
                    flow = tuple(Flow)[(mode_index + ordinal) % len(Flow)]
                    partition = PARTITIONS[leg_count][slot % len(PARTITIONS[leg_count])]
                    world = build_world(
                        seed,
                        index,
                        flow,
                        mode,
                        leg_count,
                        network_partition=partition,
                        counter_namespace=NAMESPACES[split],
                    )
                    row, audit = build_example(world)
                    actual_partition = partition_of(world.case.legs)
                    if actual_partition != partition or len(set(actual_partition)) > 2:
                        raise ValueError("Selected generic one/two-network topology differs")
                    target = row["prompt"][-1]["content"]
                    value = json.loads(target)
                    spans = decision_spans(target)
                    prefix = sha(canonical(row["prompt"][:-1]))
                    label = (value["disposition"], value["next_action"])
                    if prefix in prefix_labels and prefix_labels[prefix] != label:
                        raise ValueError("Identical public prefix has conflicting labels")
                    if prefix in prefix_labels or world.case.case_id in case_ids:
                        raise ValueError("Duplicate K public prefix or case identity")
                    prefix_labels[prefix] = label
                    case_ids.add(world.case.case_id)
                    world_sha = sha(
                        canonical(
                            {
                                "case": asdict(world.case),
                                "evidence_store": [asdict(item) for item in world.evidence_store],
                            }
                        )
                    )
                    if world_sha in worlds:
                        raise ValueError("Duplicate complete TRAIN/CE world")
                    worlds.add(world_sha)
                    rows.append(row)
                    part_name = "".join(map(str, actual_partition))
                    actions[audit["target_next_action"]] += 1
                    dispositions[audit["target_disposition"]] += 1
                    flows[flow.value] += 1
                    legs_seen[leg_count] += 1
                    networks[len(set(actual_partition))] += 1
                    partitions[part_name] += 1
                    per_action_partitions[mode][str(leg_count) + ":" + part_name] += 1
                    metadata.append(
                        {
                            "split": split,
                            "index": index,
                            "mode": mode,
                            "case_id": world.case.case_id,
                            "world_sha256": world_sha,
                            "row_sha256": sha(canonical(row)),
                            "target_sha256": sha(target.encode()),
                            "visible_prefix_sha256": prefix,
                            "flow": flow.value,
                            "legs": leg_count,
                            "network_partition": list(actual_partition),
                            "disposition": value["disposition"],
                            "next_action": value["next_action"],
                            "target_characters": len(target),
                            "decision_value_spans": spans,
                            "canonical_teacher_grade": audit["canonical_grade"],
                        }
                    )
                    ordinal += 1
        expected_per_action = sum(mixture.values())
        if len(actions) != 8 or set(actions.values()) != {expected_per_action}:
            raise ValueError("Fixed safe-action balance infeasible; no relabel/filter/resampling allowed")
        expected_legs = {leg_count: count * len(MODES) for leg_count, count in mixture.items()}
        if dict(legs_seen) != expected_legs or len(rows) != 8 * expected_per_action:
            raise ValueError("Fixed leg mixture or row count differs")
        for _mode, coverage in per_action_partitions.items():
            expected = {
                str(leg_count) + ":" + "".join(map(str, part)): count // len(PARTITIONS[leg_count])
                for leg_count, count in mixture.items()
                for part in PARTITIONS[leg_count]
            }
            if dict(coverage) != expected:
                raise ValueError("Every declared partition must occur exactly as scheduled per mode")
        splits[split] = rows
        world_sets[split], prefix_sets[split] = worlds, set(prefix_labels)
        summaries[split] = {
            "rows": len(rows),
            "actions": dict(actions),
            "dispositions": dict(dispositions),
            "flows": dict(flows),
            "legs": dict(legs_seen),
            "network_count": dict(networks),
            "network_partitions": dict(partitions),
            "per_mode_leg_partitions": per_action_partitions,
            "worlds": len(worlds),
            "unique_visible_prefixes": len(prefix_labels),
            "targets_canonical_valid": len(rows),
            "conflicting_identical_prefix_labels": 0,
            "counter_namespace": NAMESPACES[split],
        }
    if world_sets["train"] & world_sets["internal_ce"] or prefix_sets["train"] & prefix_sets["internal_ce"]:
        raise ValueError("K TRAIN/internal CE world or exact public prefix overlap")
    return (
        splits,
        metadata,
        {
            "schema": 1,
            "seed": seed,
            "single_pass_no_resample": True,
            "splits": summaries,
            "TRAIN_CE_world_disjoint": True,
            "TRAIN_CE_exact_prefix_disjoint": True,
            "semantic_composition_independence_claimed": False,
            "actual_tokenizer_native_mask_or_capacity_proof": False,
            "model_or_provider_calls": 0,
        },
    )
