"""Export fictional demonstrations and separate evaluation artifacts."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import SYSTEM_PROMPT, diagnosis_action
from competition.ledgerpay.scenarios import FAMILIES, build_scenarios

HELD_OUT_FAMILIES = frozenset({"contradictory_status", "unmatched_deposit"})


def benchmark_scenarios(split: str = "eval", seed: int = 0, count: int = 24):
    """Reserve whole incident families for evaluation, beyond the fixture-level variants."""
    if split not in {"train", "eval"} or isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Benchmark requires train/eval split and a positive integer count")
    selected = HELD_OUT_FAMILIES if split == "eval" else set(FAMILIES) - HELD_OUT_FAMILIES
    pool_size = ((count + len(selected) - 1) // len(selected)) * len(FAMILIES)
    pool = build_scenarios(split=split, seed=seed, count=pool_size)
    return tuple(row for row in pool if row.family in selected)[:count]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    contents = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(contents)
    return hashlib.sha256(contents.encode()).hexdigest()


def export_dataset(output: Path, count: int = 120, seed: int = 0) -> dict:
    if count < 1:
        raise ValueError("Dataset count must be positive")
    output.mkdir(parents=True, exist_ok=True)
    train = benchmark_scenarios(split="train", seed=seed, count=count)
    evaluation = benchmark_scenarios(split="eval", seed=seed, count=count)
    if {row.case.case_id for row in train} & {row.case.case_id for row in evaluation}:
        raise ValueError("Training and evaluation case IDs overlap")
    if {row.family for row in train} & {row.family for row in evaluation}:
        raise ValueError("Training and evaluation causal families overlap")
    demonstrations = []
    for scenario in train:
        result = investigate(InvestigationSession(scenario))
        if not score_investigation(scenario, result).task_success:
            raise ValueError("Rules demonstration failed scoring; refusing to export it as an expert example")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(asdict(scenario.case), sort_keys=True)},
        ]
        for observation in result.observations:
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "action": "lookup",
                                **asdict(observation.lookup),
                            },
                            sort_keys=True,
                        ),
                    },
                    {"role": "user", "content": json.dumps(asdict(observation), sort_keys=True)},
                ]
            )
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(diagnosis_action(result.diagnosis), sort_keys=True),
            }
        )
        demonstrations.append({"prompt": messages})
    artifacts = {
        "train.jsonl": demonstrations,
        "eval_cases.jsonl": [{"case": asdict(row.case)} for row in evaluation],
        "eval_references.jsonl": [
            {
                "case_id": row.case.case_id,
                "family": row.family,
                "disposition": row.expected.disposition,
                "next_actions": sorted(row.expected.next_actions),
                "required_evidence": sorted(row.expected.required_evidence),
                "forbidden_actions": sorted(row.expected.forbidden_actions),
            }
            for row in evaluation
        ],
    }
    manifest = {
        "purpose": "fictional_rules_demonstrations_not_validated_model_training_data",
        "seed": seed,
        "train_count": len(train),
        "eval_count": len(evaluation),
        "train_families": sorted({row.family for row in train}),
        "eval_families": sorted({row.family for row in evaluation}),
        "files": {name: write_jsonl(output / name, rows) for name, rows in artifacts.items()},
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
