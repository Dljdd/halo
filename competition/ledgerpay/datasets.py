"""Export fictional demonstrations and separate evaluation artifacts."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import PROTOCOL_VERSION, build_conversation, serialize_action
from competition.ledgerpay.scenarios import FAMILIES, build_scenarios

HELD_OUT_FAMILIES = frozenset({"contradictory_status", "unmatched_deposit", "chain_reorg", "fee_adjusted_settlement"})


def benchmark_scenarios(split: str = "eval", seed: int = 0, count: int = 24):
    """Reserve whole incident families for evaluation, beyond the fixture-level variants."""
    if split not in {"train", "eval"} or isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Benchmark requires train/eval split and a positive integer count")
    if not HELD_OUT_FAMILIES.issubset(FAMILIES):
        raise ValueError("Every held-out incident family must be registered before exporting a benchmark")
    selected = HELD_OUT_FAMILIES if split == "eval" else set(FAMILIES) - HELD_OUT_FAMILIES
    pool_size = ((count + len(selected) - 1) // len(selected)) * len(FAMILIES)
    pool = build_scenarios(split=split, seed=seed, count=pool_size)
    scenarios = tuple(row for row in pool if row.family in selected)[:count]
    if len(scenarios) != count:
        raise ValueError("Incident generation did not produce the requested benchmark count")
    return scenarios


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
        session = InvestigationSession(scenario)
        responses = []
        for observation in result.observations:
            responses.append(serialize_action(observation.lookup))
            actual = session.lookup(observation.lookup)
            if actual != observation:
                raise ValueError("Expert trace differs from the replayed session evidence")
        responses.append(serialize_action(result.diagnosis))
        messages = build_conversation(session.case, responses, session.observations)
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
                "settlements": [asdict(settlement) for settlement in row.expected.settlements],
            }
            for row in evaluation
        ],
    }
    manifest = {
        "purpose": "fictional_rules_demonstrations_not_validated_model_training_data",
        "protocol_version": PROTOCOL_VERSION,
        "registered_families": list(FAMILIES),
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parent.glob("*.py"))
        },
        "seed": seed,
        "train_count": len(train),
        "eval_count": len(evaluation),
        "train_families": sorted({row.family for row in train}),
        "eval_families": sorted({row.family for row in evaluation}),
        "files": {name: write_jsonl(output / name, rows) for name, rows in artifacts.items()},
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
