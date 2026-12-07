"""Seal fresh development, confirmation and canary inputs before candidate work."""

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.datasets import benchmark_scenarios
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import PROTOCOL_VERSION, build_conversation
from competition.ledgerpe_evaluation.audit import compare, compare_file
from competition.ledgerpe_evaluation.cases import build_pairs
from competition.ledgerpe_evaluation.data import COUNTS, SEEDS, digest, scenario_contract, verify_bundle
from competition.ledgerpe_evaluation.reference import witness

OLD_MODULES = (
    "__init__",
    "domain",
    "scenarios",
    "investigation",
    "baseline",
    "evaluation",
    "protocol",
    "policy",
    "hosted",
    "datasets",
    "model_reference",
    "training_preflight",
    "training_diagnostic",
    "serve_evaluate",
    "compositional",
    "compositional_freeze",
    "merge_report",
)
STUDY_PROTOCOL_SHA = "61fb468baa5a9002870172638eb94fbea511407a5c6073936a02235362b5aae0"


def _lines(rows):
    return "".join(json.dumps(row, sort_keys=True, default=sorted) + "\n" for row in rows).encode()


def _descriptor(name, raw):
    return {"name": name, "bytes": len(raw), "sha256": digest(raw)}


def _pair_integrity(pairs):
    ids = set()
    for pair in pairs:
        if len(pair.cases) != 2:
            raise ValueError("Counterfactual groups require exactly two members")
        left, right = pair.cases
        if left.case.legs != right.case.legs or left.case.visible_records != right.case.visible_records:
            raise ValueError("A pair changed its case background")
        difference = 0
        for a, b in zip(left.evidence_store, right.evidence_store, strict=True):
            if (a.source, a.record_id, a.leg_id, a.evidence_id) != (b.source, b.record_id, b.leg_id, b.evidence_id):
                raise ValueError("A pair changed a record identity")
            difference += a.observed_at != b.observed_at
            difference += sum(a.facts.get(key) != b.facts.get(key) for key in a.facts.keys() | b.facts.keys())
        if difference != 1 or left.expected == right.expected:
            raise ValueError("A counterfactual must change one material fact and its reference")
        members = {row.case.case_id for row in pair.cases}
        if len(members) != 2 or members.intersection(ids):
            raise ValueError("Counterfactual membership overlaps")
        ids.update(members)
    return {"pair_groups": len(pairs), "unique_cases": len(ids), "one_material_fact_per_pair": True}


def _train_pair_audit(path, source, fixtures):
    manifest = json.loads(path.read_bytes())
    trajectories = [json.loads(line) for line in source.read_bytes().splitlines() if line]
    from_source = []
    for row in trajectories:
        for message in row["prompt"]:
            if message.get("role") == "user":
                payload = json.loads(message["content"])
                if "case" in payload:
                    from_source.append(payload["case"]["case_id"])
                    break
    fixture_ids = [json.loads(line)["case"]["case_id"] for line in fixtures.read_bytes().splitlines() if line]
    groups = manifest["pairs"]
    members = [case for pair in groups for case in pair["case_ids"]]
    if (
        len(groups) != 120
        or len({pair["group_id"] for pair in groups}) != 120
        or any(len(pair["case_ids"]) != 2 for pair in groups)
        or len(members) != len(set(members))
        or set(members) != set(from_source)
        or set(members) != set(fixture_ids)
    ):
        raise ValueError("Supplemental training pairs are incomplete, repeated or mismatched")
    return {
        "passed": True,
        "pair_groups": 120,
        "cases": 240,
        "all_members_in_supplemental_train_only": True,
        "source_sha256": digest(source.read_bytes()),
        "fixtures_sha256": digest(fixtures.read_bytes()),
        "pair_manifest_sha256": digest(path.read_bytes()),
        "scope": "Source/group partition specification; expanded Arrow split and mask proof is a separate required gate.",
    }


def freeze(args):
    if args.output.exists():
        raise ValueError("Preserve all earlier freezes")
    protocol = args.study_protocol.read_bytes()
    if digest(protocol) != STUDY_PROTOCOL_SHA:
        raise ValueError("Prospective study protocol differs from the preregistration")
    pairs = build_pairs(args.test_seed)
    test = [row for pair in pairs for row in pair.cases]
    random.Random(args.test_seed ^ 0xA19).shuffle(test)
    test = tuple(test)
    dev = tuple(benchmark_scenarios("train", args.dev_seed, 36))
    pair_proof = _pair_integrity(pairs)
    passes = {}
    for split, rows in (("dev", dev), ("test", test)):
        results = [(investigate if split == "dev" else witness)(InvestigationSession(row)) for row in rows]
        scores = [score_investigation(row, result) for row, result in zip(rows, results, strict=True)]
        if not all(score.task_success and score.lookup_count <= 2 for score in scores):
            raise ValueError("Independent witness cannot satisfy the unchanged grader")
        for row in rows:
            prompt = build_conversation(row.case, (), ())
            if any(key in prompt[-1]["content"] for key in ('"expected"', '"family"', '"required_evidence"')):
                raise ValueError("Evaluator metadata leaked into the observable case")
        passes[split] = {"cases": len(rows), "witness_passes": len(scores), "budget_violations": 0}
    overlap = {
        split: [compare_file(rows, path, require_structure=split == "test") for path in args.prior]
        for split, rows in (("dev", dev), ("test", test))
    }
    full_old = tuple(benchmark_scenarios("eval", 0, 600))
    raw_old_cases = _lines({"case": asdict(row.case)} for row in full_old)
    if digest(raw_old_cases) != "e4c1ff4546f8b9a7e5976a4a07429e57a7c8b18429aeda9530d8ab8fe3df1eff":
        raise ValueError("Complete historical 600-case regeneration differs from its published identity")
    old_v2 = tuple(row for seed in (101, 202, 303) for row in benchmark_scenarios("eval", seed, 24))
    for split, rows in (("dev", dev), ("test", test)):
        for name, prior in (("complete_historical_600", full_old), ("historical_v2_24x3", old_v2)):
            overlap[split].append(
                {"name": name, **compare(rows, [asdict(row) for row in prior], require_structure=split == "test")}
            )
    overlap["test"].append(
        {"name": "fresh_development_36", **compare(test, [asdict(row) for row in dev], require_structure=True)}
    )
    if not all(item["passed"] for entries in overlap.values() for item in entries):
        raise ValueError("Prospective inputs overlap a supplied earlier source")
    train_pairs = _train_pair_audit(args.train_pairs, args.train_source, args.train_fixtures)
    contents = {}
    for split, rows in (("dev", dev), ("test", test)):
        contents[f"{split}_cases.jsonl"] = _lines({"case": asdict(row.case)} for row in rows)
        contents[f"{split}_fixtures.jsonl"] = _lines(asdict(row) for row in rows)
    contents["test_pairs.json"] = (
        json.dumps(
            {
                "schema": 1,
                "pairs": [
                    {"group_id": pair.group_id, "case_ids": [row.case.case_id for row in pair.cases]} for pair in pairs
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()
    contents["execution_protocol.json"] = protocol
    for name in ("questions.jsonl", "manifest.json"):
        contents[f"regression/{name}"] = (args.canary / name).read_bytes()
    source_root = Path(__file__).parents[2]
    runtime_names = [f"competition/ledgerpay/{name}.py" for name in OLD_MODULES] + [
        "competition/ledgerpe_evaluation/__init__.py",
        "competition/ledgerpe_evaluation/data.py",
    ]
    runtime_sources = {name: digest((source_root / name).read_bytes()) for name in runtime_names}
    generation_sources = {path.name: digest(path.read_bytes()) for path in sorted(Path(__file__).parent.glob("*.py"))}
    files = {name: _descriptor(name, raw) for name, raw in contents.items()}
    test_sources = {
        str(path.relative_to(source_root)): digest(path.read_bytes())
        for path in sorted((Path(__file__).parent / "tests").glob("*.py"))
    }
    manifest = {
        "schema": 1,
        "benchmark_id": "ledgerpe-prospective-v2",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "protocol_version": PROTOCOL_VERSION,
        "study_protocol_sha256": STUDY_PROTOCOL_SHA,
        "generation_seeds": {"test": args.test_seed, "dev": args.dev_seed},
        "case_counts": dict(COUNTS),
        "canary_question_count": 24,
        "runtime_source_sha256": runtime_sources,
        "generation_source_sha256": generation_sources,
        "test_source_sha256": test_sources,
        "files": files,
        "splits": {
            split: {
                "case_count": len(rows),
                "inference_seeds": list(SEEDS[split]),
                "cases": files[f"{split}_cases.jsonl"],
                "fixtures": files[f"{split}_fixtures.jsonl"],
                "evaluation_contract": scenario_contract(rows),
            }
            for split, rows in (("dev", dev), ("test", test))
        },
        "pair_proof": pair_proof,
        "witness_proof": passes,
        "overlap": overlap,
        "supplemental_training_pair_proof": train_pairs,
        "limitations": "Fictional task, fixed canonical rubric, supplied-data structural checks, project-heldout public MMLU only; no production or universal semantic/pretraining claims.",
    }
    args.output.mkdir(parents=True)
    for name, raw in contents.items():
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    target = args.output / "evaluation_manifest.json"
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    verify_bundle(target)
    outward = {
        "schema": 1,
        "status": "frozen_before_any_new_training_or_model_queries",
        "benchmark_id": manifest["benchmark_id"],
        "manifest_sha256": digest(target.read_bytes()),
        "study_protocol_sha256": STUDY_PROTOCOL_SHA,
        "case_counts": dict(COUNTS),
        "pair_count": 36,
        "stratum_counts": {"count": 6, "cases_per_stratum": 12},
        "flow_counts_test": dict(Counter(row.case.flow for row in test)),
        "canary_unique_questions": 24,
        "witness_proof": passes,
        "overlap": overlap,
        "supplemental_training_pair_proof": train_pairs,
        "runtime_source_sha256": runtime_sources,
        "generation_source_sha256": generation_sources,
        "test_source_sha256": test_sources,
        "file_hashes": {name: {"bytes": row["bytes"], "sha256": row["sha256"]} for name, row in files.items()},
        "gold_or_case_ids_in_this_receipt": False,
        "model_queries": 0,
        "GPU_jobs": 0,
    }
    (args.output / "custodian-clearance.json").write_text(json.dumps(outward, indent=2, sort_keys=True) + "\n")
    return outward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-seed", type=int, required=True)
    parser.add_argument("--dev-seed", type=int, required=True)
    parser.add_argument("--study-protocol", type=Path, required=True)
    parser.add_argument("--canary", type=Path, required=True)
    parser.add_argument("--prior", type=Path, action="append", default=[])
    parser.add_argument("--train-pairs", type=Path, required=True)
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--train-fixtures", type=Path, required=True)
    args = parser.parse_args()
    receipt = freeze(args)
    sys.stdout.write(
        json.dumps(
            {
                key: receipt[key]
                for key in ("status", "manifest_sha256", "case_counts", "pair_count", "canary_unique_questions")
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
