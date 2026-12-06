"""Evaluator-owned overlap and strict teacher replay audit; outputs contain no final examples."""

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from semantic_structure import signature

from competition.ledgerpay import compositional_freeze, domain
from competition.ledgerpay.compositional import SEEDS
from competition.ledgerpay.compositional_freeze import _identifiers, causal_signature, load_frozen_compositional
from competition.ledgerpay.datasets import benchmark_scenarios
from competition.ledgerpay.domain import (
    Case,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Settlement,
    Source,
)
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import build_conversation, parse_action


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def decode(raw):
    def evidence(item):
        return Evidence(**{**item, "source": Source(item["source"])})

    case = raw["case"]
    expected = raw["expected"]
    return Scenario(
        raw["family"],
        Case(
            **{
                **case,
                "flow": Flow(case["flow"]),
                "legs": tuple(Leg(**leg) for leg in case["legs"]),
                "initial_evidence": tuple(evidence(item) for item in case["initial_evidence"]),
                "visible_records": tuple(
                    Lookup(Source(item["source"]), item["record_id"]) for item in case["visible_records"]
                ),
            }
        ),
        tuple(evidence(item) for item in raw["evidence_store"]),
        Expected(
            Disposition(expected["disposition"]),
            frozenset(NextAction(item) for item in expected["next_actions"]),
            frozenset(expected["required_evidence"]),
            frozenset(NextAction(item) for item in expected["forbidden_actions"]),
            tuple(Settlement(**item) for item in expected["settlements"]),
        ),
    )


class PublicSession:
    """Expose only the real session's policy interface to the teacher replay."""

    def __init__(self, scenario):
        self.__session = InvestigationSession(scenario)

    @property
    def case(self):
        return self.__session.case

    @property
    def observations(self):
        return self.__session.observations

    @property
    def lookup_count(self):
        return self.__session.lookup_count

    def lookup(self, value):
        return self.__session.lookup(value)

    def finish(self, value):
        return self.__session.finish(value)


def check_prompt(value):
    if isinstance(value, dict):
        if {"family", "expected", "scenario", "evidence_store", "required_evidence", "forbidden_actions"}.intersection(
            value
        ):
            raise ValueError("Evaluator metadata entered a model-visible payload")
        for item in value.values():
            check_prompt(item)
    if isinstance(value, list):
        for item in value:
            check_prompt(item)


def prior_prompt(row):
    if "scenario" in row:
        return row["scenario"]
    if "case" in row:
        return row
    case, evidence = None, []
    for message in row["prompt"]:
        if message["role"] != "user":
            continue
        payload = json.loads(message["content"])
        case = payload.get("case", case)
        evidence.extend(payload.get("observation", {}).get("evidence", []))
    return {"case": case, "evidence_store": evidence}


def intersections(previous, final):
    original = {causal_signature(item) for item in previous}
    final_original = {causal_signature(item) for item in final}
    strong = {signature(item) for item in previous}
    final_strong = {signature(item) for item in final}
    common = strong.intersection(final_strong)
    return {
        "case_count": len(previous),
        "identifier_intersections": len(_identifiers(previous).intersection(_identifiers(final))),
        "frozen_structural_signature_intersections": len(original.intersection(final_original)),
        "supplemental_signature_intersections": len(common),
        "input_cases_with_supplemental_overlap": sum(signature(item) in common for item in previous),
        "final_cases_with_supplemental_overlap": sum(signature(item) in common for item in final),
    }


def audit(args):
    inputs = {"source": args.source, "fixtures": args.fixtures, "coverage": args.coverage}
    expected_hashes = {
        "source": args.expected_source_sha256,
        "fixtures": args.expected_fixtures_sha256,
        "coverage": args.expected_coverage_sha256,
    }
    for name, path in inputs.items():
        if sha(path) != expected_hashes[name]:
            raise ValueError("Supplied input hash mismatch: " + name)
    normalizer = Path(__file__).with_name("semantic_structure.py")
    normalizer_receipt = json.loads(Path(__file__).with_name("normalizer-freeze.json").read_text())
    assert sha(normalizer) == normalizer_receipt["source_sha256"]
    assert sha(Path(compositional_freeze.__file__)) == normalizer_receipt["underlying_frozen_signature_source_sha256"]
    coverage = json.loads(args.coverage.read_text())
    for name, digest in coverage["source_sha256"].items():
        path = args.generator_source if name == "primitive_curriculum.py" else Path(domain.__file__).with_name(name)
        assert sha(path) == digest
    spec = importlib.util.spec_from_file_location("audited_primitive_teacher", args.generator_source)
    teacher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teacher)
    trajectories, fixtures = rows(args.source), rows(args.fixtures)
    assert len(trajectories) == len(fixtures) and len(fixtures) > 0
    assert len({item["case"]["case_id"] for item in fixtures}) == len(fixtures)
    counts, dispositions, flows, actions, primitives, lookup_sources = (Counter() for _ in range(6))
    for trajectory, raw in zip(trajectories, fixtures, strict=True):
        assert set(trajectory) == {"prompt"}
        scenario = decode(raw)
        messages = trajectory["prompt"]
        session, responses, result = InvestigationSession(scenario), [], None
        for message in messages:
            assert set(message) == {"role", "content"}
            if message["role"] == "user":
                check_prompt(json.loads(message["content"]))
        for index in range(2, len(messages), 2):
            assert messages[:index] == build_conversation(session.case, responses, session.observations)
            assert messages[index]["role"] == "assistant" and result is None
            raw_action = messages[index]["content"]
            action = parse_action(raw_action)
            responses.append(raw_action)
            if isinstance(action, Lookup):
                session.lookup(action)
            else:
                result = session.finish(action)
        assert result is not None and messages == build_conversation(session.case, responses, session.observations)
        assert score_investigation(scenario, result).task_success
        assert teacher.teach(PublicSession(scenario)) == result
        assert result.lookup_count <= 2 and result.budget_violations == 0
        assert result.diagnosis.next_action != NextAction.RESUBMIT_PAYMENT
        counts["canonical_teacher_success_count"] += 1
        counts["empty_initial_cases"] += not scenario.case.initial_evidence
        counts["empty_lookup_observations"] += sum(not observation.evidence for observation in result.observations)
        counts["empty_first_lookup_continuations"] += (
            len(result.observations) > 1 and not result.observations[0].evidence
        )
        counts["settlement_required_cases"] += bool(scenario.expected.settlements)
        counts["unresolved_with_supported_balances"] += (
            scenario.expected.disposition == Disposition.UNRESOLVED and bool(scenario.expected.settlements)
        )
        counts["multiple_required_leg_balances"] += len(scenario.expected.settlements) > 1
        counts["nonzero_fee_cases"] += any(leg.fee_minor > 0 for leg in scenario.case.legs)
        dispositions[result.diagnosis.disposition] += 1
        flows[scenario.case.flow] += 1
        actions[result.diagnosis.next_action] += 1
        primitives[scenario.family] += 1
        lookup_sources.update(observation.lookup.source for observation in result.observations)
    observed = {
        **dict(counts),
        "case_count": len(fixtures),
        "dispositions": dict(dispositions),
        "flows": dict(flows),
        "safe_next_actions": dict(actions),
        "primitives": dict(primitives),
        "lookup_sources": dict(lookup_sources),
    }
    raw_coverage_matches = (
        coverage["files"]["source-trajectories.jsonl"]["sha256"] == expected_hashes["source"]
        and coverage["files"]["training-fixtures.jsonl"]["sha256"] == expected_hashes["fixtures"]
    )
    if raw_coverage_matches:
        assert all(coverage[key] == value for key, value in observed.items())
    final = [asdict(scenario) for seed in SEEDS for scenario in load_frozen_compositional(args.final_manifest, seed)]
    current = intersections(fixtures, final)
    strong_final = {signature(item) for item in final}
    excluded = sorted(item["case"]["case_id"] for item in fixtures if signature(item) in strong_final)
    old_train = benchmark_scenarios("train", 0, 600)
    old_eval = benchmark_scenarios("eval", 0, 600)
    old_reward = benchmark_scenarios("train", 29, 36)
    train_messages, eval_cases = rows(args.old_train), rows(args.old_eval_cases)
    assert [prior_prompt(item)["case"] for item in train_messages] == json.loads(
        json.dumps([asdict(item.case) for item in old_train])
    )
    assert [item["case"] for item in eval_cases] == json.loads(json.dumps([asdict(item.case) for item in old_eval]))
    assert [prior_prompt(item)["case"] for item in rows(args.old_reward)] == json.loads(
        json.dumps([asdict(item.case) for item in old_reward])
    )
    priors = {
        "complete_old_train600": [asdict(item) for item in old_train],
        "complete_old_eval600": [asdict(item) for item in old_eval],
        "actual_old_reward_histories": [prior_prompt(item) for item in rows(args.old_reward)],
        "complete_old_reward36": [asdict(item) for item in old_reward],
        "actual_old_frozen72": [prior_prompt(item) for item in rows(args.old_frozen)],
    }
    prior_results = {name: intersections(items, final) for name, items in priors.items()}
    prior_results["actual_old_reward_histories"]["identifier_intersections"] = len(
        _identifiers(rows(args.old_reward)).intersection(_identifiers(final))
    )
    hashes = {name: {"bytes": path.stat().st_size, "sha256": sha(path)} for name, path in inputs.items()}
    exclusion_receipt = {
        "schema": 1,
        "purpose": "TRAIN_only_exclusions; no final IDs or answers",
        "input_files": hashes,
        "prior_input_files": {
            name: {"bytes": path.stat().st_size, "sha256": sha(path)}
            for name, path in {
                "old_train": args.old_train,
                "old_eval_cases": args.old_eval_cases,
                "old_reward": args.old_reward,
                "old_frozen": args.old_frozen,
            }.items()
        },
        "clearance_scope": "Training-data integrity and nonoverlap only; no model or job authorization.",
        "required_training_start": "Fresh pinned base, never the previously trained adapter.",
        "normalizer_sha256": sha(normalizer),
        "exclude_training_case_ids": excluded,
        "exclusion_count": len(excluded),
        "raw_inputs_modified": False,
        "replacement_or_gold_tuning": False,
    }
    args.exclusions_output.write_text(json.dumps(exclusion_receipt, indent=2, sort_keys=True) + "\n")
    passed = not excluded and all(
        value["identifier_intersections"] == 0 and value["supplemental_signature_intersections"] == 0
        for value in [current, *prior_results.values()]
    )
    return {
        "schema": 1,
        "status": "passed" if passed else "blocked_semantic_overlap",
        "training_cleared": passed,
        "input_files": hashes,
        "generator_source_sha256": sha(args.generator_source),
        "normalizer_sha256": sha(normalizer),
        "normalizer_freeze": normalizer_receipt,
        "actual_train_overlap": current,
        "prior_overlap": prior_results,
        "teacher_strict_replay_and_public_interface_reteach_passed": len(fixtures),
        "coverage": observed,
        "raw_coverage_receipt_exactly_reproduced": raw_coverage_matches,
        "final_reference_details_in_output": False,
        "final_manifest_sha256": sha(args.final_manifest),
        "model_calls": 0,
        "network_calls": 0,
        "inputs_or_frozen_benchmark_modified": False,
        "limits": [
            "The committed structural signature remains unchanged. This separately frozen coarsening can conservatively reject near-overlap; it is not universal semantic equivalence.",
            "All actual visible reward histories are checked. Complete canonical old600 TRAIN/eval and reward36 fixtures are separately regenerated and matched to the actual exported cases.",
            "No model quality or numerical adapter-merge equivalence is established.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "fixtures",
        "coverage",
        "generator-source",
        "final-manifest",
        "old-train",
        "old-eval-cases",
        "old-reward",
        "old-frozen",
        "output",
        "exclusions-output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("expected-source-sha256", "expected-fixtures-sha256", "expected-coverage-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    result = audit(args)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "status": result["status"],
                "training_cleared": result["training_cleared"],
                "teacher_rows_passed": result["teacher_strict_replay_and_public_interface_reteach_passed"],
                "overlap_case_count": result["actual_train_overlap"]["input_cases_with_supplemental_overlap"],
            }
        )
        + "\n"
    )
