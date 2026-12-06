"""Reproduce the saved primary comparison and teacher traces without model calls."""

import argparse
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.datasets import benchmark_scenarios
from competition.ledgerpay.domain import Lookup
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.protocol import build_conversation, parse_action
from competition.ledgerpay.serve_evaluate import verify_frozen_evaluation, verify_regression


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReplayPolicy(ChatPolicy):
    def __init__(self, report):
        super().__init__(
            "http://127.0.0.1:19001/v1", report["model"], seed=report["seed"], request_limit=72, max_output_tokens=768
        )
        self.pending = deque(report["request_traces"])

    def complete(self, messages):
        trace = self.pending.popleft()
        assert messages == trace["messages"]
        assert trace["case_id"] == self._case_id
        assert trace["error_type"] is None
        assert trace["returned_model"] == self.model
        assert trace["request_parameters"] == self.parameters
        self._request_traces.append(trace)
        return trace["response"]


def verify(reports, inputs, train_data):
    provenance = json.loads((reports / "modal-provenance.json").read_text())
    summary = json.loads((reports / "summary.json").read_text())
    for name, entry in provenance["files"].items():
        path = reports / name
        assert path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"]
    assert verify_frozen_evaluation(inputs / "frozen_eval_manifest.json") == summary["frozen_evaluation"]
    for name, entry in provenance["plan"]["bundle_inventory"]["files"].items():
        path = inputs / name
        assert path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"]
    expert_passed, replayed_reports = 0, []
    for seed in (101, 202, 303):
        scenarios = benchmark_scenarios("eval", seed, 24)
        expert_passed += sum(
            score_investigation(s, investigate(InvestigationSession(s))).task_success for s in scenarios
        )
        for phase in ("base", "trained"):
            original = json.loads((reports / f"{phase}-seed{seed}.json").read_text())
            policy = ReplayPolicy(original)
            replayed = json.loads(json.dumps(evaluate_model(scenarios, policy)))
            assert not policy.pending
            for key in (
                "aggregate",
                "by_family",
                "cases",
                "evaluation_contract",
                "investigations",
                "completed_evaluation",
                "request_traces",
                "usage",
            ):
                assert original[key] == replayed[key], (phase, seed, key)
            replayed_reports.append(
                {
                    "phase": phase,
                    "seed": seed,
                    "request_count": len(original["request_traces"]),
                    "case_count": 24,
                    "success_count": sum(c["task_success"] for c in original["cases"]),
                }
            )
    assert expert_passed == 72
    teacher_by_id = {s.case.case_id: s for s in benchmark_scenarios("train", 0, 600)}
    replayed_teacher_ids = set()
    for line in train_data.read_text().splitlines():
        messages = json.loads(line)["prompt"]
        case_id = json.loads(messages[1]["content"])["case"]["case_id"]
        assert case_id not in replayed_teacher_ids
        replayed_teacher_ids.add(case_id)
        scenario = teacher_by_id[case_id]
        session, responses = InvestigationSession(scenario), []
        for index in range(2, len(messages), 2):
            assert messages[:index] == build_conversation(session.case, responses, session.observations)
            raw = messages[index]["content"]
            action = parse_action(raw)
            responses.append(raw)
            if isinstance(action, Lookup):
                session.lookup(action)
            else:
                assert score_investigation(scenario, session.finish(action)).task_success
        assert messages == build_conversation(session.case, responses, session.observations)
    assert replayed_teacher_ids == set(teacher_by_id)
    questions, canary_manifest = verify_regression(inputs / "regression/questions.jsonl")
    questions_by_id = {row["id"]: row for row in questions}
    canary = []
    for phase in ("base", "trained"):
        result = json.loads((reports / f"{phase}-regression.json").read_text())
        for seed_report in result["seeds"]:
            assert seed_report["case_count"] == 24
            correct, failed = 0, 0
            for case, trace in zip(seed_report["cases"], seed_report["request_traces"], strict=True):
                row = questions_by_id[case["id"]]
                options = "\n".join(
                    f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True)
                )
                expected_prompt = [
                    {
                        "role": "user",
                        "content": f"{row['question']}\n{options}\nReply with exactly one letter: A, B, C, or D.",
                    }
                ]
                assert trace["messages"] == expected_prompt
                assert trace["request_parameters"] == {
                    "model": seed_report["model"],
                    "temperature": 0,
                    "max_tokens": 8,
                    "seed": seed_report["seed"],
                }
                assert trace["returned_model"] == seed_report["model"] and trace["error_type"] is None
                assert case["expected_answer_index"] == row["answer"]
                answer = trace["response"].strip()
                assert (answer == "ABCD"[row["answer"]]) == case["correct"]
                assert (answer not in "ABCD" or len(answer) != 1) == (case["failure"] is not None)
                correct += case["correct"]
                failed += case["failure"] is not None
            assert correct == seed_report["correct_count"] and failed == seed_report["failure_count"]
            canary.append(
                {"phase": phase, "seed": seed_report["seed"], "correct": correct, "failed": failed, "cases": 24}
            )
    return {
        "artifact_hash_count": len(provenance["files"]),
        "input_bundle_hash_count": len(provenance["plan"]["bundle_inventory"]["files"]),
        "exactly_replayed_model_reports": replayed_reports,
        "expert_passed": expert_passed,
        "expert_cases": 72,
        "teacher_traces_and_scores_passed": len(replayed_teacher_ids),
        "canary_unique_questions": len(questions),
        "canary_question_sha256": canary_manifest["questions_sha256"],
        "regraded_canary": canary,
        "network_requests": 0,
        "model_calls": 0,
        "gpu_jobs": 0,
        "numerical_adapter_merge_equivalence_established": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reports", "inputs", "train-data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.reports, args.inputs, args.train_data)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "status": "passed",
                "model_reports": 6,
                "teacher_traces": 600,
                "expert_cases": 72,
                "canary_unique_questions": 24,
                "network_requests": 0,
                "model_calls": 0,
            }
        )
        + "\n"
    )
