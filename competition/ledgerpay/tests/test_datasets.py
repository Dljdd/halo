"""Check repeatable exports and separation of prompts from evaluation answers."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.datasets import benchmark_scenarios, export_dataset
from competition.ledgerpay.domain import Disposition
from competition.ledgerpay.evaluation import evaluate_investigations, score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.protocol import PROTOCOL_VERSION, build_conversation, serialize_action
from competition.ledgerpay.scenarios import build_scenarios


class DatasetTests(unittest.TestCase):
    def test_export_repeats_exactly_and_keeps_references_out_of_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            first = export_dataset(output, count=12, seed=18)
            second = export_dataset(output, count=12, seed=18)
            self.assertEqual(first, second)
            self.assertEqual(PROTOCOL_VERSION, first["protocol_version"])
            self.assertEqual(64, len(first["source_sha256"]["protocol.py"]))
            self.assertIn("chain_reorg", first["registered_families"])
            self.assertFalse(set(first["train_families"]) & set(first["eval_families"]))
            train = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
            cases = [json.loads(line) for line in (output / "eval_cases.jsonl").read_text().splitlines()]
            references = [json.loads(line) for line in (output / "eval_references.jsonl").read_text().splitlines()]
        self.assertEqual(len(train), 12)
        self.assertEqual(len(cases), 12)
        self.assertEqual({row["case"]["case_id"] for row in cases}, {row["case_id"] for row in references})
        for row in train:
            self.assertEqual(set(row), {"prompt"})
            self.assertEqual(row["prompt"][-1]["role"], "assistant")
            self.assertNotIn("required_evidence", json.dumps(row))
            self.assertNotIn("evidence_store", json.dumps(row))
        for row in cases:
            self.assertEqual(set(row), {"case"})
            self.assertNotIn("expected", row["case"])
            self.assertNotIn("family", row["case"])

    def test_zero_count_is_rejected_before_export(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            export_dataset(Path(directory) / "unused", count=0)

    def test_model_protocol_replays_the_same_evidence_as_rules(self):
        scenario = build_scenarios(split="eval", count=1, seed=3)[0]
        expert = investigate(InvestigationSession(scenario))
        responses = [
            json.dumps(
                {
                    "action": "lookup",
                    "source": row.lookup.source,
                    "record_id": row.lookup.record_id,
                }
            )
            for row in expert.observations
        ]
        responses.append(serialize_action(expert.diagnosis))
        policy = ChatPolicy("http://127.0.0.1:19001/v1", "test-model")
        with patch.object(policy, "complete", side_effect=responses):
            replay = policy.investigate(InvestigationSession(scenario))
        self.assertTrue(score_investigation(scenario, replay).task_success)

    def test_exported_expert_prefixes_match_every_live_request(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            export_dataset(output, count=12, seed=13)
            rows = [json.loads(line)["prompt"] for line in (output / "train.jsonl").read_text().splitlines()]
        scenarios = benchmark_scenarios("train", seed=13, count=12)
        for scenario, messages in zip(scenarios, rows, strict=True):
            assistant_indices = [index for index, message in enumerate(messages) if message["role"] == "assistant"]
            responses = [messages[index]["content"] for index in assistant_indices]
            policy = ChatPolicy("http://127.0.0.1:19001/v1", "test-model")
            with patch.object(policy, "complete", side_effect=responses) as complete:
                result = policy.investigate(InvestigationSession(scenario))
            requested = [call.args[0] for call in complete.call_args_list]
            self.assertTrue(score_investigation(scenario, result).task_success)
            self.assertEqual([messages[:index] for index in assistant_indices], requested)

    def test_budget_metadata_comes_from_actual_observations_including_errors(self):
        scenario = build_scenarios(count=1)[0]
        session = InvestigationSession(scenario)
        responses = []
        for _ in range(3):
            lookup = session.case.visible_records[0]
            responses.append(serialize_action(lookup))
            session.lookup(lookup)
        messages = build_conversation(session.case, responses, session.observations)
        payload = json.loads(messages[-1]["content"])
        self.assertEqual(session.lookup_count, payload["lookups_used"])
        self.assertEqual(0, payload["lookups_remaining"])
        self.assertTrue(payload["must_finish"])
        self.assertEqual("lookup_budget_exhausted", payload["observation"]["error"])
        zero_budget = replace(scenario.case, lookup_budget=0)
        self.assertTrue(json.loads(build_conversation(zero_budget)[-1]["content"])["must_finish"])

    def test_incorrect_expert_result_is_not_exported_as_success(self):
        scenario = benchmark_scenarios("train", count=1)[0]
        expert = investigate(InvestigationSession(scenario))
        incorrect = replace(expert, diagnosis=replace(expert.diagnosis, disposition=Disposition.UNRESOLVED))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("competition.ledgerpay.datasets.investigate", return_value=incorrect),
        ):
            output = Path(directory)
            with self.assertRaisesRegex(ValueError, "failed scoring"):
                export_dataset(output, count=1)
            self.assertFalse((output / "train.jsonl").exists())

    def test_primary_evaluation_requires_held_out_fee_balances(self):
        scenarios = benchmark_scenarios("eval", count=24, seed=9)
        train = benchmark_scenarios("train", count=24, seed=9)
        self.assertNotIn("fee_adjusted_settlement", {scenario.family for scenario in train})
        self.assertIn("fee_adjusted_settlement", {scenario.family for scenario in scenarios})
        report = evaluate_investigations(
            scenarios, [investigate(InvestigationSession(scenario)) for scenario in scenarios]
        )
        self.assertGreater(report["aggregate"]["settlement_required_cases"], 0)
        self.assertEqual(1.0, report["aggregate"]["task_success_rate"])


if __name__ == "__main__":
    unittest.main()
