"""Check repeatable exports and separation of prompts from evaluation answers."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay.baseline import investigate
from competition.ledgerpay.datasets import export_dataset
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.policy import ChatPolicy, diagnosis_action
from competition.ledgerpay.scenarios import build_scenarios


class DatasetTests(unittest.TestCase):
    def test_export_repeats_exactly_and_keeps_references_out_of_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            first = export_dataset(output, count=12, seed=18)
            second = export_dataset(output, count=12, seed=18)
            self.assertEqual(first, second)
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
        responses.append(json.dumps(diagnosis_action(expert.diagnosis)))
        policy = ChatPolicy("http://127.0.0.1:19001/v1", "test-model")
        with patch.object(policy, "complete", side_effect=responses):
            replay = policy.investigate(InvestigationSession(scenario))
        self.assertTrue(score_investigation(scenario, replay).task_success)


if __name__ == "__main__":
    unittest.main()
