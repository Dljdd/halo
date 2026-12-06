import hashlib
import json
import unittest
from copy import deepcopy
from unittest.mock import patch

from competition.ledgerpay import training_alignment as alignment
from competition.ledgerpay.domain import (
    Case,
    Diagnosis,
    Disposition,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Observation,
    Source,
)
from competition.ledgerpay.protocol import build_conversation, serialize_action


def trajectory(case_id):
    record = Lookup(Source.PROVIDER, "provider-record")
    case = Case(case_id, Flow.OFFRAMP, 100, "order", (Leg("leg", "payout", 100, "A", "N"),), (), (record,))
    finish = Diagnosis(Disposition.UNRESOLVED, (), NextAction.ESCALATE, "The record is unavailable.")
    return {
        "prompt": build_conversation(case, [serialize_action(record), serialize_action(finish)], [Observation(record)])
    }


class TrainingAlignmentTests(unittest.TestCase):
    def test_split_groups_whole_cases_before_expansion(self):
        rows = [trajectory(str(index)) for index in range(12)]
        original = deepcopy(rows)
        splits = alignment.case_splits(rows, 3)
        repeated = alignment.case_splits(list(reversed(rows)), 3)
        self.assertEqual(splits, repeated)
        self.assertEqual(rows, original)
        ids = {split: {alignment.trajectory_case_id(row) for row in values} for split, values in splits.items()}
        self.assertEqual((len(ids["train"]), len(ids["test"])), (9, 3))
        self.assertFalse(ids["train"] & ids["test"])
        for split, values in splits.items():
            expanded = [decision for row in values for decision in alignment.decision_rows(row)]
            self.assertEqual(len(expanded), len(values) * 2)
            self.assertEqual(
                {json.loads(row["prompt"][1]["content"])["case"]["case_id"] for row in expanded}, ids[split]
            )

    def test_decision_rows_expose_only_current_history_and_one_target(self):
        row = trajectory("case")
        first, final = alignment.decision_rows(row)
        self.assertEqual(first["prompt"], row["prompt"][:3])
        self.assertNotIn("observation", first["prompt"][-2]["content"])
        self.assertEqual(final, row)
        first["prompt"][0]["content"] = "changed"
        self.assertNotEqual(first["prompt"][0], row["prompt"][0])

    def test_rejects_reference_fields_mismatched_observations_and_early_finish(self):
        for location in ("row", "case", "counter", "observation", "finish"):
            with self.subTest(location=location):
                row = trajectory("case")
                if location == "row":
                    row["expected"] = "hidden"
                elif location == "case":
                    payload = json.loads(row["prompt"][1]["content"])
                    payload["case"]["expected"] = "hidden"
                    row["prompt"][1]["content"] = json.dumps(payload)
                elif location == "counter":
                    payload = json.loads(row["prompt"][3]["content"])
                    payload["lookups_used"] = 0
                    row["prompt"][3]["content"] = json.dumps(payload)
                elif location == "observation":
                    payload = json.loads(row["prompt"][3]["content"])
                    payload["observation"]["lookup"]["record_id"] = "different"
                    row["prompt"][3]["content"] = json.dumps(payload)
                else:
                    row["prompt"][2] = deepcopy(row["prompt"][-1])
                with self.assertRaises(ValueError):
                    alignment.decision_rows(row)

    def test_rejects_duplicate_cases_and_invalid_split_sizes(self):
        for count in (0, 2, True):
            with self.assertRaises(ValueError):
                alignment.case_splits([trajectory("a"), trajectory("b")], count)
        with self.assertRaises(ValueError):
            alignment.case_splits([trajectory("a"), trajectory("a")], 1)

    def test_template_patch_refuses_unknown_assets_and_changes_only_the_owned_block(self):
        with self.assertRaises(ValueError):
            alignment.aligned_chat_template("unverified template")
        source = "prefix\n" + alignment._THINKING_BLOCK + "\nsuffix"
        with patch.object(alignment, "PRISTINE_TEMPLATE_SHA256", hashlib.sha256(source.encode()).hexdigest()):
            result = alignment.aligned_chat_template(source)
        self.assertEqual(result, "prefix\n" + alignment._ALIGNED_BLOCK + "\nsuffix")


if __name__ == "__main__":
    unittest.main()
