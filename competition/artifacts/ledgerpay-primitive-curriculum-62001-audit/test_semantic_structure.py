"""Check the supplemental normalization's invariants on independent toy records."""

import unittest
from copy import deepcopy

from semantic_structure import signature


def fixture():
    return {
        "case": {
            "case_id": "toy-case",
            "flow": "swap",
            "as_of": 100,
            "initial_evidence": [],
            "legs": [
                {
                    "leg_id": "a",
                    "kind": "source_transfer",
                    "amount_minor": 110,
                    "fee_minor": 10,
                    "asset": "A",
                    "network": "one",
                },
                {
                    "leg_id": "b",
                    "kind": "destination_transfer",
                    "amount_minor": 220,
                    "fee_minor": 20,
                    "asset": "B",
                    "network": "two",
                },
            ],
        },
        "evidence_store": [
            {
                "evidence_id": "first",
                "source": "provider",
                "record_id": "p",
                "leg_id": "a",
                "observed_at": 50,
                "facts": {
                    "state": "settled",
                    "final": True,
                    "amount_minor": 100,
                    "asset": "A",
                    "network": "one",
                    "transfer_id": "x",
                },
            },
            {
                "evidence_id": "second",
                "source": "chain",
                "record_id": "c",
                "leg_id": "b",
                "observed_at": 70,
                "facts": {
                    "state": "settled",
                    "final": True,
                    "amount_minor": 200,
                    "asset": "B",
                    "network": "two",
                    "transfer_id": "y",
                    "canonical": True,
                    "confirmations": 8,
                    "required_confirmations": 5,
                },
            },
        ],
    }


class SemanticStructureTests(unittest.TestCase):
    def test_only_nonauthoritative_notice_and_movement_marker_are_ignored(self):
        before = fixture()
        after = deepcopy(before)
        after["case"]["initial_evidence"] = [
            {
                "evidence_id": "pending",
                "source": "internal",
                "record_id": "i",
                "leg_id": "a",
                "observed_at": 20,
                "facts": {"order_status": "pending"},
            }
        ]
        after["evidence_store"][0]["facts"]["kind"] = "movement"
        self.assertEqual(signature(before), signature(after))
        after["case"]["initial_evidence"][0]["facts"]["order_status"] = "failed"
        self.assertNotEqual(signature(before), signature(after))

    def test_independent_arrival_order_is_ignored_but_history_event_order_is_kept(self):
        before = fixture()
        after = deepcopy(before)
        after["evidence_store"][0]["observed_at"], after["evidence_store"][1]["observed_at"] = 80, 30
        self.assertEqual(signature(before), signature(after))
        before["evidence_store"][0]["facts"]["event_at"] = 40
        pending = {
            "evidence_id": "later",
            "source": "provider",
            "record_id": "p",
            "leg_id": "a",
            "observed_at": 90,
            "facts": {"state": "pending", "final": False, "event_at": 60},
        }
        before["evidence_store"].append(pending)
        after = deepcopy(before)
        after["evidence_store"][-1]["facts"]["event_at"] = 10
        self.assertNotEqual(signature(before), signature(after))

    def test_asset_network_finality_and_transfer_multiplicity_remain_visible(self):
        before = fixture()
        for key, value in (("asset", "OTHER"), ("network", "OTHER"), ("canonical", False), ("confirmations", 1)):
            after = deepcopy(before)
            after["evidence_store"][1]["facts"][key] = value
            self.assertNotEqual(signature(before), signature(after))
        duplicate = deepcopy(before["evidence_store"][0])
        duplicate.update(evidence_id="duplicate", source="chain", record_id="other")
        before["evidence_store"].append(duplicate)
        after = deepcopy(before)
        after["evidence_store"][-1]["facts"]["transfer_id"] = "distinct-transfer"
        self.assertNotEqual(signature(before), signature(after))

    def test_informative_initial_evidence_is_preserved_and_future_foreign_are_excluded(self):
        before = fixture()
        after = deepcopy(before)
        after["case"]["initial_evidence"] = [after["evidence_store"].pop()]
        self.assertEqual(signature(before), signature(after))
        after = deepcopy(before)
        future, foreign = deepcopy(after["evidence_store"][0]), deepcopy(after["evidence_store"][0])
        future.update(evidence_id="future", observed_at=101)
        foreign.update(evidence_id="foreign", leg_id="outside")
        after["evidence_store"].extend((future, foreign))
        self.assertEqual(signature(before), signature(after))


if __name__ == "__main__":
    unittest.main()
