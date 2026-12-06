"""Local freeze serialization, non-overlap and tamper-rejection checks."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

from competition.ledgerpay.compositional import SEEDS, build_compositional_scenarios
from competition.ledgerpay.compositional_freeze import (
    FROZEN_FILES,
    audit_nonoverlap,
    causal_signature,
    evaluation_contract,
    freeze_compositional,
    load_frozen_compositional,
)
from competition.ledgerpay.datasets import benchmark_scenarios
from competition.ledgerpay.hosted import _contract


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.prior = self.root / "prior.jsonl"
        self.prior.write_text(
            json.dumps({"scenario": asdict(benchmark_scenarios("eval", 101, 1)[0])}, default=sorted) + "\n"
        )

    def freeze(self, name="frozen", **overrides):
        arguments = {
            "frozen_at_utc": "2026-12-06T12:00:00+00:00",
            "source_commit": "1" * 40,
            "prior_files": [self.prior],
        }
        arguments.update(overrides)
        output = self.root / name
        manifest = freeze_compositional(output, **arguments)
        return output, manifest

    def test_roundtrip_deterministic_cases_and_same_existing_model_contract(self):
        first, manifest = self.freeze()
        second, repeated = self.freeze("repeated")
        self.assertEqual(manifest, repeated)
        self.assertEqual(72, manifest["case_count"])
        self.assertEqual(36, manifest["counterfactual_pairs"])
        self.assertFalse(manifest["model_calls_performed"])
        self.assertIsNone(manifest["scores"])
        for name in (*FROZEN_FILES, "frozen_eval_manifest.json"):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        cases = [json.loads(line) for line in (first / FROZEN_FILES[0]).read_text().splitlines()]
        self.assertTrue(all(set(row) == {"seed", "case"} for row in cases))
        for seed in SEEDS:
            scenarios = load_frozen_compositional(first / "frozen_eval_manifest.json", seed)
            self.assertEqual(build_compositional_scenarios(seed), scenarios)
            self.assertEqual(_contract(scenarios), evaluation_contract(scenarios))
        with self.assertRaises(FileExistsError):
            self.freeze()

    def test_manifest_and_sources_fail_closed(self):
        output, manifest = self.freeze()
        path = output / "frozen_eval_manifest.json"
        with (
            patch("competition.ledgerpay.compositional_freeze._source_hashes", return_value={}),
            self.assertRaisesRegex(ValueError, "source hash"),
        ):
            load_frozen_compositional(path, SEEDS[0])
        manifest["case_count"] = 71
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            load_frozen_compositional(path, SEEDS[0])

    def test_fixture_replacement_rejected_even_when_manifest_rehashed(self):
        for index, name in enumerate(FROZEN_FILES):
            output, manifest = self.freeze(f"tampered-{index}")
            path = output / name
            rows = path.read_text().splitlines()
            rows.reverse()
            path.write_text("\n".join(rows) + "\n")
            manifest["files"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
            (output / "frozen_eval_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "fixture"):
                load_frozen_compositional(output / "frozen_eval_manifest.json", SEEDS[0])

    def test_symlink_fixture_is_rejected(self):
        output, _ = self.freeze()
        fixture = output / FROZEN_FILES[0]
        backup = self.root / "copy.jsonl"
        fixture.rename(backup)
        fixture.symlink_to(backup)
        with self.assertRaises(ValueError):
            load_frozen_compositional(output / "frozen_eval_manifest.json", SEEDS[0])

    def test_exact_identifier_overlap_is_found_inside_training_message_strings(self):
        scenario = build_compositional_scenarios(SEEDS[0])[0]
        self.prior.write_text(
            json.dumps({"prompt": [{"role": "user", "content": json.dumps({"case_id": scenario.case.case_id})}]})
            + "\n"
        )
        with self.assertRaisesRegex(ValueError, "overlaps"):
            audit_nonoverlap([scenario], [self.prior])

    def test_renamed_ids_do_not_hide_normalized_causal_overlap(self):
        scenario = build_compositional_scenarios(SEEDS[0])[0]
        raw = asdict(scenario)
        original = json.dumps(raw, default=sorted)
        renamed = original
        identifiers = [scenario.case.case_id, scenario.case.order_id]
        identifiers += [leg.leg_id for leg in scenario.case.legs]
        identifiers += [item.evidence_id for item in scenario.evidence_store]
        identifiers += [item.record_id for item in scenario.evidence_store]
        identifiers += [item.facts["transfer_id"] for item in scenario.evidence_store if "transfer_id" in item.facts]
        for identifier in set(identifiers):
            renamed = renamed.replace(identifier, "renamed-" + identifier)
        changed = json.loads(renamed)
        self.assertEqual(causal_signature(scenario), causal_signature(changed))
        self.prior.write_text(json.dumps({"scenario": changed}) + "\n")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            audit_nonoverlap([scenario], [self.prior])

    def test_signature_ignores_inaccessible_future_but_tracks_observable_attribution(self):
        scenario = next(case for case in build_compositional_scenarios(SEEDS[0]) if case.family == "c01")
        future = next(item for item in scenario.evidence_store if item.observed_at > scenario.case.as_of)
        changed = replace(future, facts={"state": "pending", "final": False})
        altered = replace(
            scenario, evidence_store=tuple(changed if item == future else item for item in scenario.evidence_store)
        )
        self.assertEqual(causal_signature(scenario), causal_signature(altered))
        proof = next(item for item in scenario.evidence_store if "transfer_id" in item.facts)
        changed = replace(proof, facts={**proof.facts, "asset": "OTHER_ASSET"})
        altered = replace(
            scenario, evidence_store=tuple(changed if item == proof else item for item in scenario.evidence_store)
        )
        self.assertNotEqual(causal_signature(scenario), causal_signature(altered))

    def test_invalid_freeze_metadata_or_missing_prior_inputs_refused(self):
        for changes in ({"frozen_at_utc": "2026-12-06T12:00:00"}, {"source_commit": "short"}, {"prior_files": []}):
            with self.assertRaises(ValueError):
                self.freeze(**changes)
            self.assertFalse((self.root / "frozen").exists())


if __name__ == "__main__":
    unittest.main()
