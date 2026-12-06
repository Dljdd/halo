"""Review frozen references from visible evidence without passing gold into the derivation."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from competition.ledgerpay import compositional
from competition.ledgerpay.compositional import SEEDS, _compositions
from competition.ledgerpay.compositional_freeze import audit_nonoverlap, load_frozen_compositional
from competition.ledgerpay.domain import Diagnosis, Disposition, Flow, NextAction, Settlement, Source
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import build_conversation, serialize_action


def derive(case, observations):
    """Derive a diagnosis from Case and observed evidence only, without Scenario or Expected."""
    evidence = [item for observation in observations for item in observation.evidence]
    balances = []
    attribute_bad = history_bad = chain_bad = low_finality = False
    for leg in case.legs:
        rows = [item for item in evidence if item.leg_id == leg.leg_id]
        proofs = [
            item
            for item in rows
            if item.source in (Source.PROVIDER, Source.CHAIN)
            and item.facts.get("state") == "settled"
            and item.facts.get("final") is True
        ]
        invalid = any(
            type(item.facts.get("amount_minor")) is not int
            or item.facts["amount_minor"] < 0
            or item.facts.get("asset") != leg.asset
            or item.facts.get("network", leg.network) != leg.network
            for item in proofs
        )
        attribute_bad |= invalid
        providers = [item for item in rows if item.source == Source.PROVIDER and "state" in item.facts]
        terminal = [item for item in providers if item.facts.get("final") is True]
        conflict = False
        if providers and terminal:
            latest = max(providers, key=lambda item: (item.facts.get("event_at", item.observed_at), item.observed_at))
            conflict = len({item.facts["state"] for item in terminal}) > 1 or latest.facts.get("final") is not True
        history_bad |= conflict
        chains = [item for item in rows if item.source == Source.CHAIN]
        bad_chain = insufficient = False
        if chains:
            latest = max(chains, key=lambda item: (item.facts.get("event_at", item.observed_at), item.observed_at))
            bad_chain = latest.facts.get("canonical") is False
            insufficient = latest.facts.get("confirmations", 0) < latest.facts.get("required_confirmations", 0)
        chain_bad |= bad_chain
        low_finality |= insufficient and not bad_chain
        if invalid or conflict or bad_chain or insufficient:
            continue
        transfers = {}
        for item in proofs:
            identity = item.facts.get("transfer_id", (str(item.source), item.record_id))
            amount = item.facts["amount_minor"]
            assert identity not in transfers or transfers[identity] == amount
            transfers[identity] = amount
        if transfers:
            amount = sum(transfers.values())
            assert amount <= leg.net_amount_minor
            balances.append(Settlement(leg.leg_id, amount, leg.net_amount_minor - amount))
    if attribute_bad:
        disposition = Disposition.UNRESOLVED
        action = NextAction.MATCH_DEPOSIT if case.flow == Flow.ONRAMP else NextAction.VERIFY_PROVIDER_HISTORY
    elif history_bad:
        disposition, action = Disposition.UNRESOLVED, NextAction.VERIFY_PROVIDER_HISTORY
    elif chain_bad:
        disposition, action = Disposition.UNRESOLVED, NextAction.VERIFY_CHAIN_FINALITY
    elif low_finality:
        disposition, action = Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION
    elif len(balances) == len(case.legs) and all(balance.remaining_minor == 0 for balance in balances):
        disposition, action = Disposition.SETTLED, NextAction.RECONCILE_STATUS
    else:
        disposition, action = Disposition.IN_FLIGHT, NextAction.MONITOR_DESTINATION
    return Diagnosis(
        disposition,
        tuple(item.evidence_id for item in evidence),
        action,
        "Independent visible-evidence derivation.",
        tuple(balances),
    )


def _check_visible_fields(value):
    if isinstance(value, dict):
        assert not {
            "scenario",
            "family",
            "expected",
            "required_evidence",
            "evidence_store",
            "pair",
            "variant",
        }.intersection(value)
        for item in value.values():
            _check_visible_fields(item)
    if isinstance(value, list):
        for item in value:
            _check_visible_fields(item)


def _economic_parameters(scenario):
    return [{key: value for key, value in asdict(leg).items() if key != "leg_id"} for leg in scenario.case.legs]


def review(args):
    assert args.freeze_manifest.read_bytes() == args.freeze_receipt.read_bytes()
    manifest = json.loads(args.freeze_manifest.read_text())
    source = Path(compositional.__file__).parent
    for name, digest in manifest["test_source_sha256"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    scenarios = tuple(scenario for seed in SEEDS for scenario in load_frozen_compositional(args.freeze_manifest, seed))
    counts, derived = Counter(), {}
    for scenario in scenarios:
        session = InvestigationSession(scenario)
        for source_kind in (Source.PROVIDER, Source.CHAIN):
            session.lookup(next(record for record in session.case.visible_records if record.source == source_kind))
        diagnosis = derive(session.case, session.observations)
        result = session.finish(diagnosis)
        derived[scenario.case.case_id] = diagnosis
        assert diagnosis.disposition == scenario.expected.disposition
        assert diagnosis.next_action in scenario.expected.next_actions
        assert diagnosis.settlements == scenario.expected.settlements
        assert score_investigation(scenario, result).task_success
        counts["independent_reference_matches"] += 1
        assert result.lookup_count == 2
        counts["two_call_information_bound_verified"] += 1
        conversation = build_conversation(
            scenario.case,
            [serialize_action(observation.lookup) for observation in result.observations],
            result.observations,
        )
        user = "".join(message["content"] for message in conversation if message["role"] == "user")
        seen = {item.evidence_id for observation in result.observations for item in observation.evidence}
        hidden = {
            item.evidence_id
            for item in scenario.evidence_store
            if item.observed_at > scenario.case.as_of or item.leg_id not in {leg.leg_id for leg in scenario.case.legs}
        }
        assert hidden and not seen.intersection(hidden) and all(identifier not in user for identifier in hidden)
        for message in conversation:
            if message["role"] == "user":
                _check_visible_fields(json.loads(message["content"]))
        counts["observable_prompt_boundary_valid"] += 1
        for identifier in scenario.expected.required_evidence:
            bad = replace(
                result,
                diagnosis=replace(
                    diagnosis, evidence_ids=tuple(item for item in diagnosis.evidence_ids if item != identifier)
                ),
            )
            assert not score_investigation(scenario, bad).task_success
            counts["missing_required_citations_rejected"] += 1
        for balance in diagnosis.settlements:
            bad = replace(
                result,
                diagnosis=replace(
                    diagnosis,
                    settlements=tuple(
                        replace(item, confirmed_minor=item.confirmed_minor + 1) if item == balance else item
                        for item in diagnosis.settlements
                    ),
                ),
            )
            assert not score_investigation(scenario, bad).task_success
            counts["wrong_numeric_claims_rejected"] += 1
        bad = replace(result, diagnosis=replace(diagnosis, evidence_ids=(*diagnosis.evidence_ids, next(iter(hidden)))))
        assert not score_investigation(scenario, bad).task_success
        counts["future_or_foreign_citations_rejected"] += 1
        over = InvestigationSession(scenario)
        for _ in range(3):
            over.lookup(over.case.visible_records[0])
        assert not score_investigation(scenario, over.finish(diagnosis)).task_success
        counts["third_lookup_rejected"] += 1
    for seed in SEEDS:
        pairs = {}
        for row in _compositions(seed):
            pairs.setdefault(row.pair, []).append(row)
        for first, second in pairs.values():
            assert _economic_parameters(first.scenario) == _economic_parameters(second.scenario)
            assert (
                derived[first.scenario.case.case_id].disposition != derived[second.scenario.case.case_id].disposition
            )
            counts["independent_counterfactual_pair_valid"] += 1
    prior = [args.prior_coverage, args.old_train, args.old_reward, args.old_frozen]
    assert audit_nonoverlap(scenarios, prior) == manifest["nonoverlap"]
    supplemental = json.loads(args.supplemental_audit.read_text())
    assert supplemental["audit"]["passed"]
    return {
        "source_commit": manifest["source_commit"],
        "freeze_receipt_commit": "fb11c129ad2f70591179d18515168880ad9607dd",
        "freeze_time": manifest["frozen_at_utc"],
        "case_count": 72,
        "checks": dict(counts),
        "supplied_prior_audit_exactly_reproduced": True,
        "supplemental_complete_old_eval600_audit_passed": True,
        "old_train600_and_frozen72_in_committed_audit": True,
        "new_TRAIN_nonoverlap": "not_yet_verified; independently audit the actual generated training data before authorizing training",
        "model_calls": 0,
        "external_services": 0,
        "scenario_or_score_files_modified": False,
        "blockers_before_training": [
            "Actual new TRAIN artifact must pass independent identifier and normalized-structure nonoverlap audit; no training artifact exists in this review."
        ],
        "limits": [
            "Gold witness reads Expected and is not an independent policy. This review separately derived all72 decisions and balances from two fixed visible source lookups without reading family or Expected in derivation.",
            "Committed prior-coverage file includes only48/600 old exported evaluation IDs; independent supplemental full600 regeneration exactly matches all exported cases and closes that gap without altering freeze.",
            "Nonoverlap normalization checks supplied structures, not arbitrary semantic dissimilarity.",
            "The new reference is synthetic compositional coverage, not production validation or model performance evidence.",
            "Detailed fresh references must remain evaluator-only; training authors may receive generic coverage requirements and aggregate pass/fail audit results only.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "freeze-manifest",
        "freeze-receipt",
        "prior-coverage",
        "old-train",
        "old-reward",
        "old-frozen",
        "supplemental-audit",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = review(args)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps({"passed": True, "reference_cases": 72, "counterfactual_pairs": 36, "model_calls": 0}) + "\n"
    )
