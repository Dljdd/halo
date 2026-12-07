"""Freeze three training-only visible rules traces for the offline browser demonstration."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from competition.ledgerpay.domain import Flow
from competition.ledgerpay.evaluation import score_investigation
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.primitive_curriculum import build_curriculum, teach

ROOT = Path(__file__).resolve().parents[2]


def build_examples():
    scenarios = build_curriculum(seed=62001, count=480)
    examples = []
    for flow, primitive, queries, title in (
        (Flow.ONRAMP, "net_completion", 1, "Deposit received. Status still pending."),
        (Flow.OFFRAMP, "partial_progress", 1, "A payout arrived in part."),
        (Flow.SWAP, "accepted_pending", 2, "Source complete. Destination pending."),
    ):
        for scenario in scenarios:
            if scenario.case.flow != flow or scenario.family != primitive or not scenario.case.initial_evidence:
                continue
            result = teach(InvestigationSession(scenario))
            if result.lookup_count != queries or not any(leg.fee_minor for leg in scenario.case.legs):
                continue
            if flow == Flow.OFFRAMP and result.observations[0].lookup.source != "provider":
                continue
            if not score_investigation(scenario, result).task_success:
                raise ValueError("TRAIN demonstration must pass unchanged canonical rules grading")
            stages = []
            for budget in range(queries + 1):
                snapshot = replace(scenario, case=replace(scenario.case, lookup_budget=budget))
                visible = teach(InvestigationSession(snapshot))
                stages.append(asdict(visible))
            examples.append({"title": title, "family": primitive, "case": asdict(scenario.case), "stages": stages})
            break
        else:
            raise ValueError("No eligible training-only demonstration for " + flow)
    modules = ("primitive_curriculum.py", "domain.py", "investigation.py", "protocol.py", "evaluation.py")
    return {
        "provenance": {
            "purpose": "offline_rules_demonstration_not_trained_model_output",
            "generator": "competition.ledgerpay.primitive_curriculum.build_curriculum",
            "split": "training_only_curriculum",
            "seed": 62001,
            "count": 480,
            "source_commit": "e37c23b80bce7ec17c1d4fa1de0d2e850fc7c474",
            "source_sha256": {
                name: hashlib.sha256((ROOT / "competition/ledgerpay" / name).read_bytes()).hexdigest()
                for name in modules
            },
            "stage_replay": "The public teacher replays each visible prefix under lookup caps 0..2. No expected-answer fields are exported.",
            "model_calls": 0,
            "network_calls": 0,
            "final_evaluation_files_read": False,
            "amounts": "Integer asset minor units; no token precision, FX conversion or currency display assumption.",
        },
        "examples": examples,
    }


if __name__ == "__main__":
    target = Path(__file__).with_name("examples.js")
    target.write_text("window.ledgerPeDemo = " + json.dumps(build_examples(), indent=2, sort_keys=True) + ";\n")
