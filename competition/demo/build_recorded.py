"""Build an offline, independently reviewed DEV replay; never call a model."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from competition.demo.replay_core import need, replay_payment
from competition.ledgerpay.domain import Diagnosis
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import parse_action
from competition.ledgerpe_evaluation.data import load_split, verify_split_bundle

ROLES = ("base", "current", "candidate")
CRITERION = "first DEV case in each flow in sealed manifest order; all three roles, including failures"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    need(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 16 * 1024**2,
        "Bounded regular JSON required",
    )
    raw = path.read_bytes()

    def unique(pairs):
        value = {}
        for key, item in pairs:
            need(key not in value, "Duplicate JSON key")
            value[key] = item
        return value

    return json.loads(raw, object_pairs_hook=unique, parse_constant=lambda _: need(False, "Nonfinite JSON")), {
        "bytes": len(raw),
        "sha256": sha(raw),
    }


def case_steps(scenario, report):
    """Rebuild actual session observations; leave every raw model response intact."""
    session = InvestigationSession(scenario)
    row = next(item for item in report["cases"] if item["case_id"] == scenario.case.case_id)
    traces = [item for item in report["request_traces"] if item["case_id"] == scenario.case.case_id]
    need([item["request_index"] for item in traces] == row["request_indices"], "Case request membership differs")
    result = []
    terminal = False
    for trace in traces:
        need(not terminal, "Request followed a terminal action")
        stage = {"request": trace, "observations": [], "diagnosis": None, "failure": None}
        if trace["error_type"] is not None:
            stage["failure"] = {"kind": trace["error_type"], "category": "transport_or_response_error"}
            terminal = True
        else:
            try:
                action = parse_action(trace["response"])
            except ValueError:
                stage["failure"] = {"kind": "protocol_error", "category": "malformed_action"}
                terminal = True
            else:
                if isinstance(action, Diagnosis):
                    stage["diagnosis"] = asdict(action)
                    # Lossless decimal display, including model integers beyond JS's safe range.
                    # The exact typed JSON remains in request.response, never rewritten.
                    for balance in stage["diagnosis"]["settlements"]:
                        for key in ("confirmed_minor", "remaining_minor"):
                            balance[key] = str(balance[key])
                    session.finish(action)
                    terminal = True
                else:
                    stage["observations"] = [asdict(session.lookup(action))]
        stage["lookups_used"] = session.lookup_count
        stage["budget_violations"] = session.budget_violations
        result.append(stage)
    if result and not row["completed"]:
        result[-1]["failure"] = row["failure"]  # Includes exhausted turn budgets; never invent a finish.
    return {"audit": row, "steps": result}


def assemble(scenarios, reports, provenance):
    selected = []
    for flow in ("onramp", "offramp", "swap"):
        scenario = next((item for item in scenarios if item.case.flow == flow), None)
        need(scenario is not None, "Each DEV flow must be present")
        selected.append(
            {
                "case": asdict(scenario.case),
                "roles": {role: case_steps(scenario, reports[role]) for role in ROLES},
            }
        )
    return {
        "schema": 1,
        "kind": "reviewed_recorded_development_run",
        "verified": True,
        "criterion": CRITERION,
        "roles": list(ROLES),
        "provenance": provenance,
        "examples": selected,
    }


def build(manifest, reports_root, review_path, expected_review_sha256, plan_path):
    review, review_pin = read(review_path)
    need(review_pin["sha256"] == expected_review_sha256, "Explicit independent review pin differs")
    need(
        review["status"] == "passed" and review["split"] == "dev" and review["all_identities_verified"] is True,
        "Completed independent DEV identity review required",
    )
    manifest_value, manifest_pin = read(manifest)
    need(manifest_pin["sha256"] == review["manifest_sha256"], "DEV manifest differs from review")
    verification = verify_split_bundle(manifest, "dev")  # Never traverses TEST or canary payloads.
    need(verification["case_count"] == 36 and verification["inference_seeds"] == [83001], "DEV count/seed differs")
    plan_record, plan_pin = read(plan_path)
    plan = plan_record.get("plan", plan_record)
    canonical_plan = json.dumps(
        {k: v for k, v in plan.items() if k != "sha256"}, sort_keys=True, separators=(",", ":")
    ).encode()
    need(plan["sha256"] == review["runtime_plan_sha256"] == sha(canonical_plan), "Reviewed runtime plan differs")
    need(plan["split"] == "dev" and plan["phases"] == list(ROLES), "Three-arm DEV plan required")
    scenarios = load_split(manifest, "dev")
    reports, sources = {}, {}
    for role in ROLES:
        report_name = f"{role}/seed83001.json"
        report, report_pin = read(reports_root / report_name)
        need(report_pin == review["output_inventory"][report_name], "Reviewed report bytes differ")
        identity_name = f"{role}/serving-identity-base.json"
        _, identity_pin = read(reports_root / identity_name)
        need(identity_pin == review["output_inventory"][identity_name], "Reviewed serving identity bytes differ")
        sources[role] = {"report": report_pin, "serving_identity": identity_pin, "served_alias": report["model"]}
        if role == "base":
            base_name = "base/base-model-inventory.json"
            base, base_pin = read(reports_root / base_name)
            need(base_pin == review["output_inventory"][base_name], "Reviewed base weight inventory differs")
            sources[role].update(base_weight_inventory=base_pin, model=base["model"], revision=base["revision"])
        else:
            copy_name = f"{role}/model-copy.json"
            copied, copied_pin = read(reports_root / copy_name)
            need(copied_pin == review["output_inventory"][copy_name], "Reviewed weight-copy bytes differ")
            sources[role].update(
                model_copy=copied_pin,
                export_provenance_sha256=copied["provenance_sha256"],
                merged_weight_inventory_sha256=sha(
                    json.dumps(copied["copied_files"], sort_keys=True, separators=(",", ":")).encode()
                ),
            )
        need(
            report["benchmark"] == "ledgerpe-prospective-v2" and report["split"] == "prospective", "Wrong report phase"
        )
        reports[role] = replay_payment(scenarios, report, 83001, report["model"])
    return assemble(
        scenarios,
        reports,
        {
            "scope": "Recorded development run; not live model, production integration or independent test",
            "seed": 83001,
            "dev_manifest_sha256": review["manifest_sha256"],
            "independent_review": review_pin,
            "runtime_plan_sha256": plan["sha256"],
            "runtime_plan_file": plan_pin,
            "runtime_source_sha256": manifest_value["runtime_source_sha256"],
            "sources": sources,
            "new_model_calls": 0,
            "test_or_canary_payloads_read": False,
            "replay_builder_source_sha256": {
                name: sha(Path(__file__).with_name(name).read_bytes())
                for name in ("build_recorded.py", "replay_core.py")
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation-manifest", "reports", "independent-review", "plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--review-sha256", required=True)
    args = parser.parse_args()
    value = build(args.evaluation_manifest, args.reports, args.independent_review, args.review_sha256, args.plan)
    # External JS data only; escaping '<' also makes accidental inline embedding inert.
    payload = (
        "window.ledgerPeRecorded = "
        + json.dumps(value, sort_keys=True, indent=2, allow_nan=False).replace("<", "\\u003c")
        + ";\n"
    )
    with args.output.open("x") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
