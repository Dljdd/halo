"""After-seal offline confirmation replay; fixed base/current phases, no new model selection."""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import paired_uncertainty
import review
from review_core import ORDINARY, TRANSPORT, counts, need, replay_payment
from competition.ledgerpay.policy import ChatPolicy, PolicyFailure

SEAL_SHA = "d8582236a53fd45133198c811246f667c02dd8a55ec3b3072b7bcd822ea82034"
DEV_SHA = "808e138a0ab6b42b11ad2be723f68a296ecb96b10362fd2549c1d784e2505f9c"
DEV_SOURCE_SHA = "4d06276fed949b98551a780b60831545780668179ff9ce78ea90531e66e749e1"
CORE_SHA = "e292098e156331d784cd0030574e8fd451fb28c8dedc0725d4ae245fe6a0dd30"
STATS_SHA = "1fbae5775825f2383dcca7d69301023323648178814e6c43703597303dbe80fd"
CURRENT_EXPORT_SHA = "225f223116f35e66620451e1dbf28897d0b5b4af6b024890c537d25c0b8e5b17"
ORIGINAL_SELECTION_SHA = (
    "2f9f0e28082f0a6ae6ce216c72f4ba36876ba78115a366b7d56c7b23d992d303"
)
ORIGINAL_RULE_SHA = "cdbe4c5e46b2b6cfe582fac51e54adf5bb1577bca05e5006b40f54cfb30f6d6a"
UNCERTAINTY_PLAN_SHA = (
    "50ec1dd894042f3741fea357bb9f818d5781928acc68a521fad16292779c92fd"
)
SEEDS = (84001, 84002, 84003)


def admit(
    selection_path,
    dev_review_path,
    dev_plan_path,
    original_selection,
    original_rule,
    authorized,
):
    """All checks happen before reading TEST data, canary, reports or their inventories."""
    need(authorized, "Separate after-seal review authorization required")
    need(
        review.sha(selection_path) == SEAL_SHA
        and review.sha(dev_review_path) == DEV_SHA,
        "Actual seal or independent DEV review differs",
    )
    need(
        review.sha(Path(review.__file__)) == DEV_SOURCE_SHA,
        "Preserve independently executed DEV reviewer",
    )
    need(
        review.sha(Path(__file__).with_name("review_core.py")) == CORE_SHA,
        "Canonical replay core changed",
    )
    need(
        review.sha(Path(paired_uncertainty.__file__)) == STATS_SHA,
        "Frozen uncertainty implementation changed",
    )
    selection = review.load(selection_path)
    dev = review.load(dev_review_path)
    dev_plan = review.load_plan(dev_plan_path, selection["dev_runtime_plan_sha256"])
    need(
        selection["metrics"] == dev["selection_metrics"]
        and selection["independent_review_sha256"] == DEV_SHA,
        "Seal differs from actual independent DEV facts",
    )
    need(
        dev["status"] == "passed"
        and dev["all_identities_verified"] is True
        and dev["TEST_or_canary_data_read"] is False,
        "DEV review did not precede TEST access",
    )
    need(
        selection["dev_manifest_sha256"]
        == dev["manifest_sha256"]
        == review.MANIFEST_SHA,
        "Full study freeze differs",
    )
    need(
        selection["final_data_read"] is False
        and selection["candidate_passed_development"] is False,
        "Failed-development candidate must remain excluded",
    )
    from competition.ledgerpe_evaluation.runtime import verify_selection

    need(
        verify_selection(selection, dev_plan["models"], review.PROTOCOL_SHA) is False,
        "Independent runtime selection validation disagrees",
    )
    need(
        selection["current_export_provenance_sha256"] == CURRENT_EXPORT_SHA,
        "Original public current model changed",
    )
    need(
        review.sha(original_selection) == ORIGINAL_SELECTION_SHA
        and review.sha(original_rule) == ORIGINAL_RULE_SHA,
        "Original independently selected public model decision changed",
    )
    old = review.load(original_selection)
    need(
        old["status"] == "selected"
        and old["selected_candidate"] == "ledgerpay-gemma-mixed-500"
        and old["candidates"]["ledgerpay-gemma-mixed-500"]["eligible"] is True,
        "Current model was not the independently selected original candidate",
    )
    return selection


class CanaryReplay(ChatPolicy):
    def __init__(self, report, alias, seed):
        super().__init__(
            "http://127.0.0.1:19001/v1",
            alias,
            seed=seed,
            request_limit=24,
            max_output_tokens=8,
        )
        need(
            report["model"] == alias
            and report["seed"] == seed
            and report["case_count"] == 24,
            "Canary arm/seed/denominator differs",
        )
        need(len(report["request_traces"]) == 24, "Canary trace denominator incomplete")
        self.pending = list(report["request_traces"])

    def complete(self, messages, *, case_id=None, seed=None, temperature=None):
        need(
            seed is None and temperature is None and isinstance(case_id, str),
            "Unexpected canary parameters",
        )
        need(bool(self.pending), "Missing raw canary trace")
        trace = self.pending.pop(0)
        need(
            trace["request_index"] == len(self._request_traces) + 1
            and trace["case_id"] == case_id,
            "Canary request membership differs",
        )
        need(
            trace["messages"] == messages and trace["requested_model"] == self.model,
            "Canary prompt or model changed",
        )
        need(
            trace["request_parameters"] == self.parameters
            and trace["endpoint"] == self.endpoint
            and trace["protocol_version"] == 2,
            "Canary generation/endpoint contract differs",
        )
        need(
            set(trace["usage"])
            == {"prompt_tokens", "completion_tokens", "total_tokens", "cost_usd"},
            "Canary usage fields differ",
        )
        for name, value in trace["usage"].items():
            need(
                value is None
                or (
                    type(value) in (int, float)
                    and math.isfinite(value)
                    and value >= 0
                    and (name == "cost_usd" or type(value) is int)
                ),
                "Invalid canary usage scalar",
            )
        self._request_traces.append(trace)
        error = trace["error_type"]
        if error is None:
            need(
                trace["returned_model"] == self.model
                and isinstance(trace["response"], str),
                "Canary return identity/content differs",
            )
            return trace["response"]
        if error in TRANSPORT:
            raise PolicyFailure("transport_error")
        if error == "PolicyFailure":
            raise PolicyFailure("response_error")
        need(error in ORDINARY, "Unreviewed canary failure class")
        parent = (
            OSError
            if error not in {"ValueError", "JSONDecodeError", "UnicodeDecodeError"}
            else ValueError
        )
        raise type(error, (parent,), {})("Offline replay of recorded canary failure")


def replay_canary(questions, report, alias, seed):
    from competition.ledgerpay import serve_evaluate as serving

    policy = CanaryReplay(report, alias, seed)
    with patch.object(serving, "ChatPolicy", lambda *args, **kwargs: policy):
        actual = json.loads(
            json.dumps(
                serving.evaluate_regression(questions, alias, seed, verify_alias=False)
            )
        )
    need(
        not policy.pending and actual == report,
        "Canary raw response/exact-letter grader replay differs",
    )
    return actual


def load_test_inputs(bundle, plan):
    actual = {
        path.relative_to(bundle).as_posix(): review.entry(path)
        for path in bundle.rglob("*")
        if path.is_file()
    }
    need(not any(path.is_symlink() for path in bundle.rglob("*")), "Linked TEST input")
    need(
        actual == plan["input_inventory"],
        "TEST source/data inventory differs from reviewed plan",
    )
    from competition.ledgerpay import hosted
    from competition.ledgerpe_evaluation import data, runtime

    need(
        Path(hosted.__file__).resolve()
        == (bundle / "competition/ledgerpay/hosted.py").resolve(),
        "Use exact reviewed canonical runtime",
    )
    for module, name in ((data, "data.py"), (runtime, "runtime.py")):
        need(
            Path(module.__file__).resolve()
            == (bundle / "competition/ledgerpe_evaluation" / name).resolve(),
            "Use exact reviewed prospective runtime",
        )
    runtime.verify_plan(plan, plan["sha256"])
    need(
        plan["split"] == "test" and plan["phases"] == ["base", "current"],
        "Only prescribed base/current confirmation is permitted",
    )
    need(
        plan["models"]["current"]["provenance_sha256"] == CURRENT_EXPORT_SHA,
        "Current comparator weight provenance changed",
    )
    manifest = bundle / "evaluation_manifest.json"
    need(review.sha(manifest) == review.MANIFEST_SHA, "Amended full manifest differs")
    selected = data.verify_split_bundle(manifest, "test")
    need(selected == plan["dataset_verification"], "TEST verifier differs from plan")
    cases = data.load_split(manifest, "test")
    questions = data.load_canary(manifest)
    need(
        len(cases) == 72
        and len(questions) == 24
        and selected["inference_seeds"] == list(SEEDS),
        "Frozen TEST/canary count or seed differs",
    )
    pair_record = review.load(bundle / "test_pairs.json")
    need(
        pair_record["schema"] == 1 and len(pair_record["pairs"]) == 36,
        "Frozen counterfactual pair count differs",
    )
    need(
        len({row["group_id"] for row in pair_record["pairs"]}) == 36,
        "Pair group identities repeated",
    )
    pairs = [row["case_ids"] for row in pair_record["pairs"]]
    need(all(len(pair) == 2 for pair in pairs), "Both counterfactual variants required")
    flat = [case_id for pair in pairs for case_id in pair]
    need(
        len(flat) == len(set(flat)) == 72
        and set(flat) == {row.case.case_id for row in cases},
        "Pair clusters do not partition all72cases",
    )
    return cases, questions, pairs


def verify_test_outputs(plan, reports):
    provenance = review.load(reports / "modal-provenance.json")
    need(
        provenance["plan"] == plan and provenance["complete"] is True,
        "Completed same-job TEST provenance differs",
    )
    actual = {
        path.relative_to(reports).as_posix(): review.entry(path)
        for path in reports.rglob("*")
        if path.is_file()
    }
    need(
        not any(path.is_symlink() for path in reports.rglob("*")), "Linked TEST output"
    )
    expected = {
        "summary.json",
        "modal-provenance.json",
        "base/base-model-inventory.json",
        "current/model-copy.json",
    }
    for role in ("base", "current"):
        expected.update(
            {f"{role}/serving-identity-base.json", f"{role}/server-base.log"}
        )
        expected.update(f"{role}/seed{seed}.json" for seed in SEEDS)
        expected.update(f"{role}/canary-seed{seed}.json" for seed in SEEDS)
    need(
        set(actual) == expected == set(provenance["files"]) | {"modal-provenance.json"},
        "Incomplete or unexpected TEST output roster",
    )
    for name, pin in provenance["files"].items():
        need(actual[name] == pin, "TEST output file byte hash differs")
    summary = review.load(reports / "summary.json")
    need(
        summary["status"] == "complete"
        and summary["comparison_complete"] is True
        and summary["split"] == "test",
        "Incomplete confirmation run",
    )
    need(
        summary["planned_models"] == plan["phases"] == ["base", "current"],
        "Candidate must not enter confirmation after failed DEV",
    )
    need(
        summary["plan_sha256"] == plan["sha256"]
        and summary["manifest_sha256"] == review.MANIFEST_SHA,
        "Summary plan/freeze differs",
    )
    need(
        summary["case_count_per_model"] == 216
        and summary["unique_case_count"] == 72
        and summary["seeds"] == list(SEEDS),
        "Repeated episode denominator differs",
    )
    observed = provenance["resource_preflight"]
    need(
        len(observed["gpu"]) == 1
        and "H200" in observed["gpu"][0][0]
        and observed["available_ram_bytes"] >= 96 * 1024**3,
        "Actual single H200/RAM preflight differs",
    )
    need(
        not provenance["filesystem"].startswith(("fuse", "nfs"))
        and provenance["filesystem"] not in {"tmpfs", "ramfs"},
        "Physical local scratch required",
    )
    review.verify_models(plan, reports)
    return summary, actual


def review_confirmation(args):
    selection = admit(
        args.selection,
        args.dev_review,
        args.dev_plan,
        args.original_selection,
        args.original_rule,
        args.authorize_test_review,
    )
    plan = review.load_plan(args.plan, args.expected_plan_sha256)
    need(
        plan["selection"] == selection and plan["split"] == "test",
        "TEST plan differs from actual seal",
    )
    cases, questions, pairs = load_test_inputs(args.bundle, plan)
    summary, inventory = verify_test_outputs(plan, args.reports)
    reports = {}
    canaries = {}
    payment_points = {}
    canary_points = {}
    normalized_canary = {}
    for role in ("base", "current"):
        alias = (
            plan["model"] if role == "base" else plan["models"][role]["served_alias"]
        )
        reports[role] = {}
        canaries[role] = {}
        normalized_canary[role] = {}
        payment_points[role] = []
        canary_points[role] = []
        for seed in SEEDS:
            saved = review.load(args.reports / role / f"seed{seed}.json")
            need(
                saved["benchmark"] == "ledgerpe-prospective-v2"
                and saved["split"] == "prospective",
                "Wrong payment phase",
            )
            reports[role][seed] = replay_payment(cases, saved, seed, alias)
            payment_points[role].append({"seed": seed, **counts(reports[role][seed])})
            canaries[role][seed] = replay_canary(
                questions,
                review.load(args.reports / role / f"canary-seed{seed}.json"),
                alias,
                seed,
            )
            rows = canaries[role][seed]["cases"]
            normalized_canary[role][seed] = [
                {
                    "id": row["id"],
                    "correct": row["correct"],
                    "invalid_letter": not row["valid_letter"],
                }
                for row in rows
            ]
            canary_points[role].append(
                {
                    "seed": seed,
                    "unique_questions": 24,
                    "episodes": 24,
                    "correct": sum(row["correct"] for row in rows),
                    "invalid_letter": sum(
                        row["failure"] == "invalid_letter" for row in rows
                    ),
                    "invalid_or_absent_letter": sum(
                        not row["valid_letter"] for row in rows
                    ),
                    "failures": canaries[role][seed]["failure_count"],
                }
            )
        expected_payment = [
            {"seed": seed, "aggregate": reports[role][seed]["aggregate"]}
            for seed in SEEDS
        ]
        expected_canary = [
            {
                "seed": seed,
                "correct": canaries[role][seed]["correct_count"],
                "failures": canaries[role][seed]["failure_count"],
            }
            for seed in SEEDS
        ]
        need(
            summary["models"][role]
            == {"payment": expected_payment, "canary": expected_canary},
            "Summary differs from canonically replayed phase points",
        )
    need(
        review.sha(args.uncertainty_plan) == UNCERTAINTY_PLAN_SHA,
        "Prospective uncertainty plan bytes changed",
    )
    uncertainty = review.load(args.uncertainty_plan)
    need(
        uncertainty["model_outcomes_seen"] is False
        and uncertainty["selection_role"].startswith("None;"),
        "Uncertainty is descriptive and prospective",
    )
    need(
        uncertainty["confidence_interval"]
        == "paired percentile bootstrap95%,10000resamples,seed85001",
        "Frozen uncertainty method differs",
    )
    need(
        paired_uncertainty.RESAMPLES == 10000
        and paired_uncertainty.BOOTSTRAP_SEED == 85001,
        "Statistical constants changed",
    )
    totals = {
        role: {
            key: sum(point[key] for point in payment_points[role])
            for key in payment_points[role][0]
            if key != "seed"
        }
        for role in ("base", "current")
    }
    return {
        "schema": 1,
        "status": "passed",
        "split": "test",
        "purpose": "after_seal_two_arm_independent_confirmation_review",
        "manifest_sha256": review.MANIFEST_SHA,
        "runtime_plan_sha256": plan["sha256"],
        "protocol_sha256": review.PROTOCOL_SHA,
        "selection_sha256": SEAL_SHA,
        "dev_review_sha256": DEV_SHA,
        "candidate_passed_development": False,
        "candidate_confirmation_evaluated": False,
        "candidate_search_or_reselection": False,
        "original_public_model_selection_sha256": ORIGINAL_SELECTION_SHA,
        "original_current_export_provenance_sha256": CURRENT_EXPORT_SHA,
        "all_identities_verified": True,
        "payment_points": payment_points,
        "payment_totals": totals,
        "canary_points": canary_points,
        "paired_payment_uncertainty": paired_uncertainty.payment_intervals(
            reports, pairs
        ),
        "paired_canary_uncertainty": paired_uncertainty.canary_intervals(
            normalized_canary
        ),
        "canary_interval_invalid_metric_scope": "invalid_letter field counts invalid OR absent answers; raw exact invalid and failure counts retained separately",
        "uncertainty_plan_sha256": review.sha(args.uncertainty_plan),
        "uncertainty_source_sha256": STATS_SHA,
        "payment_statistical_units": {
            "unique_cases": 72,
            "pair_clusters": 36,
            "seeds": 3,
            "case_evaluations_per_arm": 216,
        },
        "canary_statistical_units": {
            "unique_questions": 24,
            "question_clusters": 24,
            "seeds": 3,
            "episodes_per_arm": 72,
        },
        "limitations": [
            "Intervals are descriptive, not selection or broad nonregression evidence.",
            "Confirmation does not search or replace the failed new study candidate.",
            "The original public model retains its independently selected identity and historical results.",
        ],
        "raw_grader_replay": "all payment canonical fields and all exact-letter canary fields match",
        "output_inventory": inventory,
        "review_source_sha256": review.sha(Path(__file__)),
        "core_source_sha256": CORE_SHA,
        "reviewed_at_utc": datetime.now(UTC).isoformat(),
        "model_calls": 0,
        "network_requests": 0,
        "GPU_jobs": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "plan",
        "bundle",
        "reports",
        "selection",
        "dev-review",
        "dev-plan",
        "original-selection",
        "original-rule",
        "uncertainty-plan",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--authorize-test-review", action="store_true")
    args = parser.parse_args()
    need(not args.output.exists(), "Preserve prior reviews")
    result = review_confirmation(args)
    with args.output.open("x") as stream:
        stream.write(
            json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    print(
        json.dumps(
            {
                "status": result["status"],
                "candidate_confirmation_evaluated": False,
                "review_sha256": review.sha(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
