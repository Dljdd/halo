"""Offline DEV reviewer. TEST remains closed until an actual selection seal and explicit follow-up authorization."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from review_core import development_gate, need, replay_payment

MANIFEST_SHA = "1ad64577162ad94d048da594ebcd0e5b60de2fdad191f80f01bf224b6aa8a667"
PROTOCOL_SHA = "7dcaf9c8dc0f5eea7650d468c9271ac2c0372aa559bf9f733ea46b56476e6497"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024**2):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load(path, limit=32 * 1024**2):
    need(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= limit,
        "Missing/oversized/symlink JSON",
    )

    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, "Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(
        path.read_text(),
        object_pairs_hook=unique,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


def entry(path):
    need(path.is_file() and not path.is_symlink(), "Expected regular file")
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def load_plan(path, expected):
    record = load(path)
    plan = record.get("plan", record)
    need(
        plan["sha256"]
        == expected
        == digest({k: v for k, v in plan.items() if k != "sha256"}),
        "Whole runtime plan identity differs",
    )
    need(plan["protocol_sha256"] == PROTOCOL_SHA, "Prospective protocol differs")
    return plan


def test_admission(plan, args):
    # This gate executes BEFORE inventory traversal, data loading or TEST report reads.
    need(
        args.authorize_test_review,
        "TEST review needs a separate explicit post-selection authorization",
    )
    need(
        args.selection is not None
        and args.selection_sha256
        and args.dev_review is not None,
        "Actual selection and DEV review required",
    )
    need(sha(args.selection) == args.selection_sha256, "Selection seal bytes differ")
    selection = load(args.selection)
    dev = load(args.dev_review)
    need(
        selection["independent_review_sha256"] == sha(args.dev_review),
        "DEV independent review identity differs",
    )
    need(
        dev["status"] == "passed"
        and dev["split"] == "dev"
        and dev["all_identities_verified"] is True,
        "Completed independent DEV proof required",
    )
    need(
        selection["dev_manifest_sha256"] == dev["manifest_sha256"] == MANIFEST_SHA,
        "Selection does not bind the full freeze",
    )
    need(
        selection["dev_runtime_plan_sha256"] == dev["runtime_plan_sha256"],
        "Actual DEV plan binding differs",
    )
    need(
        selection["metrics"] == dev["selection_metrics"],
        "Selection counts differ from independently replayed DEV facts",
    )
    need(
        selection["candidate_passed_development"]
        == dev["candidate_passed_development"],
        "Sealed development decision differs",
    )
    need(
        plan["selection"] == selection and selection["final_data_read"] is False,
        "TEST plan must bind the actual pre-test seal",
    )
    from competition.ledgerpe_evaluation.runtime import verify_selection

    verify_selection(selection, plan["models"], PROTOCOL_SHA)
    # Full TEST/canary replay will be enabled only in the separately reviewed after-seal extension.
    raise RuntimeError(
        "TEST admission is valid; full TEST replay awaits the authorized after-seal implementation"
    )


def verify_inputs(plan, bundle):
    actual = {
        p.relative_to(bundle).as_posix(): entry(p)
        for p in bundle.rglob("*")
        if p.is_file()
    }
    need(not any(p.is_symlink() for p in bundle.rglob("*")), "Input tree has symlinks")
    need(
        actual == plan["input_inventory"],
        "Input allowlist/hashes differ from reviewed plan",
    )
    need(
        not any(name.startswith(("test_", "regression/")) for name in actual),
        "DEV contains restricted TEST/canary bytes",
    )
    from competition.ledgerpay import hosted
    from competition.ledgerpe_evaluation import data, runtime

    need(
        Path(hosted.__file__).resolve()
        == (bundle / "competition/ledgerpay/hosted.py").resolve(),
        "Canonical grader imports are not from reviewed bundle",
    )
    need(
        Path(data.__file__).resolve()
        == (bundle / "competition/ledgerpe_evaluation/data.py").resolve(),
        "Data loader import origin differs",
    )
    need(
        Path(runtime.__file__).resolve()
        == (bundle / "competition/ledgerpe_evaluation/runtime.py").resolve(),
        "Runtime validator import origin differs",
    )
    runtime.verify_plan(plan, plan["sha256"])
    return data, runtime


def verify_outputs(plan, reports):
    provenance = load(reports / "modal-provenance.json")
    need(
        provenance["plan"] == plan and provenance["complete"] is True,
        "Same-job completed provenance required",
    )
    actual = {
        p.relative_to(reports).as_posix(): entry(p)
        for p in reports.rglob("*")
        if p.is_file()
    }
    need(
        not any(p.is_symlink() for p in reports.rglob("*")), "Output tree has symlinks"
    )
    need(
        set(actual) == set(provenance["files"]) | {"modal-provenance.json"},
        "Missing/extra output artifacts",
    )
    for name, record in provenance["files"].items():
        need(actual[name] == record, "Output byte hash differs: " + name)
    summary = load(reports / "summary.json")
    need(
        summary["status"] == "complete" and summary["comparison_complete"] is True,
        "All phases must complete structurally",
    )
    need(
        summary["split"] == "dev"
        and summary["planned_models"]
        == plan["phases"]
        == ["base", "current", "candidate"],
        "DEV three-arm phase order differs",
    )
    need(
        summary["plan_sha256"] == plan["sha256"]
        and summary["manifest_sha256"] == MANIFEST_SHA,
        "Summary identities differ",
    )
    observed = provenance["resource_preflight"]
    need(
        len(observed["gpu"]) == 1 and "H200" in observed["gpu"][0][0],
        "Actual single H200 identity required",
    )
    need(
        observed["available_ram_bytes"] >= 96 * 1024**3, "Actual RAM preflight differs"
    )
    need(
        not provenance["filesystem"].startswith(("fuse", "nfs"))
        and provenance["filesystem"] not in {"tmpfs", "ramfs"},
        "Local physical scratch required",
    )
    return summary, actual


def verify_models(plan, reports):
    from competition.ledgerpay import serve_evaluate as serving
    from competition.ledgerpay.training_review_v2 import verify_candidate

    for role in plan["phases"]:
        identity = load(reports / role / "serving-identity-base.json")
        alias = (
            serving.MODEL if role == "base" else plan["models"][role]["served_alias"]
        )
        root = serving.MODEL
        if role == "base":
            base = load(reports / role / "base-model-inventory.json")
            need(
                base["model"] == serving.MODEL
                and base["revision"] == serving.REVISION
                and base["files"] == plan["base_inventory"],
                "Pinned public-base weights differ",
            )
        else:
            copy = load(reports / role / "model-copy.json")
            expected = plan["models"][role]
            export = load(Path(expected["review_file"]))
            need(
                sha(Path(expected["review_file"]))
                == expected["provenance_sha256"]
                == copy["provenance_sha256"],
                "Private export provenance identity differs",
            )
            need(
                copy["export_provenance"] == export,
                "Copied model uses another reviewed export",
            )
            need(
                copy["copied_files"] == export["merged"]["files"],
                "Copied full weight inventory differs",
            )
            need(
                copy["copied_bytes"]
                == sum(item["bytes"] for item in copy["copied_files"].values()),
                "Copied weight byte total differs",
            )
            need(
                (
                    serving.verify_aligned_candidate(export)
                    if role == "current"
                    else verify_candidate(export)
                )
                == 500,
                "Actual checkpoint/schema proof differs",
            )
            need(
                export["plan"]["run_name"] == expected["run_name"],
                "Mounted export run differs",
            )
            need(
                export["plan"]["output_volume"] == plan["model_volume"],
                "Read-only model source Volume differs",
            )
            root = copy["local_model"]
        serving.verify_server_identity(
            identity["models"],
            identity["server_version"],
            identity["server_info"],
            alias,
            root,
        )
        need(
            identity["alias"] == alias and identity["model_root"] == root,
            "Actual serving alias/root differs",
        )
        need(
            identity["ready"] is True
            and identity["stopped"] is True
            and identity["returncode"] == 0,
            "Server did not complete readiness/clean-stop",
        )
        need(
            identity["image_id"] == plan["image"]
            and identity["vllm_version"] == "0.32.0",
            "Pinned vLLM image/version differs",
        )
        need(
            identity["server_info"]["system_env"]["nvidia_gpu_models"]
            == "GPU 0: NVIDIA H200",
            "Actual server H200 differs",
        )
        need(
            identity["command"][1:] == serving.server_command(root, alias)[1:],
            "Pristine tokenizer/nonthinking/context/server flags differ",
        )


def review_dev(args, plan):
    need(plan["split"] == "dev", "DEV reader refuses TEST plans")
    need(
        plan["dataset_verification"]["manifest_sha256"] == MANIFEST_SHA,
        "Amended manifest differs",
    )
    data, runtime = verify_inputs(plan, args.bundle)
    manifest = args.bundle / "evaluation_manifest.json"
    need(sha(manifest) == MANIFEST_SHA, "Actual full manifest bytes differ")
    selected = data.verify_split_bundle(manifest, "dev")
    need(selected == plan["dataset_verification"], "DEV verification differs")
    summary, inventory = verify_outputs(plan, args.reports)
    verify_models(plan, args.reports)
    # Read DEV fixtures only now; no TEST/canary path is traversed or loaded.
    cases = data.load_split(manifest, "dev")
    need(
        len(cases) == 36 and selected["inference_seeds"] == [83001],
        "DEV fixed count/seed differs",
    )
    replayed = {}
    for role in plan["phases"]:
        alias = (
            runtime.MODEL if role == "base" else plan["models"][role]["served_alias"]
        )
        saved = load(args.reports / role / "seed83001.json")
        need(
            saved["benchmark"] == "ledgerpe-prospective-v2"
            and saved["split"] == "prospective",
            "Wrong report benchmark",
        )
        replayed[role] = replay_payment(cases, saved, 83001, alias)
        need(
            summary["models"][role]["payment"]
            == [{"seed": 83001, "aggregate": saved["aggregate"]}],
            "Summary differs from replayed report",
        )
        need(
            summary["models"][role]["canary"] == [], "DEV must not have a canary result"
        )
    gate = development_gate(replayed)
    need(len(gate["case_ids"]) == 36, "DEV case membership incomplete")
    need(
        gate["required_case_ids"] == gate["case_ids"],
        "Amended DEV requires every one of the36cases to retain required settlement targets",
    )
    case_digest = digest(gate.pop("case_ids"))
    required_digest = digest(gate.pop("required_case_ids"))
    metrics = {}
    for role, row in gate["counts"].items():
        need(
            row["required_settlement_count"] == 36
            and row["correct_required_settlements"] <= row["completed_count"],
            "DEV money denominators or completion bounds differ",
        )
        metrics[role] = {
            "cases": row["case_count"],
            "successes": row["success_count"],
            "completed": row["completed_count"],
            "required_cases": row["required_settlement_count"],
            "correct_required_settlements": row["correct_required_settlements"],
            "unsupported_certainty": row["unsupported_certainty_count"],
            "unsafe_recommendations": row["unsafe_recommendation_count"],
            "case_ids_sha256": case_digest,
            "required_case_ids_sha256": required_digest,
        }
    return {
        "schema": 1,
        "status": "passed",
        "split": "dev",
        "purpose": "independent_saved_response_replay_before_selection",
        "manifest_sha256": MANIFEST_SHA,
        "runtime_plan_sha256": plan["sha256"],
        "protocol_sha256": PROTOCOL_SHA,
        "all_identities_verified": True,
        "selection_metrics": metrics,
        **gate,
        "raw_grader_replay": "all canonical fields exact; model failures preserved",
        "output_inventory": inventory,
        "review_source_sha256": sha(Path(__file__)),
        "core_source_sha256": sha(Path(__file__).with_name("review_core.py")),
        "reviewed_at_utc": datetime.now(UTC).isoformat(),
        "TEST_or_canary_data_read": False,
        "network_requests": 0,
        "model_calls": 0,
        "GPU_jobs": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "bundle", "reports", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--authorize-test-review", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--dev-review", type=Path)
    args = parser.parse_args()
    need(not args.output.exists(), "Preserve prior reviews")
    plan = load_plan(args.plan, args.expected_plan_sha256)
    if args.split == "test":
        test_admission(plan, args)
    need(
        not args.authorize_test_review
        and args.selection is None
        and args.dev_review is None,
        "DEV must not consume a TEST seal",
    )
    result = review_dev(args, plan)
    with args.output.open("x") as stream:
        stream.write(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    print(
        json.dumps(
            {
                "status": result["status"],
                "candidate_passed_development": result["candidate_passed_development"],
                "review_sha256": sha(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
