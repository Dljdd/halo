"""Synthetic recorded replay checks. No saved model outcomes or held-out fixtures."""

import json
import tempfile
import unittest
from collections import deque
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from competition.demo.build_recorded import assemble, build, case_steps, sha
from competition.demo.replay_core import ReviewError, replay_payment
from competition.ledgerpay.domain import Case, Disposition, Evidence, Expected, Flow, Leg, Lookup, Scenario, Source
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.policy import ChatPolicy


def scenarios():
    return tuple(
        Scenario(
            "synthetic_unit_fixture",
            Case(
                f"synthetic-{flow}",
                flow,
                100,
                "synthetic-order",
                (Leg("leg<unsafe>", "deposit", 110, "TEST", "fictional", 10),),
                (Evidence("observed<id>", Source.INTERNAL, "internal", "leg<unsafe>", 80, {"state": "pending"}),),
                (Lookup(Source.PROVIDER, "record"), Lookup(Source.INTERNAL, "internal")),
                2,
            ),
            (),
            Expected(Disposition.UNRESOLVED, frozenset(), frozenset()),
        )
        for flow in (Flow.ONRAMP, Flow.OFFRAMP, Flow.SWAP)
    )


def finish(**changes):
    value = {
        "action": "finish",
        "disposition": "unresolved",
        "next_action": "escalate",
        "evidence_ids": [],
        "rationale": "Synthetic unit fixture",
        "settlements": [],
    }
    value.update(changes)
    return json.dumps(value)


class SyntheticPolicy(ChatPolicy):
    def __init__(self, responses, case_count=3):
        super().__init__("http://127.0.0.1:19001/v1", "synthetic-only", seed=83001, request_limit=3 * case_count)
        self.responses = deque(responses)

    def complete(self, messages):
        response = self.responses.popleft()
        failed = response is None
        self._request_traces.append(
            {
                "request_index": len(self._request_traces) + 1,
                "case_id": self._case_id,
                "requested_model": self.model,
                "returned_model": None if failed else self.model,
                "protocol_version": 2,
                "endpoint": self.endpoint,
                "request_parameters": self.parameters,
                "messages": messages,
                "response": response,
                "usage": {key: None for key in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd")},
                "error_type": "URLError" if failed else None,
                "elapsed_seconds": 0,
            }
        )
        if failed:
            raise type("URLError", (OSError,), {})("Synthetic transport failure")
        return response


def fixture():
    cases = scenarios()
    malicious = '<img src=x onerror="window.injected=true">'
    response = finish(
        evidence_ids=[malicious, "observed<id>"],
        rationale=malicious,
        settlements=[
            {"leg_id": "leg<unsafe>", "confirmed_minor": 1234567890123456789, "remaining_minor": 999},
            {"leg_id": "unknown<img>", "confirmed_minor": 7, "remaining_minor": 8},
        ],
    )
    report = json.loads(json.dumps(evaluate_model(cases, SyntheticPolicy([response, "{broken JSON", None]))))
    report.update(seed=83001, benchmark="ledgerpe-prospective-v2", split="prospective")
    result = assemble(
        cases,
        {role: report for role in ("base", "current", "candidate")},
        {
            "seed": 83001,
            "synthetic_unit_fixture": True,
            "sources": {role: {"served_alias": "synthetic-only"} for role in ("base", "current", "candidate")},
        },
    )
    return cases, report, result


class RecordedReplayTests(unittest.TestCase):
    def test_full_builder_with_synthetic_reviewed_three_arm_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_cases = scenarios()
            cases = tuple(
                replace(seed_cases[index % 3], case=replace(seed_cases[index % 3].case, case_id=f"synthetic-{index}"))
                for index in range(36)
            )
            report = json.loads(json.dumps(evaluate_model(cases, SyntheticPolicy([finish()] * 36, case_count=36))))
            report.update(seed=83001, benchmark="ledgerpe-prospective-v2", split="prospective")
            inventory = {}

            def write(name, value):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
                inventory[name] = {"bytes": path.stat().st_size, "sha256": sha(path.read_bytes())}
                return path

            manifest = write("manifest.json", {"runtime_source_sha256": {}})
            plan_value = {"split": "dev", "phases": ["base", "current", "candidate"]}
            plan_value["sha256"] = sha(json.dumps(plan_value, sort_keys=True, separators=(",", ":")).encode())
            plan = write("plan.json", plan_value)
            for role in ("base", "current", "candidate"):
                write(f"{role}/seed83001.json", report)
                write(f"{role}/serving-identity-base.json", {})
                if role == "base":
                    write("base/base-model-inventory.json", {"model": "synthetic", "revision": "unit-test"})
                else:
                    write(f"{role}/model-copy.json", {"provenance_sha256": "f" * 64, "copied_files": {}})
            review = write(
                "review.json",
                {
                    "status": "passed",
                    "split": "dev",
                    "all_identities_verified": True,
                    "manifest_sha256": sha(manifest.read_bytes()),
                    "runtime_plan_sha256": plan_value["sha256"],
                    "output_inventory": dict(inventory),
                },
            )
            with (
                patch(
                    "competition.demo.build_recorded.verify_split_bundle",
                    return_value={"case_count": 36, "inference_seeds": [83001]},
                ),
                patch("competition.demo.build_recorded.load_split", return_value=cases),
                patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network forbidden")),
            ):
                value = build(manifest, root, review, sha(review.read_bytes()), plan)
            self.assertEqual(
                [row["case"]["case_id"] for row in value["examples"]], ["synthetic-0", "synthetic-1", "synthetic-2"]
            )
            self.assertEqual(value["provenance"]["sources"]["candidate"]["export_provenance_sha256"], "f" * 64)
            self.assertEqual(value["provenance"]["sources"]["base"]["revision"], "unit-test")

    def test_build_requires_explicit_completed_review_before_loading_dev(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            review = root / "review.json"
            review.write_text(json.dumps({"status": "failed", "split": "dev", "all_identities_verified": True}))
            for pin in ("0" * 64, sha(review.read_bytes())):
                with patch("competition.demo.build_recorded.load_split") as load, self.assertRaises(ReviewError):
                    build(root / "manifest", root, review, pin, root / "plan")
                load.assert_not_called()

    def test_build_checks_report_pin_before_using_its_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text('{"runtime_source_sha256":{}}')
            plan_value = {"split": "dev", "phases": ["base", "current", "candidate"]}
            plan_value["sha256"] = sha(json.dumps(plan_value, sort_keys=True, separators=(",", ":")).encode())
            plan = root / "plan.json"
            plan.write_text(json.dumps(plan_value))
            review = root / "review.json"
            review.write_text(
                json.dumps(
                    {
                        "status": "passed",
                        "split": "dev",
                        "all_identities_verified": True,
                        "manifest_sha256": sha(manifest.read_bytes()),
                        "runtime_plan_sha256": plan_value["sha256"],
                        "output_inventory": {"base/seed83001.json": {"bytes": 2, "sha256": "0" * 64}},
                    }
                )
            )
            (root / "base").mkdir()
            (root / "base/seed83001.json").write_text("{}")
            with (
                patch(
                    "competition.demo.build_recorded.verify_split_bundle",
                    return_value={"case_count": 36, "inference_seeds": [83001]},
                ),
                patch("competition.demo.build_recorded.load_split", return_value=scenarios()),
                self.assertRaisesRegex(ReviewError, "report bytes"),
            ):
                build(manifest, root, review, sha(review.read_bytes()), plan)

    def test_replay_matches_full_canonical_report_without_http(self):
        cases, report, _ = fixture()
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network forbidden")):
            replayed = replay_payment(cases, report, 83001, "synthetic-only")
            self.assertEqual(
                replayed,
                {key: report[key] for key in replayed},
            )

    def test_replay_rejects_rewritten_request_or_grade(self):
        for mutation in ("messages", "audit"):
            cases, report, _ = fixture()
            if mutation == "messages":
                report["request_traces"][0]["messages"][1]["content"] = "invented"
            else:
                report["cases"][0]["task_success"] = not report["cases"][0]["task_success"]
            with self.assertRaises(ReviewError):
                replay_payment(cases, report, 83001, "synthetic-only")

    def test_wrong_balances_unseen_citations_and_failures_remain(self):
        _, report, value = fixture()
        self.assertEqual(value["roles"], ["base", "current", "candidate"])
        for role in value["roles"]:
            step = value["examples"][0]["roles"][role]["steps"][0]
            self.assertEqual(step["diagnosis"]["settlements"][0]["confirmed_minor"], "1234567890123456789")
            self.assertIn("<img", step["diagnosis"]["evidence_ids"][0])
            malformed = value["examples"][1]["roles"][role]
            self.assertEqual(malformed["steps"][0]["request"]["response"], "{broken JSON")
            self.assertIsNone(malformed["steps"][0]["diagnosis"])
            self.assertEqual(malformed["audit"]["failure"]["kind"], "protocol_error")
            self.assertEqual(value["examples"][2]["roles"][role]["audit"]["failure"]["kind"], "URLError")
        self.assertEqual(value["examples"][0]["roles"]["base"]["audit"], report["cases"][0])

    def test_selects_first_flow_in_original_order_including_failures(self):
        cases, report, _ = fixture()
        # Duplicated later flow would be ignored; no score-based example filtering.
        later = replace(cases[0], case=replace(cases[0].case, case_id="later"))
        value = assemble((*cases, later), {role: report for role in ("base", "current", "candidate")}, {})
        self.assertEqual([row["case"]["case_id"] for row in value["examples"]], [row.case.case_id for row in cases])

    def test_budget_exhaustion_is_preserved_without_finish_repair(self):
        case = scenarios()[0]
        lookup = json.dumps({"action": "lookup", "source": "provider", "record_id": "record"})
        policy = SyntheticPolicy([lookup] * 3)
        report = evaluate_model((case,), policy)
        stages = case_steps(case, report)
        self.assertEqual(stages["audit"]["failure"]["kind"], "turn_budget_exhausted")
        self.assertEqual(stages["steps"][-1]["observations"][0]["error"], "lookup_budget_exhausted")
        self.assertEqual(stages["steps"][-1]["budget_violations"], 1)
        self.assertTrue(all(row["diagnosis"] is None for row in stages["steps"]))


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2 and sys.argv[1] == "--write-synthetic-browser-fixture":
        target = Path("/tmp/ledgerpe-recorded-synthetic.js")
        target.write_text("window.ledgerPeRecorded = " + json.dumps(fixture()[2]) + ";\n")
    else:
        unittest.main()
