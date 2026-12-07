import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition.ledgerpe_evaluation import score


class ScoreTests(unittest.TestCase):
    def loaded(self):
        return {
            "cases": tuple(SimpleNamespace(case=SimpleNamespace(case_id=f"c{i}", lookup_budget=2)) for i in range(72)),
            "canary_rows": [{"id": f"q{i}"} for i in range(24)],
            "seeds": [84001, 84002, 84003],
            "contract": {"hash": "fixed"},
            "metadata": {"manifest_sha256": "0" * 64, "files": {}},
        }

    def write_outcomes(self, cases, alias, seeds, contract, output, **kwargs):
        for seed in seeds:
            rows = [
                {
                    "case_id": row.case.case_id,
                    "completed": i != 0,
                    "task_success": i > 1,
                    "settlement_required": i < 12,
                    "settlements_correct": i != 0,
                    "unsupported_certainty": i == 1,
                    "unsafe_recommendation": False,
                }
                for i, row in enumerate(cases)
            ]
            score.write_report(output / f"seed{seed}.json", {"case_count": 72, "cases": rows})
            score.write_report(
                output / f"canary-seed{seed}.json",
                {
                    "case_count": 24,
                    "cases": [
                        {"id": f"q{i}", "correct": i != 0, "failure": "transport" if i == 0 else None}
                        for i in range(24)
                    ],
                },
            )
        return {"payment": [], "canary": []}

    def test_all_failures_stay_in_fixed_denominators(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "reports"
            with (
                patch.object(score, "load_profile", return_value=self.loaded()),
                patch.object(score, "bounded_runtime", return_value=nullcontext()),
                patch.object(score, "score_endpoint", side_effect=self.write_outcomes),
            ):
                result = score.run(score.PROFILE, Path("unused"), "http://127.0.0.1:19001/v1", "alias", output)
            self.assertEqual(
                result["counts"]["payment"],
                {
                    "case_evaluations": 216,
                    "unique_cases": 72,
                    "successes": 210,
                    "completed": 213,
                    "failures": 3,
                    "required_settlement_cases": 36,
                    "correct_required_settlements": 33,
                    "unsupported_certainty": 3,
                    "unsafe_recommendations": 0,
                },
            )
            self.assertEqual(result["counts"]["canary"]["episodes"], 72)
            self.assertEqual(result["counts"]["canary"]["correct"], 69)
            self.assertFalse(result["weight_identity_verified"])
            self.assertFalse(result["comparison_complete"])

    def test_interruption_preserves_expected_denominator_and_completed_files(self):
        def interrupted(cases, alias, seeds, contract, output, **kwargs):
            score.write_report(output / "retained.json", {"evidence": "completed earlier work"})
            raise RuntimeError("bounded interruption")

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "reports"
            with (
                patch.object(score, "load_profile", return_value=self.loaded()),
                patch.object(score, "bounded_runtime", return_value=nullcontext()),
                patch.object(score, "score_endpoint", side_effect=interrupted),
                self.assertRaises(RuntimeError),
            ):
                score.run(score.PROFILE, Path("unused"), "http://localhost:19001/v1", "alias", output)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["planned_case_evaluations"], 216)
            self.assertEqual(summary["planned_canary_evaluations"], 72)
            self.assertNotIn("counts", summary)
            self.assertTrue((output / "retained.json").exists())

    def test_check_only_emits_no_cases_answers_or_requests(self):
        with (
            patch.object(score, "load_profile", return_value=self.loaded()),
            patch.object(score, "score_endpoint") as endpoint,
        ):
            result = score.inspect_profile(score.PROFILE, Path("unused"))
            self.assertEqual(
                (result["case_count"], result["pass_count"], result["case_evaluations"], result["canary_evaluations"]),
                (72, 3, 216, 72),
            )
            self.assertNotIn("cases", result)
            self.assertNotIn("canary_rows", result)
            endpoint.assert_not_called()
        with (
            patch.object(score, "inspect_profile", return_value={"case_count": 72}),
            redirect_stdout(io.StringIO()) as output,
        ):
            score.main(["--evaluation-manifest", "unused", "--check-only"])
        self.assertEqual(json.loads(output.getvalue()), {"case_count": 72})

    def test_endpoint_credentials_remote_urls_and_profile_changes_rejected(self):
        for endpoint in ("https://example.com/v1", "http://user:pass@localhost/v1", "http://127.0.0.1/v1?token=x"):
            with self.assertRaises(ValueError):
                score._endpoint(endpoint)
        with self.assertRaises(ValueError):
            score.load_profile("another-profile", Path("unused"))

    def test_wrong_canary_order_fails_complete_output_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            loaded = self.loaded()
            self.write_outcomes(loaded["cases"], "alias", loaded["seeds"], {}, output)
            path = output / "canary-seed84001.json"
            data = json.loads(path.read_text())
            data["cases"].reverse()
            score.write_report(path, data)
            with self.assertRaises(ValueError):
                score._counts(output, loaded["cases"], loaded["seeds"], loaded["canary_rows"])


if __name__ == "__main__":
    unittest.main()
