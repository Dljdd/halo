"""Synthetic archive and process-boundary checks; no final benchmark or network calls."""

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.request import Request

from competition.ledgerpay import reproduce

SCORE_FIXTURE = """import argparse,json,os,sys
from pathlib import Path
from types import SimpleNamespace
def compositional_batches(manifest,execution):
    return {},{},tuple((seed,tuple(SimpleNamespace(case=SimpleNamespace(case_id=f'fixture-{index}')) for index in range(72))) for seed in (71001,71002,71003))
def verify_compositional_canary(path):
    return [{} for _ in range(24)],{}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["score"])
    for name in ("benchmark","frozen-eval-manifest","execution-protocol","regression-jsonl","base-url","model","output","global-deadline-seconds"):
        parser.add_argument("--"+name,required=True)
    args=parser.parse_args()
    output=Path(args.output)
    output.mkdir()
    (output/"received.json").write_text(json.dumps({"args":vars(args),"file":__file__,"cwd":str(Path.cwd()),"credential_present":"HF_TOKEN" in os.environ,"pythonpath_present":"PYTHONPATH" in os.environ}))
"""


def digest(content):
    return hashlib.sha256(content).hexdigest()


def bundle(root):
    root.mkdir()
    for name in reproduce.FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            SCORE_FIXTURE
            if name.endswith("/serve_evaluate.py")
            else "# synthetic source\n"
            if name.endswith(".py")
            else "{}\n"
        )
    return root


def rewrite(payload, *, rename=None, mutate=None, duplicate=False):
    target = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payload)) as source, zipfile.ZipFile(target, "w") as result:
        for info in source.infolist():
            content = source.read(info)
            if rename and info.filename == "competition/ledgerpay/domain.py":
                info.filename = rename
            if mutate:
                info, content = mutate(info, content)
            result.writestr(info, content)
            if duplicate and info.filename == reproduce.MANIFEST:
                result.writestr(info, content)
    return target.getvalue()


class PublicHarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = bundle(self.root / "inputs")
        self.archive = self.root / "harness.zip"
        self.packed = reproduce.pack(self.input, self.archive)
        self.payload = self.archive.read_bytes()

    def test_deterministic_exact_inventory_without_running_source(self):
        second = reproduce.pack(self.input, self.root / "second.zip")
        self.assertEqual(second, self.packed)
        self.assertEqual(set(second["manifest"]["files"]), reproduce.FILES)
        self.assertEqual(self.payload, (self.root / "second.zip").read_bytes())
        extracted = self.root / "extracted"
        reproduce.unpack(self.payload, self.packed["archive_sha256"], extracted)
        for name in reproduce.FILES:
            self.assertEqual((extracted / name).read_bytes(), (self.input / name).read_bytes())

    def test_pack_rejects_missing_extra_and_symlink_files(self):
        for kind in ("missing", "extra", "symlink"):
            with self.subTest(kind=kind):
                source = bundle(self.root / kind)
                if kind == "missing":
                    (source / "competition/ledgerpay/merge_report.py").unlink()
                elif kind == "extra":
                    (source / ".env").write_text("synthetic fixture")
                else:
                    path = source / "competition/ledgerpay/domain.py"
                    path.unlink()
                    path.symlink_to(self.input / "competition/ledgerpay/domain.py")
                with self.assertRaises(ValueError):
                    reproduce.pack(source, self.root / f"{kind}.zip")
                self.assertFalse((self.root / f"{kind}.zip").exists())

    def test_sha_is_checked_before_zip_parsing_or_execution(self):
        with (
            patch.object(reproduce.zipfile, "ZipFile", side_effect=AssertionError("parsed unverified archive")),
            self.assertRaisesRegex(ValueError, "SHA256"),
        ):
            reproduce.unpack(self.payload, "0" * 64, self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_resealed_unsafe_paths_and_duplicates_are_rejected(self):
        for name in (
            "../outside.py",
            "/absolute.py",
            "competition/ledgerpay/.hidden.py",
            "competition\\ledgerpay\\domain.py",
        ):
            with self.subTest(name=name):
                payload = rewrite(self.payload, rename=name)
                with self.assertRaises(ValueError):
                    reproduce.unpack(payload, digest(payload), self.root / "bad")
                self.assertFalse((self.root / "bad").exists())
        with self.assertWarns(UserWarning):
            payload = rewrite(self.payload, duplicate=True)
        with self.assertRaises(ValueError):
            reproduce.unpack(payload, digest(payload), self.root / "duplicate")

    def test_resealed_symlink_and_inventory_tamper_are_rejected(self):
        def symlink(info, content):
            if info.filename.endswith("/domain.py"):
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            return info, content

        def tamper(info, content):
            if info.filename.endswith("/domain.py"):
                content += b"# changed\n"
            return info, content

        for change in (symlink, tamper):
            payload = rewrite(self.payload, mutate=change)
            with self.assertRaises(ValueError):
                reproduce.unpack(payload, digest(payload), self.root / change.__name__)
            self.assertFalse((self.root / change.__name__).exists())

    def test_expansion_limits_and_no_overwrite(self):
        with patch.object(reproduce, "MAX_FILE_BYTES", 16), self.assertRaises(ValueError):
            reproduce.unpack(self.payload, digest(self.payload), self.root / "oversized")
        with patch.object(reproduce, "MAX_TOTAL_BYTES", 16), self.assertRaises(ValueError):
            reproduce.unpack(self.payload, digest(self.payload), self.root / "total")
        destination = self.root / "existing"
        destination.mkdir()
        marker = destination / "keep"
        marker.write_text("original")
        with self.assertRaises(FileExistsError):
            reproduce.unpack(self.payload, digest(self.payload), destination)
        self.assertEqual(marker.read_text(), "original")
        with self.assertRaises(FileExistsError):
            reproduce.pack(self.input, self.archive)

    def test_exact_existing_score_interface_isolated_from_checkout_and_credentials(self):
        checkout = self.root / "checkout"
        (checkout / ".git").mkdir(parents=True)
        poison = checkout / "competition/__init__.py"
        poison.parent.mkdir()
        poison.write_text("raise AssertionError('imported checkout package')")
        old_cwd = Path.cwd()
        os.chdir(checkout)
        self.addCleanup(os.chdir, old_cwd)
        work, output = self.root / "work", self.root / "reports"
        with patch.dict(os.environ, {"PYTHONPATH": str(checkout), "HF_TOKEN": "synthetic-only-token"}):
            receipt = reproduce.execute(
                self.payload,
                digest(self.payload),
                work,
                output=output,
                base_url="http://127.0.0.1:19001/v1",
                model="fixture-model",
            )
        observed = json.loads((output / "received.json").read_text())
        self.assertFalse(observed["credential_present"])
        self.assertFalse(observed["pythonpath_present"])
        self.assertEqual(observed["file"], str(work / "competition/ledgerpay/serve_evaluate.py"))
        self.assertEqual(
            observed["args"],
            {
                "mode": "score",
                "benchmark": reproduce.BENCHMARK,
                "frozen_eval_manifest": str(work / "frozen_eval_manifest.json"),
                "execution_protocol": str(work / "execution_protocol.json"),
                "regression_jsonl": str(work / "regression/questions.jsonl"),
                "base_url": "http://127.0.0.1:19001/v1",
                "model": "fixture-model",
                "output": str(output),
                "global_deadline_seconds": "3300",
            },
        )
        self.assertFalse(receipt["serving_identity_verified"])
        self.assertFalse(receipt["comparison_complete"])
        self.assertEqual(receipt["status"], "process_exited_zero")
        self.assertEqual(
            sorted(path.relative_to(checkout).as_posix() for path in checkout.rglob("*")),
            [".git", "competition", "competition/__init__.py"],
        )

    def test_standalone_script_works_without_submission_package(self):
        standalone = self.root / "bootstrap.py"
        standalone.write_bytes(Path(reproduce.__file__).read_bytes())
        checkout = self.root / "base"
        (checkout / ".git").mkdir(parents=True)
        work = self.root / "standalone-work"
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(standalone),
                "run",
                "--archive",
                str(self.archive),
                "--sha256",
                digest(self.payload),
                "--work-dir",
                str(work),
                "--check-only",
            ],
            cwd=checkout,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("offline_frozen_contract_preflight", result.stdout)
        self.assertEqual(list(checkout.iterdir()), [checkout / ".git"])
        self.assertEqual(json.loads((work / "bootstrap-receipt.json").read_text())["status"], "process_exited_zero")

    def test_check_only_checks_fixed_pool_identity_and_prints_no_items(self):
        work = self.root / "preflight"
        receipt = reproduce.execute(self.payload, digest(self.payload), work, check_only=True)
        self.assertEqual(receipt["preflight"]["pass_count"], 3)
        self.assertEqual(receipt["preflight"]["case_evaluations"], 216)
        self.assertEqual(receipt["preflight"]["canary_unique_question_count"], 24)
        self.assertNotIn("fixture-0", json.dumps(receipt))
        source = self.input / "competition/ledgerpay/serve_evaluate.py"
        source.write_text(SCORE_FIXTURE.replace("case_id=f'fixture-{index}'", "case_id=f'fixture-{seed}-{index}'"))
        different = self.root / "different.zip"
        reproduce.pack(self.input, different)
        payload = different.read_bytes()
        with self.assertRaises(subprocess.CalledProcessError):
            reproduce.execute(payload, digest(payload), self.root / "wrong-pool", check_only=True)

    def test_invalid_endpoint_output_and_deadline_cannot_execute(self):
        for endpoint in (
            "https://example.com/v1",
            "http://secret@localhost:19001/v1",
            "http://127.0.0.1:19001/v1?key=x",
        ):
            with self.assertRaises(ValueError):
                reproduce.execute(
                    self.payload,
                    digest(self.payload),
                    self.root / "bad",
                    output=self.root / "out",
                    base_url=endpoint,
                    model="fixture",
                )
        with self.assertRaises(ValueError):
            reproduce.execute(self.payload, digest(self.payload), self.root / "bad", check_only=True, deadline=True)
        checkout = self.root / "guard-checkout"
        (checkout / ".git").mkdir(parents=True)
        with chdir(checkout), self.assertRaises(ValueError):
            reproduce.execute(self.payload, digest(self.payload), checkout / "scratch", check_only=True)
        self.assertFalse((checkout / "scratch").exists())
        self.assertFalse((self.root / "bad").exists())

    def test_failed_child_retains_bounded_failure_type_without_error_text(self):
        work = self.root / "failed"
        with (
            patch.object(reproduce.subprocess, "run", side_effect=subprocess.TimeoutExpired("synthetic-secret", 1)),
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            reproduce.execute(self.payload, digest(self.payload), work, check_only=True)
        receipt = (work / "bootstrap-receipt.json").read_text()
        self.assertNotIn("synthetic-secret", receipt)
        self.assertEqual(json.loads(receipt)["failure_type"], "TimeoutExpired")

    def test_only_pinned_hf_dataset_urls_and_safe_redirects(self):
        expected = "https://huggingface.co/datasets/fixture/evaluation/resolve/" + "a" * 40 + "/harness.zip"
        self.assertEqual(reproduce.hf_url("fixture/evaluation", "a" * 40, "harness.zip"), expected)
        for dataset, revision, filename in (
            ("https://evil/x", "a" * 40, "harness.zip"),
            ("fixture/evaluation", "main", "harness.zip"),
            ("fixture/evaluation", "a" * 40, "../harness.zip"),
        ):
            with self.assertRaises(ValueError):
                reproduce.hf_url(dataset, revision, filename)
        handler = reproduce._HFRedirects()
        request = Request(expected)
        for url in ("http://huggingface.co/x", "https://huggingface.co.evil.test/x", "https://key@huggingface.co/x"):
            with self.assertRaises(ValueError):
                handler.redirect_request(request, None, 302, "found", {}, url)
        self.assertEqual(
            handler.redirect_request(
                request, None, 302, "found", {}, "https://cas-bridge.xethub.hf.co/x"
            ).get_method(),
            "GET",
        )

    def test_download_is_anonymous_with_default_proxy_and_bounded(self):
        class Response(io.BytesIO):
            def geturl(self):
                return "https://huggingface.co/synthetic"

        opener = Mock()
        opener.open.return_value = Response(b"synthetic archive")
        with patch.object(reproduce, "build_opener", return_value=opener) as build:
            self.assertEqual(reproduce.download("fixture/evaluation", "a" * 40, "harness.zip"), b"synthetic archive")
        self.assertEqual(len(build.call_args.args), 1)
        self.assertIsInstance(build.call_args.args[0], reproduce._HFRedirects)
        self.assertNotIn("Authorization", dict(opener.open.call_args.args[0].header_items()))
        opener.open.return_value = Response(b"123456")
        with (
            patch.object(reproduce, "build_opener", return_value=opener),
            patch.object(reproduce, "MAX_ARCHIVE_BYTES", 5),
            self.assertRaises(ValueError),
        ):
            reproduce.download("fixture/evaluation", "a" * 40, "harness.zip")

    def test_documented_bootstrap_verifies_script_before_executing_it(self):
        guide = Path(__file__).parents[3] / "human-docs/ledgerpay-public-reproduction.md"
        script = (
            guide.read_text()
            .split('python - "$MODEL_ALIAS" "$LEDGERPAY_PHASE" <<\'PY\'\n', 1)[1]
            .split("\nPY\n", 1)[0]
        )
        verified = b"# synthetic verified standalone script\n"
        script = (
            script.replace("TO_BE_FILLED_NAMESPACE/TO_BE_FILLED_DATASET", "fixture/evaluation")
            .replace("TO_BE_FILLED_40_LOWERCASE_HEX", "a" * 40)
            .replace("TO_BE_FILLED_64_LOWERCASE_HEX", digest(verified))
        )

        class Response(io.BytesIO):
            def geturl(self):
                return "https://huggingface.co/synthetic"

        opener = Mock()
        opener.open.return_value = Response(b"unverified bytes")
        with (
            patch("urllib.request.build_opener", return_value=opener),
            patch.object(sys, "argv", ["bootstrap", "fixture-model", "base"]),
            patch.object(os, "execv") as execute,
            self.assertRaisesRegex(ValueError, "SHA256"),
        ):
            exec(compile(script, "documented-bootstrap", "exec"), {})
        execute.assert_not_called()
        opener.open.return_value = Response(verified)
        scratch = self.root / "documented-scratch"
        scratch.mkdir()
        with (
            patch("urllib.request.build_opener", return_value=opener),
            patch.object(sys, "argv", ["bootstrap", "fixture-model", "base"]),
            patch.object(tempfile, "mkdtemp", return_value=str(scratch)),
            patch.object(os, "execv") as execute,
        ):
            exec(compile(script, "documented-bootstrap", "exec"), {})
        self.assertEqual((scratch / "reproduce.py").read_bytes(), verified)
        arguments = execute.call_args.args[1]
        self.assertEqual(arguments[:5], [sys.executable, "-I", "-B", str(scratch / "reproduce.py"), "run"])
        self.assertEqual(arguments[arguments.index("--revision") + 1], "a" * 40)
        self.assertEqual(arguments[arguments.index("--sha256") + 1], digest(verified))


if __name__ == "__main__":
    unittest.main()
