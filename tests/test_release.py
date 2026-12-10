"""Release admission checks with invented metadata; no native/model execution."""
import argparse
import copy
import hashlib
import importlib.util
import io
import json
import shutil
import stat
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import bootstrap
from competition.ledgerpay.serve_evaluate import bounded_runtime
from competition.ledgerpe_public.admission import arguments

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ledgerpe_release_admission", ROOT / "release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseAdmissionTests(unittest.TestCase):
    def test_all_public_cli_defaults_are_admitted_by_the_unchanged_runtime_guard(self):
        class ParsedDefaultError(Exception):
            def __init__(self, seconds):
                self.seconds = seconds

        actual_parse = argparse.ArgumentParser.parse_args

        def capture_default(parser, *args, **kwargs):
            parsed = actual_parse(parser, *args, **kwargs)
            raise ParsedDefaultError(parsed.seconds)

        bootstrap_args = ["eval", "--code-repo", "example/code", "--code-revision", "a" * 40,
                          "--bundle-sha256", "b" * 64, "--assets-repo", "example/assets",
                          "--assets-revision", "c" * 40, "--assets-sha256", "d" * 64,
                          "--work-dir", "/tmp/unused-bootstrap"]
        release_args = ["eval", "--assets", "unused-assets.json", "--assets-sha256", "a" * 64,
                        "--scratch", "/tmp/unused-scratch", "--output", "/tmp/unused-output"]
        evaluator_args = ["--model", "example/model", "--model-revision", "a" * 40,
                          "--data", "example/data", "--data-revision", "b" * 40,
                          "--manifest-sha256", "c" * 64, "--scratch", "/tmp/unused-scratch",
                          "--output", "/tmp/unused-output"]
        for entry, argv in ((bootstrap.main, bootstrap_args), (release.main, release_args),
                            (arguments, evaluator_args)):
            with self.subTest(entry=entry.__module__), mock.patch.object(
                    argparse.ArgumentParser, "parse_args", capture_default):
                with self.assertRaises(ParsedDefaultError) as captured:
                    entry(argv)
                with bounded_runtime(captured.exception.seconds):
                    pass

    def manifest(self):
        value = json.loads((ROOT / "release-assets.json").read_bytes())
        value["status"] = "RELEASED_IMMUTABLE_REFS"
        for name in ("code", "candidate", "evaluation", "parent_e500", "k_corpus"):
            value[name].update(repo_id="example/released", revision="a" * 40, private=False)
        value["evaluation"]["manifest"]["sha256"] = "b" * 64
        value["evaluation"]["public_native"] = {"name": "native/envelope.json", "bytes": 123,
                                                "sha256": "c" * 64, "image_id": "example-actual-proof-image"}
        return value

    def load(self, value, command="eval", expected=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.json"
            raw = json.dumps(value).encode()
            path.write_bytes(raw)
            return release.load_assets(path, expected or hashlib.sha256(raw).hexdigest(), command)

    def test_pending_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError, "remains pending"):
            self.load(json.loads((ROOT / "release-assets.json").read_bytes()))

    def test_every_eval_ref_required_before_execution(self):
        for name in ("code", "base", "candidate", "evaluation"):
            value = self.manifest()
            value[name]["revision"] = None
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "immutable"):
                self.load(value)

    def test_parent_required_for_training(self):
        value = self.manifest()
        value["parent_e500"]["repo_id"] = None
        with self.assertRaisesRegex(ValueError, "parent_e500"):
            self.load(value, "train")

    def test_known_private_revisions_rejected_by_public_command(self):
        for label, command in (("candidate", "eval"), ("parent_e500", "train")):
            value = self.manifest()
            value[label]["private"] = True
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "known private"):
                self.load(value, command)

    def test_native_override_and_manifest_are_pinned(self):
        value = self.manifest()
        self.assertEqual(self.load(value), value)
        with self.assertRaisesRegex(ValueError, "SHA256 differs"):
            self.load(value, expected="0" * 64)
        for field in ("name", "bytes", "sha256", "image_id"):
            changed = copy.deepcopy(value)
            changed["evaluation"]["public_native"][field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.load(changed)

    def test_checkout_paths_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            release.physical(str(ROOT / "output"))

    def test_source_overlay_accepts_baseline_but_rejects_owned_additions_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory)
            frozen = checkout / "competition/ledgerpe_example/__init__.py"
            frozen.parent.mkdir(parents=True)
            frozen.write_bytes(b'# frozen fixture\n')
            (checkout / "halo").mkdir()
            (checkout / "halo" / "baseline.py").write_bytes(b'# unrelated Halo baseline\n')
            for name in ("historical-public42.zip", "historical-public42.inventory.json"):
                shutil.copyfile(ROOT / name, checkout / name)
            release.save(checkout / "source-allowlist.json", {"files": {"competition/ledgerpe_example/__init__.py": release.pin(frozen.read_bytes())}})
            with mock.patch.object(release, "ROOT", checkout):
                release.verify_source()
                extra = frozen.with_name("extra.py")
                extra.write_bytes(b'# unlisted owned source\n')
                with self.assertRaisesRegex(ValueError, "roster differs"):
                    release.verify_source()
                extra.unlink()
                frozen.write_bytes(b'# changed scientific fixture\n')
                with self.assertRaisesRegex(ValueError, "Source bytes differ"):
                    release.verify_source()

    def test_historical_archive_is_closed_and_never_imported(self):
        receipt = release.verify_historical_snapshot()
        self.assertEqual(receipt["file_count"], 43)
        self.assertEqual(receipt["total_uncompressed_bytes"], 443284)
        self.assertFalse(receipt["active_runtime_code"])
        self.assertFalse((ROOT / "historical-public42").exists())

    def test_historical_pins_cannot_be_replaced_by_updated_aggregate_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory)
            names = ("historical-public42.zip", "historical-public42.inventory.json")
            for name in names:
                shutil.copyfile(ROOT / name, checkout / name)
            with mock.patch.object(release, "ROOT", checkout):
                release.verify_historical_snapshot()
                for name in names:
                    path = checkout / name
                    original = path.read_bytes()
                    changed = bytes([original[0] ^ 1]) + original[1:]
                    path.write_bytes(changed)
                    release.save(checkout / "source-allowlist.json", {"files": {name: release.pin(changed)}})
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, "independent pin differs"):
                        release.verify_historical_snapshot()
                    path.write_bytes(original)

    def test_closed_loader_rejects_unsafe_duplicate_oversized_and_changed_members(self):
        cases = ("path", "symlink", "duplicate", "expanded_cap", "member_hash")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                name = "../escape.py" if case == "path" else "unused.py"
                original = b"# unused source\n"
                content = b"# changed source\n" if case == "member_hash" else original
                stream = io.BytesIO()
                with zipfile.ZipFile(stream, "w") as archive:
                    info = zipfile.ZipInfo(name)
                    info.external_attr = (stat.S_IFLNK | 0o777 if case == "symlink" else 0o100644) << 16
                    archive.writestr(info, content)
                    if case == "duplicate":
                        with self.assertWarns(UserWarning):
                            archive.writestr(info, content)
                raw = stream.getvalue()
                expected = {name: release.pin(original)}
                if case == "expanded_cap":
                    expected[name]["bytes"] = 16 * 1024**2
                    expected["second.py"] = release.pin(b"x")
                descriptor = {
                    "schema": 1, "purpose": "Invented unused archival fixture; never imported",
                    "historical_only": True, "active_runtime_code": False,
                    "archive": {"name": "fixture.zip", **release.pin(raw)}, "files": expected,
                    "file_count": len(expected),
                    "total_uncompressed_bytes": sum(row["bytes"] for row in expected.values()),
                }
                archive_path = root / "fixture.zip"
                archive_path.write_bytes(raw)
                inventory_path = root / "fixture.inventory.json"
                release.save(inventory_path, descriptor)
                inventory_pin = release.pin(inventory_path.read_bytes())
                checked = release._ARCHIVE_MODULE.SourceArchive(
                    archive_path, inventory_path, inventory_pin["bytes"], inventory_pin["sha256"]
                )
                with self.assertRaises(ValueError):
                    checked.verified_files()

    def test_two_arms_keep_identical_frozen_evaluator_arguments(self):
        assets = self.manifest()
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            native = parent / "downloaded-envelope.json"
            native.write_bytes(b'invented metadata for orchestration test only')
            assets["evaluation"]["public_native"].update(release.pin(native.read_bytes()))
            args = types.SimpleNamespace(scratch=str(parent / "scratch"), output=str(parent / "output"),
                                         seconds=123, assets_sha256="d" * 64, command="compare")
            def child(command, **kwargs):
                self.assertEqual(command[:4], [release.sys.executable, "-B", "-m", "competition.ledgerpe_public.evaluate"])
                destination = Path(command[command.index("--output") + 1])
                destination.mkdir()
                report = {"status": "complete", "seeds": release.SEEDS, "case_count": 96, "case_evaluations": 288,
                          "canary_count": 48, "manifest_sha256": "b" * 64, "native_attestation_sha256": "c" * 64,
                          "frozen_source_manifest_sha256": "d" * 64, "success_count": 1, "task_success_rate": 1/288,
                          "payment": [{"seed": seed} for seed in release.SEEDS],
                          "canary": [{"seed": seed} for seed in release.SEEDS]}
                release.save(destination / "summary.json", report)
            hub = types.ModuleType("huggingface_hub")
            hub.hf_hub_download = mock.Mock(return_value=str(native))
            with mock.patch.dict(release.sys.modules, huggingface_hub=hub), mock.patch.object(release.subprocess, "run", side_effect=child) as runner:
                release.evaluate(args, assets, {"bytes": 1, "sha256": "e" * 64})
            self.assertEqual(runner.call_count, 2)
            base, candidate = [call.args[0] for call in runner.call_args_list]
            for flag in ("--data", "--data-revision", "--manifest", "--manifest-sha256", "--public-native-envelope",
                         "--public-native-envelope-sha256", "--public-native-image-id", "--seconds"):
                self.assertEqual(base[base.index(flag) + 1], candidate[candidate.index(flag) + 1])
            self.assertEqual(hub.hf_hub_download.call_args.kwargs["token"], False)
            report = json.loads((parent / "output/comparison.json").read_bytes())
            self.assertTrue(report["comparison_complete"])
            self.assertEqual(report["task_success_count_delta"], 0)

    def test_official_eval_scores_exactly_one_selected_model_with_full_frozen_scope(self):
        for selected in ("base", "candidate"):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as directory:
                parent = Path(directory)
                native = parent / "native.json"
                native.write_bytes(b'invented orchestration fixture, not native evidence')
                assets = self.manifest()
                assets["evaluation"]["public_native"].update(release.pin(native.read_bytes()))
                args = types.SimpleNamespace(command="eval", model=selected, scratch=str(parent / "scratch"),
                                             output=str(parent / "output"), seconds=123, assets_sha256="d" * 64)
                def child(command, **kwargs):
                    self.assertEqual(command[command.index("--model") + 1], assets[selected]["repo_id"])
                    self.assertEqual(command[command.index("--model-revision") + 1], assets[selected]["revision"])
                    start = command.index("--seeds") + 1
                    self.assertEqual(command[start:start + 3], list(map(str, release.SEEDS)))
                    destination = Path(command[command.index("--output") + 1])
                    destination.mkdir()
                    release.save(destination / "summary.json", {"status": "complete", "seeds": release.SEEDS,
                        "case_count": 96, "case_evaluations": 288, "canary_count": 48,
                        "payment": [{"seed": seed} for seed in release.SEEDS],
                        "canary": [{"seed": seed} for seed in release.SEEDS]})
                hub = types.ModuleType("huggingface_hub")
                hub.hf_hub_download = mock.Mock(return_value=str(native))
                with mock.patch.dict(release.sys.modules, huggingface_hub=hub), mock.patch.object(release.subprocess, "run", side_effect=child) as runner:
                    release.evaluate(args, assets, {"bytes": 1, "sha256": "e" * 64})
                self.assertEqual(runner.call_count, 1)
                report = json.loads((parent / "output/evaluation.json").read_bytes())
                self.assertEqual(report["selected_models"], [selected])
                self.assertEqual(report["completed_model_count"], 1)
                self.assertFalse(report["comparison_complete"])


if __name__ == "__main__":
    unittest.main()
