"""Synthetic source/download admission checks; no network or model execution."""
import hashlib
import io
import json
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import bootstrap
import materialize


def bundle(name="example.py", content=b"# source only\n", *, mode=0o100644, wrong_pin=False):
    stream = io.BytesIO()
    expected = bootstrap.digest(content)
    if wrong_pin:
        expected["sha256"] = "0" * 64
    with zipfile.ZipFile(stream, "w") as archive:
        info = zipfile.ZipInfo(name)
        info.external_attr = mode << 16
        archive.writestr(info, content)
        archive.writestr("source-allowlist.json", json.dumps({"files": {name: expected}}))
    return stream.getvalue()


class PublicBootstrapTests(unittest.TestCase):
    def test_closed_source_archive_admitted(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "source"
            bootstrap.extract_source(bundle(), destination)
            self.assertEqual((destination / "example.py").read_bytes(), b"# source only\n")

    def test_archive_escape_links_payload_and_hash_changes_rejected_before_extraction(self):
        rejected = [bundle("../escape.py"), bundle(mode=stat.S_IFLNK | 0o777),
                    bundle("train.jsonl"), bundle(wrong_pin=True)]
        with tempfile.TemporaryDirectory() as directory:
            for index, raw in enumerate(rejected):
                destination = Path(directory) / str(index)
                with self.subTest(index=index), self.assertRaises(ValueError):
                    bootstrap.extract_source(raw, destination)
                self.assertFalse(destination.exists())

    def test_download_hash_size_and_anonymous_request(self):
        raw = b"invented public file bytes"
        class Response(io.BytesIO):
            def geturl(self):
                return "https://huggingface.co/datasets/example/source/resolve/" + "a" * 40 + "/file.py"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "file.py"
            opener = mock.Mock()
            opener.open.return_value = Response(raw)
            with mock.patch.object(bootstrap, "build_opener", return_value=opener):
                receipt = bootstrap.download("example/source", "a" * 40, "file.py", output,
                                             hashlib.sha256(raw).hexdigest(), len(raw), expected_bytes=len(raw))
            self.assertEqual(receipt, bootstrap.digest(raw))
            request = opener.open.call_args.args[0]
            self.assertIsNone(request.get_header("Authorization"))
            self.assertEqual(output.read_bytes(), raw)

    def test_bad_download_removed_without_final_output(self):
        class Response(io.BytesIO):
            def geturl(self):
                return "https://huggingface.co/file"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "file"
            opener = mock.Mock()
            opener.open.return_value = Response(b"changed bytes")
            with mock.patch.object(bootstrap, "build_opener", return_value=opener), self.assertRaisesRegex(ValueError, "SHA256 differs"):
                bootstrap.download("example/source", "a" * 40, "file", output, "0" * 64, 100)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name("file.part").exists())

    def test_public_download_host_restrictions(self):
        for url in ("http://huggingface.co/file", "https://example.com/file", "https://user:secret@huggingface.co/file"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                bootstrap.public_url(url)

    def test_wrong_parent_descriptor_stops_input_materialization(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory) / "inputs"
            with self.assertRaisesRegex(ValueError, "E500 descriptor differs"):
                materialize.materialize({"parent_e500": {"files": {}}}, inputs)
            self.assertFalse(inputs.exists())

    def test_published_corpus_data_prefix_keeps_flat_local_inputs_and_other_models(self):
        assets = {
            "base": {"repo_id": "example/base", "revision": "a" * 40},
            "parent_e500": {"repo_id": "example/e500", "revision": "b" * 40},
            "k_corpus": {"repo_id": "example/k-corpus", "revision": "c" * 40},
        }
        requirements_path = materialize.ROOT / "recipes/k96/input-requirements.json"
        requirements = json.loads(requirements_path.read_bytes())
        actual_read_bytes = Path.read_bytes
        metadata_reads = []

        def metadata_only(path):
            self.assertEqual(path, requirements_path)
            metadata_reads.append(path)
            return actual_read_bytes(path)

        def fake_download(repo, revision, remote, destination, sha, limit, *, expected_bytes, model, seconds):
            self.assertEqual(limit, expected_bytes)
            self.assertEqual(seconds, 7200)
            return {"bytes": expected_bytes, "sha256": sha}

        with tempfile.TemporaryDirectory() as directory:
            inputs = Path(directory) / "inputs"
            with mock.patch.object(materialize, "download", side_effect=fake_download) as downloader:
                with mock.patch.object(Path, "read_bytes", metadata_only):
                    materialize.materialize(assets, inputs)
            corpus_calls = [call for call in downloader.call_args_list if call.args[0] == "example/k-corpus"]
            self.assertEqual({call.args[2] for call in corpus_calls}, {
                "data/train.jsonl", "data/internal_ce.jsonl", "data/row-metadata.jsonl", "data/manifest.json",
            })
            self.assertEqual(len(corpus_calls), 4)
            for call in corpus_calls:
                local_name = call.args[2].removeprefix("data/")
                self.assertEqual(call.args[3], inputs / "k-corpus" / local_name)
                self.assertFalse(call.kwargs["model"])
                expected = requirements["corpus_files"][local_name]
                self.assertEqual((call.args[4], call.kwargs["expected_bytes"]),
                                 (expected["sha256"], expected["bytes"]))
            other_calls = [call for call in downloader.call_args_list if call.args[0] != "example/k-corpus"]
            self.assertEqual(len(other_calls), 10)
            for call in other_calls:
                self.assertEqual(Path(call.args[2]).name, call.args[2])
                self.assertEqual(call.args[3].name, call.args[2])
                self.assertTrue(call.kwargs["model"])
            paths = json.loads((inputs / "k-paths.json").read_text())
            self.assertEqual(paths["corpus"], str(inputs / "k-corpus"))
            self.assertEqual(len(metadata_reads), 1)


if __name__ == "__main__":
    unittest.main()
