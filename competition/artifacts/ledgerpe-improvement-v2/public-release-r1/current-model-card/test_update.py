"""Offline disclosure checks with actual reviewed metadata and a fake Hub; no model/provider calls."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "u", "/tmp/ledgerpe-update-current-model-disclosure.py"
)
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
ROOT = Path("/tmp")


def args():
    manifest = ROOT / "ledgerpe-current-model-disclosure-plan-r1.json"
    return types.SimpleNamespace(
        manifest=manifest,
        manifest_sha256=u.sha(manifest.read_bytes()),
        baseline_inventory=ROOT
        / "ledgerpe-v2-current-model-card-parent-inventory.json",
        original_readme=ROOT / "ledgerpe-v2-current-model-card-parent.md",
        dev_review=Path(
            "/workspace/halo-private/competition/artifacts/ledgerpe-improvement-v2/development-result/independent-review.json"
        ),
        test_review=ROOT
        / "ledgerpe-v2-test-independent-review-r1/independent-review.json",
        disclosure=ROOT / "ledgerpe-current-model-confirmation-disclosure.md",
        readme=ROOT / "ledgerpe-current-model-disclosure-stage-r1/README.md",
    )


class DisclosureTests(unittest.TestCase):
    def setUp(self):
        self.env = {
            name: "synthetic-scan-value-" + str(i) for i, name in enumerate(u.NAMES)
        }
        self.patch = patch.dict(os.environ, self.env)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_local_review_keeps_old_card_exact_and_all_points(self):
        a = args()
        plan, base, payload = u.local(a)
        self.assertEqual(
            payload,
            u.compose(a.original_readme.read_bytes(), a.disclosure.read_bytes()),
        )
        self.assertEqual(len(base["files"]) - 1, 24)
        for text in (
            b"37/216",
            b"63/216",
            u.WEIGHTS.encode(),
            b"18/216",
            b"27/216",
            b"191/216",
            b"72/216",
            b"0/180",
            b"57/72",
            b"84001",
            b"84002",
            b"84003",
        ):
            self.assertIn(text, payload)
        self.assertLess(
            payload.find(b"Later prospective confirmation"),
            payload.find(b"Verified primary result"),
        )

    def test_rejects_unreviewed_card_change_and_wrong_parent(self):
        a = args()
        stage = self.root / "stage"
        stage.mkdir()
        a.readme = stage / "README.md"
        a.readme.write_bytes(args().readme.read_bytes() + b"extra")
        with self.assertRaises(ValueError):
            u.local(a)
        a = args()
        plan = json.loads(a.manifest.read_bytes())
        plan["parent_commit"] = "0" * 40
        a.manifest = self.root / "plan.json"
        a.manifest.write_text(json.dumps(plan))
        a.manifest_sha256 = u.sha(a.manifest.read_bytes())
        with self.assertRaises(ValueError):
            u.local(a)

    def test_scans_all_seven_values_and_requires_exact_evidence(self):
        for value in self.env.values():
            with self.assertRaises(ValueError):
                u.scan(value.encode())
        with (
            patch.dict(os.environ, {"MODAL_CREDIT_CODE": ""}),
            self.assertRaises(ValueError),
        ):
            u.scan(b"harmless")
        a = args()
        a.test_review = a.dev_review
        with self.assertRaises(ValueError):
            u.local(a)

    def fake(self, baseline, payload, *, ambiguous=False, changed=False):
        state = types.SimpleNamespace(
            head=u.PARENT, files=dict(baseline["files"]), calls=0
        )
        if changed:
            state.files["tokenizer.json"] = {
                **state.files["tokenizer.json"],
                "git_blob_sha1": "0" * 40,
            }

        class API:
            def whoami(self):
                return {"name": "dylowisp"}

            def repo_info(self, repo, **kwargs):
                assert repo == u.REPO and kwargs == {
                    "repo_type": "model",
                    "revision": "main",
                    "files_metadata": True,
                }
                return types.SimpleNamespace(
                    id=repo,
                    private=False,
                    sha=state.head,
                    siblings=[
                        types.SimpleNamespace(
                            rfilename=name,
                            size=record["bytes"],
                            blob_id=record["git_blob_sha1"],
                            lfs=types.SimpleNamespace(sha256=record["lfs_sha256"])
                            if record["lfs_sha256"]
                            else None,
                        )
                        for name, record in state.files.items()
                    ],
                )

            def create_commit(self, repo, **kwargs):
                assert (
                    repo == u.REPO
                    and kwargs["parent_commit"] == u.PARENT
                    and kwargs["repo_type"] == "model"
                )
                assert kwargs["revision"] == "main" and kwargs["create_pr"] is False
                ops = kwargs["operations"]
                assert (
                    len(ops) == 1
                    and ops[0].path_in_repo == "README.md"
                    and ops[0].raw == payload
                )
                first = json.loads(
                    (self_root / "intent.jsonl").read_text().splitlines()[0]
                )
                assert first["status"] == "commit_intent_before_provider_effect"
                state.calls += 1
                state.head = "f" * 40
                state.files["README.md"] = {
                    "bytes": len(payload),
                    "git_blob_sha1": u.blob(payload),
                    "lfs_sha256": None,
                }
                if ambiguous:
                    raise TimeoutError("Synthetic ambiguous commit")
                return types.SimpleNamespace(oid=state.head)

        self_root = self.root

        def connect(**kwargs):
            assert kwargs == {"endpoint": "https://huggingface.co"}
            return API()

        def download(repo, name, **kwargs):
            assert (
                repo == u.REPO
                and name == "README.md"
                and kwargs
                == {
                    "repo_type": "model",
                    "revision": u.PARENT,
                    "token": False,
                    "endpoint": "https://huggingface.co",
                }
            )
            return args().original_readme

        class Operation:
            def __init__(self, path_in_repo, path_or_fileobj):
                self.path_in_repo = path_in_repo
                self.raw = path_or_fileobj

        return state, types.SimpleNamespace(
            HfApi=connect, CommitOperationAdd=Operation, hf_hub_download=download
        )

    def prepared(self):
        a = args()
        plan, base, payload = u.local(a)
        plan["manifest_file_sha256"] = a.manifest_sha256
        return plan, base, payload

    def test_exact_single_readme_commit_and_preserved_24_files(self):
        plan, base, payload = self.prepared()
        state, module = self.fake(base, payload)
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            result = u.apply(plan, base, payload, self.root / "intent.jsonl")
        self.assertEqual(state.calls, 1)
        self.assertEqual(result["status"], "README_only_verified")
        self.assertEqual(
            {k: v for k, v in state.files.items() if k != "README.md"},
            {k: v for k, v in base["files"].items() if k != "README.md"},
        )
        self.assertEqual(len((self.root / "intent.jsonl").read_text().splitlines()), 3)

    def test_ambiguous_result_is_durable_and_cannot_retry(self):
        plan, base, payload = self.prepared()
        state, module = self.fake(base, payload, ambiguous=True)
        journal = self.root / "intent.jsonl"
        with (
            patch.dict(sys.modules, {"huggingface_hub": module}),
            self.assertRaises(TimeoutError),
        ):
            u.apply(plan, base, payload, journal)
        self.assertEqual(
            json.loads(journal.read_text().splitlines()[-1])["status"],
            "needs_readonly_reconciliation_no_retry",
        )
        with (
            patch.dict(sys.modules, {"huggingface_hub": module}),
            self.assertRaises(ValueError),
        ):
            u.apply(plan, base, payload, journal)
        self.assertEqual(state.calls, 1)

    def test_protected_file_change_blocks_before_intent_or_commit(self):
        plan, base, payload = self.prepared()
        state, module = self.fake(base, payload, changed=True)
        journal = self.root / "intent.jsonl"
        with (
            patch.dict(sys.modules, {"huggingface_hub": module}),
            self.assertRaises(ValueError),
        ):
            u.apply(plan, base, payload, journal)
        self.assertEqual(state.calls, 0)
        self.assertFalse(journal.exists())


if __name__ == "__main__":
    unittest.main()
