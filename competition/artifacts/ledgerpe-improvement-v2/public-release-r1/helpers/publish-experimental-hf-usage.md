# Publication-only helper for the three new experimental assets

Helper `/tmp/ledgerpe-publish-experimental-hf.py` SHA256:
`60c59715b9d29bd067dbb95c5e1a90ae724be4f67c8ad1e09ef854ce8095c1ed`.

Prepared/tested offline only. No actual HF API, visibility change, source upload or model call was performed by this preparation. The baseline publisher `/tmp/ledgerpe-publish-selected-hf.py` remains unchanged.

Allowed exact targets:

- `dylowisp/ledgerpe-gemma4-halo-contrastive-500` (model);
- `dylowisp/ledgerpe-halo-contrastive-incidents` (dataset);
- `dylowisp/ledgerpe-halo-evaluation-v2` (dataset).

There is no baseline/selected-model or Space target. The only mutation is HF1.33 `update_repo_settings(repo_id=..., repo_type=..., visibility="public")`. The helper never creates repositories, writes/deletes content, changes gating/hardware/secrets or changes selection. The new assets stay labeled experimental_not_selected with selection_effect none; the old public model can remain selected. Participant publication authorization is already recorded; root will execute only after its final study/artifact review.

## Receipt contract

Input must be the exact completed `verified_private_experimental_backup` receipt from the private uploader. Its base fields are schema1, status, repo_id/type, private:true, revision, plan_sha256, inventory_sha256, files, journal, existing_repositories_modified:false, public_release_performed:false, artifact_role:experimental_not_selected, selection_effect:none and checked_at_utc. Each files entry is exactly bytes(integer), sha256(64hex), git_blob_sha1(40hex), and the inventory digest is canonical compact sorted JSON SHA256. Explicit CLI receipt SHA, expected40hex head and helper SHA are mandatory.

For the separately reviewed model reconciliation, the same receipt additionally requires exactly these five fields, plus optional documentary reconciliation_reason:

```json
{
  "original_verifier_passed": false,
  "verification_method": "read_only_reconciliation",
  "reconciliation_report_sha256": "4c84cd31b2f8d0d7492e29653e87f6c4166cbf0870c743ce4ac24118f40d77b3",
  "original_stopped_journal": "/absolute/path/to/original/stopped/journal",
  "server_managed_files": {
    ".gitattributes": {
      "bytes": 1570,
      "sha256": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
      "git_blob_sha1": "52373fe24473b1aa44333d318f578ae6bf04b49b"
    }
  }
}
```

The CLI also requires the exact reconciliation report path/SHA. The helper checks private/main/revision, zero missing/mismatched files, only the server-managed attributes extra, both attributes bodies' byte/SHA identities, and exactly one appended `tokenizer.json filter=lfs diff=lfs merge=lfs -text` line. This neither retries the stopped upload nor changes its original-verifier outcome. All30 staged model files remain checked against the original inventory. Generic original-upload receipts need no reconciliation flags. Their already-verified initial `.gitattributes`, if not staged, is included in the full observed-before inventory and must remain identical afterward.

## Local-only validation

Use the existing `/tmp/ledgerpay-final-hf-client.sh` wrapper: it supplies Python3.12, pinned HF1.33, all seven configured values and `/local`→host`/tmp`. No values should be printed or replaced with synthetic placeholders during the real scan. With no `--publish`, the helper validates local receipts only and does not import/connect the HF SDK or create a journal.

Concrete reconciled-model validation command:

```bash
bash /tmp/ledgerpay-final-hf-client.sh python /local/ledgerpe-publish-experimental-hf.py \
  --receipt /local/ledgerpe-v2-hf-model-reconciled-private-receipt-r1.json \
  --receipt-sha256 3e33c80ce01e21599cc4947d0cc921209105e093596f7a0ee4479dc3ce8acbb1 \
  --repo-id dylowisp/ledgerpe-gemma4-halo-contrastive-500 \
  --expected-head ad36541d8ed92bff9ecace2953bd0c0d8d5364ca \
  --expected-helper-sha256 60c59715b9d29bd067dbb95c5e1a90ae724be4f67c8ad1e09ef854ce8095c1ed \
  --reconciliation-report /local/ledgerpe-v2-hf-model-reconciliation-read-r1.json \
  --reconciliation-sha256 4c84cd31b2f8d0d7492e29653e87f6c4166cbf0870c743ce4ac24118f40d77b3 \
  --journal-root /local/ledgerpe-v2-hf-publication-journal \
  > /tmp/ledgerpe-v2-hf-model-publication-local-validation.stdout \
  2> /tmp/ledgerpe-v2-hf-model-publication-local-validation.stderr
```

After final root review, run that same command with `--publish`, saving stdout/stderr under distinct publication filenames. Do not overwrite the validation record.

Training-dataset receipt is `/local/ledgerpe-v2-hf-training-upload-r3.stdout`, expected head `91dc125644ec81e22679ccbc923f560cef6c0dfe`; root must supply its exact reviewed receipt SHA. Use its allowed repo ID and omit reconciliation arguments. The evaluator similarly requires its actual completed private receipt/head, not a guessed future revision.

## Effect and verification bounds

All seven current values (HF, GH, both Modal tokens, credit code, OpenRouter and WhiteCircle) must be present. Input bytes, decoded JSON strings, journal events and stdout results are scanned without printing any value. Inputs are regular canonical files ≤4MiB; file inventories are bounded to256files/512MiB, with complete typed hashes and sizes. Duplicate JSON fields/nonfinite values reject.

Publication uses the official HF endpoint and requires authenticated account dylowisp. Supported SDK client configuration sets timeout30seconds and redirects disabled; an overall180second process alarm bounds all authenticated reads and the one visibility PUT. HF1.33 may make an auxiliary read-only `/api/agent-harnesses` header-bootstrap GET. No content download or model inference is requested.

A separate publication journal root is shared across the three targets and all attempts/versions. Each per-repo directory is exclusively created and fsynced, including its parent entry. A full source-receipt/helper/head intent is durable before account requests. Actual private MAIN and its full file-size/Git/LFS metadata inventory are checked against the receipt before mutation. The visibility intent is flushed/fsynced before the only settings call.

After the call, the helper requires public/ungated status at the SAME head and byte-identical full metadata inventory, including managed `.gitattributes`. No other settings are supplied. Only then does it write verification-complete and output `published_experimental_content_unchanged_verified`. `anonymous_access_verified` stays false: public downloads/live checks are a separate verification step.

Any timeout, failed postcheck, interruption or uncertain effect leaves the append-only journal, with remote_effect_unknown when a mutation was requested. A later invocation for that target refuses the existing journal before a second API attempt. Do not delete it or change journal roots to force a retry. Preserve the source private receipt, reconciliation report and original stopped upload journal; reconcile the public state read-only first.

Proof: seven offline FakeAPI/default-local tests passed, Ruff check/format passed and independent source/actual-SDK MockTransport review passed. Normal visibility-only success, before/after identity failure, no blind retry after ambiguous effects, reconciled attrs and false original-verifier status, all7 value scanning, duplicate keys and SDK-free local mode were exercised. The actual root reconciliation receipt/report were schema-checked offline; no remote state was rechecked by this preparation.
