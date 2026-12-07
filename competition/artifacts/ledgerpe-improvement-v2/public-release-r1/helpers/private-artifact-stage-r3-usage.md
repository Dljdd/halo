# R3 normal Python package path compatibility

Latest helper `/tmp/ledgerpe-private-artifact-stage-r3.py` SHA256 `987e272ccfada2da35b9ac1444f945ce3b3ffb26bfed0cd1be5ac005cc78b876`.
R1 and R2 helpers, proofs and usage remain unchanged. R3 makes exactly one regex change in the filesystem path guard: `[A-Za-z0-9_][A-Za-z0-9._-]{0,127}` permits normal leading-underscore components such as `runtime/competition/ledgerpay/__init__.py`. Dot-prefixed paths including `.env`, absolute paths, traversal, symlinks and all archive/content/size/journal/API predicates remain unchanged.

All14 offline tests passed, including actual package-tree positives, hidden `.env` negatives and all prior12 tests. A read-only parser check on the actual dataset stage also passed using synthetic scan values only. That is parser compatibility, not the required scan against all seven actual configured values. No real-key scan or HF command was executed by this subtask. Use NEW inventory/snapshot paths below, keep all earlier logs/attempts, and keep the SAME journal root across versions.

# New private experimental artifacts: reviewed helper

Helper: `/tmp/ledgerpe-private-artifact-stage-r3.py`
SHA256: `987e272ccfada2da35b9ac1444f945ce3b3ffb26bfed0cd1be5ac005cc78b876`.
Prepared and tested offline only; no real HF call, real-key scan, snapshot preparation or provider mutation has been executed by this preparation.

Allowed targets are exactly:

- model `dylowisp/ledgerpe-gemma4-halo-contrastive-500`;
- dataset `dylowisp/ledgerpe-halo-contrastive-incidents`;
- dataset `dylowisp/ledgerpe-halo-evaluation-v2`.

All snapshots and receipts state `artifact_role: experimental_not_selected`, `selection_effect: none` and no quality-gain claim. Existing baseline/selected model, dataset, evaluator, Space, Git manifest and selection records cannot be addressed or modified by this helper. The old public mixed500 model can remain selected while the new model and a negative study are archived experimentally. Every source card must explicitly contain LedgerPe, competition and experimental. This is a private-only backup helper; it has no visibility-update or publication command.

## Offline inventory and snapshot

Use the existing `/tmp/ledgerpay-final-hf-client.sh` wrapper, which supplies Python3.12, the pinned HF1.33.0 SDK, `/local`→host`/tmp`, and all seven existing configured values. It passes values through the environment without printing them. No command below fills missing values with placeholders. Inventory and prepare call no HF API.

After reviewing the helper and checking the prepared dataset card's experimental label, create the exact source manifest:

```bash
bash /tmp/ledgerpay-final-hf-client.sh python /local/ledgerpe-private-artifact-stage-r3.py inventory \
  --source /local/ledgerpe-v2-hf-training-stage-r1 \
  --output /local/ledgerpe-v2-hf-training-stage-r1-source-manifest-r3.json \
  > /tmp/ledgerpe-v2-hf-training-inventory.stdout \
  2> /tmp/ledgerpe-v2-hf-training-inventory.stderr
```

Then make a NEW snapshot and review its plan. This copies exact source bytes; it never rewrites source files or cards:

```bash
bash /tmp/ledgerpay-final-hf-client.sh python /local/ledgerpe-private-artifact-stage-r3.py prepare \
  --repo-id dylowisp/ledgerpe-halo-contrastive-incidents \
  --source /local/ledgerpe-v2-hf-training-stage-r1 \
  --source-manifest /local/ledgerpe-v2-hf-training-stage-r1-source-manifest-r3.json \
  --output /local/ledgerpe-v2-hf-training-upload-snapshot-r3 \
  --journal-root /local/ledgerpe-v2-private-hf-journal \
  --evidence /local/ledgerpe-v2-hf-training-stage-r1/training-evidence/metadata.json \
  > /tmp/ledgerpe-v2-hf-training-prepare.stdout \
  2> /tmp/ledgerpe-v2-hf-training-prepare.stderr
```

Prepare requires all seven nonempty configured values: HF_TOKEN, GH_TOKEN, MODAL_TOKEN_ID, MODAL_TOKEN_SECRET, MODAL_CREDIT_CODE, WHITECIRCLE_API_KEY and OPENROUTER_API_KEY. It scans raw bytes, gzip and ZIP members recursively by container signature, including prefixed ZIPs and gzip hidden under another member suffix. The shared expansion cap is256MiB, nesting cap3, source count256, per-file cap128MiB and total stage cap512MiB. Stage-filesystem symlinks, special/hidden/unsafe paths, empty directories, encrypted ZIP entries and duplicate ZIP members reject. The explicit root `.gitattributes` exception is permitted. Evidence and source manifests are validated from one frozen read; copied evidence is those exact bytes.

The source manifest must have a `files` map with exactly `{bytes: integer, sha256: lowercase64hex}` per file. Snapshot `files/` contains only those exact upload files. Plan/evidence stay outside `files/`. The plan binds the entire helper source, snapshot inventory (SHA256 and Git blob SHA1), evidence bytes and journal location. Source and snapshot are rescanned after copying. Inventory/prepare refuse existing output files/directories.

For the model target, prepare additionally requires `--checkpoint-review <actual checkpoint-review.json>` and `--evidence <actual completed training review.json>`. The completed review must identify the fixed contrastive500 run, native3238 proof, exact499 resume, step500, union7b3f and complete export inputs. The staged adapter_model.safetensors and adapter_config.json bytes must match that completed checkpoint inventory. The existing retrieval helper's successful full-review output has this schema. No model upload can be prepared from a still-running job or from a metadata-only review. Generate its source manifest the same way, using the actual new model stage; the evaluator target similarly uses its exact reviewed stage and audit evidence.

## Submit only after exact plan review

Review `.../plan.json`, its SHA and snapshot file list. Only then execute:

```bash
bash /tmp/ledgerpay-final-hf-client.sh python /local/ledgerpe-private-artifact-stage-r3.py submit \
  --plan /local/ledgerpe-v2-hf-training-upload-snapshot-r3/plan.json \
  --expected-plan-sha256 ACTUAL_REVIEWED_PLAN_SHA256 \
  > /tmp/ledgerpe-v2-hf-training-upload.stdout \
  2> /tmp/ledgerpe-v2-hf-training-upload.stderr
```

The placeholder is intentional: no actual snapshot/plan has been prepared by this task. Reuse one journal root for all three targets. The directory `/local/ledgerpe-v2-private-hf-journal/<repository-name>/` is exclusively created before the first account call. Its plan and numbered intent/result files are flushed and fsynced, including directory entries. Every logical API step has a durable intent before execution. Identity must be dylowisp and endpoint exactly huggingface.co before authenticated requests. Creation is one bounded POST with `visibility: private`, timeout30s, redirects disabled and new-only/`exist_ok=False` semantics. This deliberately avoids HF1.33.0's SDK `create_repo` unbounded409-conflict loop; no existing-repo success fallback exists.

After creation, privacy and initial HEAD are verified. Only the server's initial `.gitattributes` may exist, and its metadata is bound into the journal. The exact file operations use one SDK create_commit attempt with that initial HEAD as parent; SDK LFS preupload/transfer internals may retry individual transfers, but the helper never repeats the whole create or commit attempt. Final checks require private status, uploaded revision equal MAIN, exact file inventory and all file sizes/LFS-SHA256 or Git-blob hashes. Initial server files not explicitly replaced by a staged file must remain identical. Local snapshot bytes are checked again after upload. No final receipt is written unless all checks pass.

A create/commit timeout,409, verification failure or local crash leaves intent/result evidence and locks out another invocation for that target. Do not delete the journal, select a different journal root or rerun to force past the guard. Reconcile remote state read-only, preserve the first attempt, and prepare a separately reviewed continuation if needed. The helper has no automatic resume or rollback. A partial upload may have remote effects even without a receipt.

## Offline proof

`/tmp/ledgerpe-private-artifact-stage-r3-tests.log`: twelve tests passed in network-disabled Python3.12 Docker using only synthetic values and FakeApi. Coverage includes all seven values, raw/nested gzip/ZIP and prefixed ZIP detection, clean gzip, caps, source mutations, symlinks, old-repo rejection, completed-model binding, one private-create POST, parent-bound success, persisted create/commit ambiguity and no retry.

`/tmp/ledgerpe-private-artifact-stage-sdk-proof.json`: actual HF1.33.0 header-builder/commit-signature compatibility checked with a fake transport only. Independent read-only review passed; Ruff check/format passed. No new model quality, anonymous public accessibility or actual HF upload has been validated here.


## R2 archive compatibility and preserved history

The original helper with SHAaeb0351d and its usage/receipts remain unchanged. R2 introduced archive-only ZIP member path validation: relative canonical names may contain hidden metadata parts such as `optimizer/.format_version`, `optimizer/.storage_alignment` and `optimizer/.data/serialization_id`. Archive paths are never extracted. Absolute paths, traversal, backslashes, noncanonical separators, unsafe characters, overlong components/paths and excessive depth still reject. Every hidden member byte is scanned, with the same nesting3, shared256MiB expansion,512member, encryption and symlink limits. Filesystem hidden entries remain rejected as before. Account/creation/commit/scanner predicates are unchanged.

All12 tests passed, including a466-member PyTorch-style ZIP, credentials hidden in its metadata, path/symlink rejections and the original10 cases. The actual30-file model stage (104,682,984bytes) and466-member optimizer archive were also parsed successfully using synthetic scan values only. That demonstrates parser compatibility; it is NOT the required scan against the participant's seven actual values. Inventory/prepare must still run that actual-value scan after review.

For the model, these concrete existing evidence paths are compatible with prepare:

```bash
bash /tmp/ledgerpay-final-hf-client.sh python /local/ledgerpe-private-artifact-stage-r3.py inventory \
  --source /local/ledgerpe-v2-hf-model-stage-r1 \
  --output /local/ledgerpe-v2-hf-model-source-manifest-r3.json

bash /tmp/ledgerpay-final-hf-client.sh python /local/ledgerpe-private-artifact-stage-r3.py prepare \
  --repo-id dylowisp/ledgerpe-gemma4-halo-contrastive-500 \
  --source /local/ledgerpe-v2-hf-model-stage-r1 \
  --source-manifest /local/ledgerpe-v2-hf-model-source-manifest-r3.json \
  --output /local/ledgerpe-v2-hf-model-upload-snapshot-r3 \
  --journal-root /local/ledgerpe-v2-private-hf-journal \
  --evidence /local/ledgerpe-v2-hf-model-stage-r1/training-evidence/checkpoint-review-summary.json \
  --checkpoint-review /local/ledgerpe-v2-hf-model-stage-r1/training-evidence/checkpoint-inventory.json
```

Review the new plan before submit. Keep the SAME shared journal root across versions and targets; do not evade an existing mutation intent by changing the journal location. Prior snapshots and failed attempts remain history. No inventory, prepare, submit or HF account call against a real stage was executed by this r3 preparation.
