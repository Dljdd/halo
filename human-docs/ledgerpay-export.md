# Private CPU export of LedgerPay checkpoints

This adapter runs Halo's stock streaming PEFT merger on CPU. It reads the
completed attention-LoRA checkpoint from a private Modal Volume and writes a
standalone Gemma checkpoint to a separate private Volume. It starts no GPU,
endpoint, Hub upload or publication.

The pinned vLLM release supports Gemma 4 LoRA, but its ordinary adapter loader
does not reproduce the base loader's K-to-V weight duplication on this model's
full-attention layers. Merging the trained K projection into the base first
lets the serving loader use that updated projection for both K and V. The
original adapter stays unchanged. Actual serving and quality evaluation are
separate checks after this export.

## Inputs and review

The source Volume must contain the completed run at
`/ledgerpay-gemma-sft-20/checkpoint-20`. The adapter is checked against
`google/gemma-4-26B-A4B-it` at revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, LoRA rank 16 and training step 20.
No pickle training state is loaded by this adapter.

Prepare a small helper bundle containing exactly these four files from the
reviewed private checkout:

- `competition/ledgerpay/__init__.py`
- `competition/ledgerpay/run_smoke.py`
- `competition/ledgerpay/training_preflight.py`
- `competition/ledgerpay/model_reference.py`

Download only the adapter checkpoint to inspect it locally. Do not download
the merged model or the base weights into the Cloud workspace. Create its
review inventory with the provided read-only helper:

```python
import json
from pathlib import Path
from competition.ledgerpay.modal_export import build_checkpoint_reader

inventory = build_checkpoint_reader()(Path("/absolute/path/to/checkpoint-20"))
Path("/tmp/ledgerpay-checkpoint-20-review.json").write_text(
    json.dumps(inventory, indent=2, sort_keys=True) + "\n"
)
```

This hashes the checkpoint's regular files, rejects symlinks and unexpected
files, and establishes the exact input expected on the source Volume. Inspect
the checkpoint metadata before accepting this inventory.

Use the [credits-only billing record](ledgerpay-modal.md#record-the-credits-only-checks)
with at least **64 GiB of remaining free Volume storage headroom**. All other
billing checks still apply, including the explicit $0 net spend limit. Unknown
credit expiry stays `null`; no expiry is inferred.

Generate the plan without importing Modal or making account calls:

```bash
python -m competition.ledgerpay.modal_export \
  --bundle /absolute/path/to/export-helper-bundle \
  --run-name ledgerpay-gemma-export-20 \
  --source-volume ledgerpay-private-smoke \
  --output-volume ledgerpay-private-exports \
  --workspace dylanmoraes1502 \
  --billing-evidence /absolute/private/path/modal-billing-evidence.json \
  --checkpoint-review /tmp/ledgerpay-checkpoint-20-review.json \
  --dry-run > /tmp/ledgerpay-export-plan.json
```

Missing billing evidence or checkpoint review is allowed while preparing a
dry run, which reports `export_ready: false`. Execution requires both. Review
the complete plan and its SHA256, then run the same command without `--dry-run`,
adding `--expected-plan-sha256 REVIEWED_PLAN_SHA256`. The full plan covers the
backend and common diagnostics source, helper bundle, checkpoint inventory,
billing record, resources and Volume names. Submission rechecks these inputs.
Authentication remains in secure environment settings as described in the
[Modal smoke guide](ledgerpay-modal.md#account-and-credits).

## What runs and persists

The CPU function uses the pinned stock Halo Hopper image with 8 CPU cores,
128 GiB RAM and 512 GiB ephemeral disk. Its execution timeout is 30 minutes,
startup timeout 10 minutes, retries zero and maximum container count one.
The preflight rejects network or FUSE scratch and requires at least 180 GiB
free local disk and 96 GiB available RAM. Merge itself is limited to 22 minutes.

At the [Modal rates](https://modal.com/pricing) checked on 6 December 2026,
30 minutes of the requested CPU and memory is approximately $0.700128.
Startup, builds, storage and network charges are separate. This estimate is
not a provider spending cap; the verified $0 net spend limit remains required.

The worker runs `halo run merge-peft-adapters --streaming` against the pinned
base revision with remote code disabled. Its Hugging Face download cache and
temporary files stay on local ephemeral disk. After merging, it checks the
model architecture, every shard's byte coverage and the full tensor-name set
against the pinned base's index, then hashes the output files.

Only the verified merged directory, original trainer-state JSON and export
provenance are copied to `/<run-name>` on the output Volume. The provenance
is written last and declares structural verification; it explicitly leaves
serving verification false. Combined durable output is capped at 64 GiB.
Existing run names and symlinks are rejected, and the worker explicitly commits
the output before returning. Base download caches and optimizer files are not
copied to the output Volume.

A caught failure removes only this attempt's partial output and writes bounded,
redacted diagnostics to `/<run-name>-failure-artifacts`, using the shared
diagnostics writer. Its merge-log tail uses the common filename `train.log`.
A provider hard kill can interrupt cleanup; inspect and remove an incomplete
attempt before another run. A directory without complete provenance is not a
verified export.

Keep merged weights on Modal for local serving. Download only small reports
and the original adapter, then remove temporary merged weights after evaluation
within the reviewed retention period. Stopping compute does not delete storage.

## Aligned 100-step and 500-step candidates

The default `--method sft` keeps the original checkpoint-20 path. For a completed
aligned run, select `--method sft-aligned` and supply `--source-run` with the
reviewed training run name. The source Volume must contain that run's
`checkpoint-100` or `checkpoint-500`, as specified by the reviewed recipe, and
its unchanged `metadata.json`, `smoke.yaml`,
`alignment-proof.json` and `alignment-manifest.json` beside the checkpoint.

Copy those four small evidence files into a local directory and pass it as
`--training-review`. Create a separate checkpoint inventory using the same reader
shown above. Add these options to the planning command:

```bash
--method sft-aligned \
--source-run ledgerpay-gemma-aligned-100 \
--training-review /absolute/private/path/aligned-training-evidence \
--checkpoint-review /absolute/private/path/aligned-checkpoint-review.json
```

Choose the source run name from the actual reviewed training plan; the example
name is not a default. The export derives step 100 or 500 from the complete
reviewed recipe. It requires completed `sft-aligned` metadata at the same step
and the recorded checkpoint-99 or checkpoint-499 resume, respectively. Other
training lengths are rejected; there is no user-supplied export-step option.
It checks the pinned base, recipe, disjoint source-case identities, source and
template hashes, and the successful native assistant-marker, JSON and terminator
mask proof. The saved proof records a training check; export does not rerun its
collator or establish model quality.

The plan includes the four evidence files' hashes and full parsed contents. The
worker checks them again on the read-only source Volume before merging, and
checks that the adapter's actual trainer state has the same step. The stock
streaming merger, resource limits, output checks and storage budget are identical
to the original path. Export provenance keeps the aligned training evidence in
its plan, with serving verification still false. Production evaluation uses the
original pinned tokenizer template for every model.

## Required arithmetic check for an aligned export

For an aligned checkpoint, you can require the independent tensor audit before
the exporter releases any merged weights. Add both reviewed inputs:

```bash
--arithmetic-audit-checker /absolute/checkout/competition/ledgerpay/merge_arithmetic.py \
--base-integrity-review /absolute/private/path/base-hf-integrity.json
```

The checker must match the checkout's reviewed source bytes. The public-base
receipt must identify the pinned model revision and complete successful file
checks. The plan hashes both inputs and the automatically staged
`competition/ledgerpay/merge_report.py` validation leaf. No extra helper argument
is needed. This option rejects the legacy SFT20 path;
omitting it preserves the existing export behavior.

The worker first verifies the installed Halo and PEFT versions and four reviewed
source files. It then runs the stock merge and audits the existing local base
cache, adapter and merged output. The audit downloads nothing and keeps Hugging
Face access offline. It checks all 230 adapter tensors across 115 projections,
the exact stored arithmetic and 898 untouched tensors, including the five
full-attention K=V layers' storage geometry.

The criterion follows Halo's linear merge: saved A/B tensors become FP32,
`2 * (B @ A)` stays FP32, and the base addition rounds once to BF16. PEFT's
separate safe-merge routine can round the delta earlier; any optional comparison
with it is diagnostic and does not replace the Halo criterion. Tensor agreement
does not establish forward, logits or serving-backend equivalence.

Source preflight, merge, structural inspection and arithmetic share a 1,500-second
wall budget. Source preflight is capped at 120 seconds; arithmetic receives only
the remaining time, capped at 900 seconds. The worker's 1,800-second timeout,
resources and 64 GiB durable-output limit stay the same. Subprocess groups are
killed on timeout, and failures never trigger automatic retries or a clean
export.

The pre-audit structural snapshot is explicitly unservable. A successful export
keeps the source preflight, snapshot and arithmetic report beside the weights;
final provenance binds their hashes and records arithmetic verification. Serving
checks the required report and sidecars before copying weights. Failed attempts
retain bounded complete arithmetic JSON evidence alongside sanitized logs.
