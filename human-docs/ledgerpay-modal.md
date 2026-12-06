# LedgerPay smoke run on Modal

This adapter submits the bounded Gemma attention-LoRA runner and
checkpoint-resume check to one H200. It uses the stock Halo 1.3.0 Hopper image,
pinned by its Linux amd64 digest. It uploads only the reviewed input bundle;
it does not upload the checkout or alter Halo's dependencies.

The adapter has offline coverage. A successful remote training run is still
required before reporting training or resume results. Submission is restricted
to competition credits, with no out-of-pocket spending authorized.

## Account and credits

Install the optional Modal client on the submission machine, outside the Halo
training image:

```bash
uv tool install 'modal[api-proxy-support]==1.7.0'
modal setup
```

Modal's [getting-started guide](https://modal.com/docs/guide/getting-started)
requires a browser authentication step. Alternatively,
[`modal token new --expires-in 7d`](https://modal.com/docs/cli/latest/token)
creates a token through an authenticated browser session. Store its token ID
and secret as `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` through the Cloud
environment's secret settings. Do not paste either into chat or command-line
arguments. The adapter requires these two environment variables when submitting.

For a Cloud HTTP proxy, keep the inherited proxy settings and install the
client's proxy-support extra. Modal's gRPC dependency loads certifi's CA bundle;
the Cloud's trusted CA bundle must also be available there. In the standalone
client container, mount that trusted bundle over certifi's `cacert.pem` as well
as the system CA path. Keep TLS certificate verification enabled. This affects
the submission client, not the Halo training image.

`MODAL_CREDIT_CODE` is a billing promotion, not an API credential. This adapter
does not read or redeem it. Check the account's
[Usage & Billing settings](https://modal.com/settings/usage) for the credited
balance, expiry and spending limits before launching. Public Modal documentation
does not specify a credit-code redemption API or current redemption control;
use the competition's redemption instructions and the authenticated billing UI.
The [billing guide](https://modal.com/docs/guide/billing) currently requires a
payment method on file. Verify that the competition credit actually appears
before authorizing compute. An unset spend limit does not satisfy the gate:
the account must show an explicitly configured $0 net spend limit.

The pinned model is public. No Hugging Face secret is required by default.
If authenticated downloads are needed, create a workspace Modal Secret with
`HF_TOKEN` using its secure UI, then pass its resource name with `--hf-secret`.
No API keys are copied from the local environment into the job.

## Record the credits-only checks

Execution requires a manually verified billing record. Check the authenticated
workspace and token identity, active compute credits, expiry, current cycle
usage, explicit $0 net spend limit and free Volume storage allowance. Record
only facts verified in the account, within one hour before submission. The
workspace expected for this project is `dylanmoraes1502`; use the actual verified
workspace if account ownership changes.

Create a local JSON file outside the input bundle using these exact fields.
The `null` values below are intentionally incomplete: this template cannot
authorize a launch. Fill them from the account. Credit expiry may remain
`null` when unknown; unknown free storage headroom prevents execution.

```json
{
  "schema": 1,
  "verification_method": "manual_modal_usage_and_billing",
  "workspace": "dylanmoraes1502",
  "verified_at_utc": null,
  "token_workspace_verified": null,
  "compute_credit_active": null,
  "compute_credit_applicable": null,
  "applicable_compute_credit_remaining_usd": null,
  "applicable_compute_credit_expires_at_utc": null,
  "net_spend_limit_usd": null,
  "net_spend_limit_explicitly_set": null,
  "usage_limit_usd": null,
  "cycle_usage_usd": null,
  "free_volume_storage_headroom_gib": null,
  "storage_overage_usd": null,
  "artifact_cleanup_planned_within_hours": null
}
```

Use ISO 8601 UTC timestamps ending in `Z` or `+00:00`, numbers for money,
GiB and hours, and JSON booleans for verified checks. The gate requires at
least $10 of applicable remaining credits and $10 of remaining cycle usage
allowance. The usage limit must not exceed applicable credits. When a credit
expiry is known, it must be after the planned 40-minute startup and execution
window. Unknown expiry remains `null` and the plan explicitly reports
`credit_expiry_status: unknown`; no date is inferred. Modal's explicitly
configured $0 net spend limit remains the provider control against
out-of-pocket compute if credits expire or are exhausted. The $10
reserve is a planning threshold, not a provider-enforced job spending cap.

Verify at least 2 GiB of remaining free Volume storage, no storage overage and
a plan to download and remove this run's stored artifacts within 24 hours.
The worker rejects a completed artifact directory larger than 2 GiB, including
its plan, before copying it to the Volume. This allowance is intended for the
attention-LoRA checkpoint and optimizer state; a larger save
fails the storage guard. Existing directories are protected; a partial copy created
by the current attempt is removed before failure diagnostics are committed.
Stopping compute alone does not remove stored files or stop storage charges.

These checks validate a participant's manual record. They do not call provider
billing or identity APIs, establish the applicable terms of a credit grant,
guarantee that another workload cannot consume credits or storage, or replace
Modal's billing enforcement. Only proceed after the account's $0 limit and
free storage coverage are verified for this workload. Keep other workloads
and storage changes out of the reviewed allowance until artifacts are removed.

### Mixed API observations and persistent participant confirmations

Schema 1 and its manual verification method remain supported. Schema 2 uses
`participant_confirmed_limits_plus_modal_api_usage` when limits and the initial
credit grant come from existing participant confirmations, while current identity,
usage, billed cost, and storage metadata come from read-only Modal APIs. It never
claims that those APIs read the spend limit, usage limit, or credit expiry.

Keep the same billing fields, change `schema` to `2` and `verification_method` to
that method, and add `provenance_file` and `provenance_sha256`. The provenance file
must be an adjacent regular file named by basename; its SHA256 is part of the
reviewed plan. `verified_at_utc` must equal the actual API snapshot timestamp.
It does not mean a new billing-UI verification took place. Original confirmation
times stay `null` when unknown; do not replace them with an API observation time.

The adjacent provenance receipt has schema 1 and these exact fields:

- `method`, `workspace`, and `observed_at_utc` identify this method and the snapshot.
- `snapshot`, `collector`, and `ledger` each contain `{ "file": "basename", "sha256": "digest" }`.
- `pricing` contains the official `https://modal.com/pricing` URL, its actual
  `retrieved_at_utc`, and a `document` file reference. The archived document must
  establish the published 1 TiB Volume allowance.
- `participant_confirmations` contains `explicit_net_spend_limit_usd`,
  `usage_limit_usd`, and `initial_applicable_compute_credit_usd`. Each has
  `value_usd`, an honest original thread/screenshot `reference`, and nullable
  `confirmed_at_utc`.
- `pending_usage_reserve_usd` is at least 10. The remaining credit lower bound
  cannot exceed the confirmed initial credit minus the entire current-cycle
  metered cost and this reserve. Free-network adjustments are not added back.
- `credit_accounting_period_start_utc` pins the reviewed billing-period start;
  it must equal the snapshot summary's start. A new month's usage reset cannot
  silently reuse this initial credit baseline.
- `billing_fields_sha256` hashes compact, sorted JSON of the complete billing
  record excluding only `provenance_file` and `provenance_sha256`.

The explicit collector command reads the authenticated workspace, billing summary,
all environments, all named Volume identities, and at most 5,000 file metadata
entries. It reads no Volume file contents and starts no jobs:

```bash
python -m competition.ledgerpay.modal_billing collect \
  --workspace dylanmoraes1502 > /secure/local/account-snapshot.json
```

Archive the exact collector source beside the snapshot; its hash must match the
snapshot's `collector_sha256` and the approved current `modal_billing.py` source.
Changing that module requires a new read-only snapshot rather than relabeling an
old observation. The collector uses the already configured SDK
credentials. It does not redeem credits or change account settings.

Build `storage-ledger.json` with `storage_ledger(snapshot, dict(RESERVATIONS))`.
This recomputes all listed logical sizes, including directory sizes conservatively,
and subtracts reservations of 2 GiB for pending training, 64 GiB for the next merge,
and 2 GiB each for development and final evaluation. Reservations may increase,
but may not be omitted or reduced. Claimed free headroom must not exceed the
result. Unknown file types, duplicate Volume IDs, incomplete listings, and extra
ledger fields fail validation. Zero storage charges alone do not prove headroom.

All numeric limits, one-hour freshness, $0 spend, zero storage-overage, credit
reserve, cleanup, and known-expiry checks are shared with schema 1. The API snapshot
must show zero billed cost and zero Volume charges. Unknown expiry remains unknown.
Receipt, snapshot, collector, pricing, and ledger hashes are checked again before
submission; new plans also pin the mixed validator source. This is documented
source verification, not a provider billing guarantee. Keep these local account
records outside model/data bundles and retain them for the separate plan review.

## Review the exact job

Prepare the bundle described in the smoke runner documentation. Its only code
files are `competition/ledgerpay/__init__.py`, `run_smoke.py`,
`training_preflight.py`, and `model_reference.py`, alongside the JSON-serialized `gemma-smoke.yaml`,
`train.jsonl` and optional allowlisted manifests. For `--method offline-grpo`, supply only
`offline-grpo.jsonl` as the dataset and serialize the offline GRPO recipe into
`gemma-smoke.yaml`. Mixed datasets or fields from the other method are rejected. Hidden files, caches, symlinks,
Halo overrides and unexpected files are rejected.

From the private checkout, generate a plan:

```bash
python -m competition.ledgerpay.modal_smoke \
  --bundle /absolute/path/to/reviewed-bundle \
  --run-name ledgerpay-gemma-smoke-01 \
  --volume ledgerpay-private-smoke \
  --dry-run > /tmp/ledgerpay-modal-plan.json
```

This path validates and hashes local inputs without importing Modal, creating
an App or Volume, authenticating, uploading files or starting compute. Review
the complete JSON, including `plan.sha256`. The hash covers the bundle bytes,
backend source, resource limits, destination names and command. A changed plan
requires a fresh review.

The default is two training steps followed by a replay of the final step.
For the 20-step candidate experiment, add `--steps 20` when generating and
submitting the plan. The step count is part of its hash. That mode resumes from
checkpoint 19, requires a newly saved checkpoint 20, and persists only checkpoint
20 with the logs and metadata. The 20-minute training/resume budget and 30-minute
function limit stay the same; selecting more steps does not extend either limit.

For the separate aligned experiment, use `--method sft-aligned --steps 100` in both
plan generation and submission. Follow the exact binary bundle and all-row runtime
proof requirements in [training preparation](ledgerpay-training.md#explicit-aligned-sft-experiment).
Aligned planning requires optional `datasets==5.0.1` to read and verify the actual
Arrow files; it never accepts a manifest as a substitute. The method, source code,
every shard, recipe, and step count are hashed into the reviewed plan. A failed
runtime prefix or label proof prevents training. Completed artifacts additionally
contain `alignment-proof.json` and `alignment-manifest.json`. The same private
2 GiB artifact cap, single container, no retries, and credits-only billing checks apply.
Aligned100 retains its 1,200-second inner budget, 1,500-second subprocess deadline,
and 1,800-second function cap. The explicit `--method sft-aligned --steps 500`
experiment instead shares 4,800 seconds across preflight, all-row proof, training,
and replay; its subprocess deadline is 5,100 seconds and function cap is 5,400
seconds, with a 600-second startup cap. Both choices use the existing pinned Halo
image and H200 resources. The shared policy lives in `training_preflight.py`.
Aligned500 requires a $20 credit and usage reserve and credits active beyond the
full startup/execution window. These are prospective limits, not measured spending
or a claim that the longer run has completed.

If the initial aligned100 or aligned500 training phase succeeds but its required
replay fails, the backend independently rehashes and commits the curated initial
checkpoint to `<run-name>-recovery-artifacts`, with checkpoint99 or checkpoint499,
respectively, when available. This directory
has incomplete-resume metadata and cannot pass the completed-export gate. Diagnostic
logs stay in `<run-name>-failure-artifacts`. Both directories together must fit the
same reviewed 2 GiB storage allowance; no model cache is preserved. A failed copy
removes only its own partial output. A fully copied recovery directory is retained
if the subsequent commit reports an error, so evidence is not discarded.

The default method is `sft`. Select `--method offline-grpo` during both plan generation and
submission for the separate RL experiment. The method is hashed with its input data and recipe,
and the controller uses stock Halo's offline entrypoint without generating or scoring new
completions. Its data check requires at least ten informative groups and keeps flat groups in
the source bundle for provenance; Halo drops them under the required recipe setting.
GPU RL compatibility and results remain unverified until an actual reviewed run succeeds.

Without a billing record, this command remains usable and reports
`credits_only_ready: false`. Once all billing checks are verified, generate
a new plan with the same command plus:

```bash
  --workspace dylanmoraes1502 \
  --billing-evidence /absolute/private/path/modal-billing-evidence.json
```

The plan includes and hashes that record. Submission re-reads it, checks
freshness and compares the full reviewed plan before importing the Modal SDK.
An invalid, stale or missing record prevents execution. The worker checks
freshness and any known credit expiry again before starting training. Unknown
expiry can lead to an interrupted run, and does not bypass the other checks.

The job requests one H200, 8 CPU cores, 128 GiB RAM and 512 GiB ephemeral disk.
CPU and RAM requests are also set as hard limits. The function execution timeout
is 1,800 seconds; startup has a separate 600-second timeout. There are no input
retries, only one concurrent container, and no warm pool or deployed endpoint.
The runner allows at most 1,200 seconds total for training and resume; its outer
process is limited to 1,500 seconds. Scheduling, builds and startup are separate
from that execution budget.

The job checks for at least 180 GiB of free local disk. The existing runner
also rejects FUSE and network scratch filesystems and checks for at least
96 GiB available RAM, a suitable GPU, the pinned model and valid data.

At the [Modal prices](https://modal.com/pricing) checked on 6 December 2026,
30 minutes of the requested resources is approximately $3.195: H200 at
$0.001386/second, CPU at $0.0000131/core/second and memory at
$0.00000222/GiB/second. Build, startup, idle time, storage and network charges
can add to this estimate. It is not an account spending cap. Use the account's
[budget controls](https://modal.com/docs/guide/budgets) before execution.

## Submit after review

Install the Modal SDK in the interpreter that runs this module, or invoke it
through an isolated tool environment. The adapter's offline SDK contract check
used Modal 1.7.0; the training image needs no SDK or dependency upgrades. Use
Modal Image Builder 2025.06 or newer, as required by
[Halo's Modal guide](modal.md).

Run the same command without `--dry-run`, adding the reviewed hash:

```bash
python -m competition.ledgerpay.modal_smoke \
  --bundle /absolute/path/to/reviewed-bundle \
  --run-name ledgerpay-gemma-smoke-01 \
  --volume ledgerpay-private-smoke \
  --workspace dylanmoraes1502 \
  --billing-evidence /absolute/private/path/modal-billing-evidence.json \
  --expected-plan-sha256 REVIEWED_PLAN_SHA256
```

Submission creates a transient App and, if missing, a workspace Volume v2 with
the given name. Modal Volumes are workspace resources: keep the workspace and
its members appropriate for private work. The adapter shares or publishes no
Volume, model, dataset or endpoint. No region is forced; H200 placement follows
Modal's available capacity, independent of the participant's India timezone.

Training, downloads, temporary files and checkpoints stay on local ephemeral
disk under `/tmp/ledgerpay-smoke`. After both training and resume pass, the worker
copies only the runner's `complete-artifacts` directory into the Volume, adds
the reviewed plan and explicitly commits before returning. A run name already
on the Volume, including a prior failure directory, is rejected.

If the runner or artifact validation fails, the job still fails. The worker
commits a separate `<run-name>-failure-artifacts` directory with allowlisted
metadata and the last complete lines of `train.log` and `resume.log`, capped
at 384 KiB each and 1 MiB total. It copies no failed checkpoints, caches,
datasets or raw metadata. It redacts configured HF, Modal, OpenRouter, OpenAI
and White Circle credential values, bearer credentials, URL queries and URL
userinfo. It also prints a short sanitized tail in Modal logs. The original
exception payload is suppressed so it cannot bypass redaction. If diagnostics
cannot be committed, the job remains failed and the application logs report
the diagnostic error type. This path never retries training automatically.

Retrieve a completed run with the
[Volume CLI](https://modal.com/docs/cli/latest/volume):

```bash
modal volume ls ledgerpay-private-smoke /
mkdir -p ./ledgerpay-smoke-download
modal volume get ledgerpay-private-smoke /ledgerpay-gemma-smoke-01 ./ledgerpay-smoke-download
```

The durable directory contains the completed attention-LoRA checkpoint and
resume state, config, training and resume logs, metadata and the Modal plan.
The model download cache and initial training scratch are never copied.
Checkpoint merging, serving, held-out comparisons and publication remain
separate steps after inspecting this evidence.

## Use the separately frozen compositional final evaluation

Choose the candidate using training, validation and development data before invoking this final
benchmark. Do not use either the observed historical evaluation or the new final gold to select or
change the candidate. Preserve historical results and use a new output/run directory.

The existing defaults remain the historical `legacy-v2` evaluation and checkpoint-20 export.
The new path requires the explicit `--benchmark ledgerpay-compositional-v1` selection. It scores
the same ordered pool of 72 unique cases at each inference seed 71001, 71002 and 71003:
216 case-evaluations per model. The cases were generated as three fixed blocks of 24, concatenated
in original fixture-seed order for every inference pass. The committed case freeze receipt is
`competition/artifacts/ledgerpay-compositional-v1/freeze-manifest.json`. Its source hashes, exact
case/fixture bytes and manifest digest must match; a newly generated replacement manifest is refused.
Family labels, expected answers and evaluator fixtures are never included in model conversations.
The separately frozen `execution-protocol.json` in the same artifact directory binds the exact
ordered 72-case pool and three-pass execution. Supply it explicitly as `execution_protocol.json`
in the bundle. It supersedes execution multiplicity only. The original freeze's
`maximum_action_attempts_per_model: 216` remains byte-exact and describes the historical original
single-pass budget; it is not silently reinterpreted as the new execution budget.

The new bundle contains `COMPOSITIONAL_PACKAGE_FILES` from `modal_evaluate.py`, all three frozen
final files, the prospective `execution_protocol.json`, and both existing `regression/` files. The canary is fixed to the original 24 anatomy
questions from `cais/mmlu` revision `c30699e8356da336a370243923dbaf21066bb9fe`, with question-file
SHA-256 `04928cd431f3264b702a0483f5548913d4075266660eb793b49522ea116c96cd`.
Both models answer these same 24 unique questions at the three new seeds. Report 24 unique questions
and 72 episodes per model; these are not 72 independent questions or a full MMLU evaluation.

The candidate must be a standalone stock-merged aligned SFT checkpoint. Its reviewed export must
identify `method: sft-aligned`, the actual source run and an integer `expected_step` of 100 or 500.
The completed checkpoint must have that same step. Include all four training sidecars: metadata,
executed recipe, alignment runtime proof and alignment manifest. The shared validator checks the completed train/resume commands, case-disjoint splits,
pinned tokenizer/template identities and actual native completion-label proof. The export plan also
pins that validator's source bytes. Generate the export and evaluation plans after integrating the
final serving code; a stale validator hash is rejected. The executed recipe, training metadata,
checkpoint directory and arithmetic report must agree on the approved step. Resume must name
the immediately preceding checkpoint, 99 or 499. A dry plan without an export review records
`expected_checkpoint_step: null` and remains unready; it cannot infer a 500-step candidate.

Before choosing that candidate, run the existing model-blind TRAIN-only development pair with
`--purpose training_family_development_only --candidate-method sft-aligned` and a freshly source-frozen
development bundle. This evaluates the same 36 development cases at seed 61001, accepts only the
reviewed aligned checkpoint 100 or 500, and remains explicitly non-final. Its bundle contains no final
manifest, fixtures, execution protocol or canary. Omitting the candidate flag preserves the existing
checkpoint-20 development default. Candidate provenance selection and benchmark selection are separate.

Review a new paired plan using the existing billing and exact-plan-hash workflow:

```bash
python -m competition.ledgerpay.modal_evaluate \
  --benchmark ledgerpay-compositional-v1 --candidate-method sft-aligned \
  --bundle /tmp/ledgerpay-final-inputs --run-name chosen-final-evaluation \
  --model-volume ledgerpay-private-exports --model-run chosen-aligned-export \
  --output-volume ledgerpay-private-evaluations \
  --export-review /tmp/chosen-aligned-export-provenance.json --dry-run
```

The paired runner preserves the existing sequential server lifecycle, pinned base revision,
standalone merged checkpoint checks and server identity checks. Generation remains temperature zero,
768 output tokens and the same seed for each base/trained pair. It retains all six investigation
reports with 72 cases each, all per-case failures, raw traces and per-seed comparison points.
Every model has three complete passes over the same data: 216 episodes over 72 unique cases.
The investigation budget is at most 648 requests per model; the canary adds at most 72, for
720 total attempts per model. The existing single-container resource
and global runtime limits still apply. A dry run performs no model, account or GPU calls. Failed final runs preserve complete JSON
reports, available identities and inventories under a fixed allowlist, with SHA-256 receipts, a
10 MB per-report cap and the existing total artifact cap. Over-limit files are reported as unavailable
and never truncated into apparently valid JSON. A partial run stays incomplete and is not retried
automatically.

To score one already-served endpoint with the same frozen cases and canary, use this standalone
command after selecting the candidate:

```bash
python -m competition.ledgerpay.serve_evaluate score \
  --benchmark ledgerpay-compositional-v1 \
  --frozen-eval-manifest /tmp/ledgerpay-final-inputs/frozen_eval_manifest.json \
  --execution-protocol /tmp/ledgerpay-final-inputs/execution_protocol.json \
  --regression-jsonl /tmp/ledgerpay-final-inputs/regression/questions.jsonl \
  --base-url http://127.0.0.1:19001/v1 --model ledgerpay-trained \
  --output /tmp/ledgerpay-final-single-model
```

This command launches no server or training job. It retains all 216 case-evaluations over the same
72 unique cases, plus the canary episodes,
including protocol/transport failures. Endpoint and weight provenance are explicitly unverified;
it does not replace the paired runner's server identity and checkpoint verification. For a permitted
authenticated endpoint, pass only the credential variable name with `--api-key-env`.
