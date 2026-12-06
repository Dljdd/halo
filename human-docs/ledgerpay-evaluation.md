# Evaluate the private merged LedgerPay model

This driver prepares one private Modal job that serves the pinned base and
merged checkpoint sequentially on one H200. It compares the frozen payment
cases with identical model settings. An optional 24-question MMLU anatomy
canary checks behavior outside the payment task. Preparation and offline tests
do not establish that a model has been evaluated or improved.

## Review the inputs

Finish and inspect the [CPU export](ledgerpay-export.md) first. Download its
small `provenance.json`, which records complete merged-file hashes, training
step 20 and the pinned base revision. Keep the merged weights on the private
Modal Volume. This driver rejects incomplete provenance, a mismatched Volume
or run name, unsafe file paths and an unpinned model.

Prepare a regular input directory with exactly these files from the reviewed
checkout:

```text
competition/ledgerpay/__init__.py
competition/ledgerpay/domain.py
competition/ledgerpay/scenarios.py
competition/ledgerpay/investigation.py
competition/ledgerpay/baseline.py
competition/ledgerpay/evaluation.py
competition/ledgerpay/protocol.py
competition/ledgerpay/policy.py
competition/ledgerpay/hosted.py
competition/ledgerpay/datasets.py
competition/ledgerpay/training_preflight.py
competition/ledgerpay/serve_evaluate.py
frozen_eval_manifest.json
frozen_eval_cases.jsonl
frozen_eval_fixtures.jsonl
```

The frozen manifest must match both sibling data files. The runtime checks the
frozen payment cases, seeds and scoring contract. Do not upload the checkout,
credentials, Hub caches, checkpoints, training state or Halo modules. The
allowlist rejects symlinks, hidden paths, third-party Python imports, individual
files over 10 MB and a combined bundle over 16 MiB.

The optional canary adds only `regression/questions.jsonl` and
`regression/manifest.json`. The JSONL contains the first 24 published rows of
`cais/mmlu`, anatomy test, at revision
`c30699e8356da336a370243923dbaf21066bb9fe`. Each row keeps the question, four
choices and integer answer index from zero to three. Its stable identifier is
`cais/mmlu:anatomy:test:00000` through `cais/mmlu:anatomy:test:00023`.
The manifest records source and transformed hashes, selection, transformation
hash, license and citation. It must match `questions.jsonl`.

The source Parquet is 20,078 bytes. Its SHA256 is
`cb88f5920b67ab290dd23a825f8e3826d01d8f48d99ad4931a8b0003a952a211`.
The frozen questions SHA256 is
`04928cd431f3264b702a0483f5548913d4075266660eb793b49522ea116c96cd`.
The dataset card identifies the [MIT license](https://github.com/hendrycks/test/blob/master/LICENSE).
Cite [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
and the dataset card's requested [ETHICS paper](https://arxiv.org/abs/2008.02275).
These 24 questions cover one subject and cannot establish full MMLU performance. Repeating them
over three seeds does not create 72 independent questions.

## Review billing and the plan

Use the [manual credits-only record](ledgerpay-modal.md#record-the-credits-only-checks)
after export has finished. It must identify the token workspace, active
applicable credits, explicit `net_spend_limit_usd: 0`, no storage overage and
cleanup within 24 hours. Evaluation requires at least $20 in applicable credits
and remaining usage allowance, plus 64 GiB free account Volume storage headroom.
The record must be no more than an hour old. A known credit expiry must cover
the 10-minute startup and one-hour function timeout. Unknown expiry remains
explicitly unknown. This record is manual evidence, not provider API verification
or a guaranteed provider-side spending cap.

Generate a plan without importing Modal or making an account call:

```bash
python -m competition.ledgerpay.modal_evaluate \
  --bundle /absolute/path/to/reviewed-evaluation-inputs \
  --run-name ledgerpay-evaluation-20 \
  --model-volume ledgerpay-private-exports \
  --model-run ledgerpay-gemma-export-20 \
  --output-volume ledgerpay-private-evaluation \
  --workspace dylanmoraes1502 \
  --billing-evidence /absolute/private/path/modal-billing-evidence.json \
  --export-review /absolute/path/to/provenance.json \
  --dry-run > /tmp/ledgerpay-evaluation-plan.json
```

Missing billing or export evidence is allowed for preparation and makes
`evaluation_ready` false. Execution requires both. Inspect the complete plan
and SHA256, then run the same command without `--dry-run`, adding
`--expected-plan-sha256 REVIEWED_PLAN_SHA256`. Submission rechecks the source,
bundle bytes, export-review hash, resource settings and private Volume names.
It requires Modal SDK 1.7.0 locally. Authentication stays in secure environment
settings and is not passed into the remote job as a Secret.

## What runs and persists

The reviewed resource request is one H200, 8 CPU cores, 128 GiB RAM and 512 GiB
ephemeral disk. Execution timeout is 3,600 seconds, startup timeout 600 seconds,
retries zero and maximum container count one. The runtime deadline is 3,300
seconds; the wrapper allows 3,400 seconds before stopping the child process.
The worker rejects network or memory filesystems and requires 180 GiB free
local scratch before starting.

The image is pinned to
`public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`.
It contains vLLM 0.32.0 and Halo's serving patches, not the Halo training
package or stock environment evaluator. It provides `python3` without a `python`
executable, which Modal's function registration requires. The driver adds that
missing alias to the existing interpreter, then installs only Modal 1.7.0
as described in [Serving with vLLM](modal.md#serving-with-vllm), clears the
entrypoint, enables the server-info development route for private identity verification and preserves
`/opt/vllm_patches:/opt/nccl_compat` before `/inputs` in `PYTHONPATH`.
The NCCL compatibility namespace is the image's small pickle shim. No Halo or
TRL installation is added.

The merged-model Volume mounts read-only at `/merged`. A separate private
reports Volume mounts at `/reports`. The SDK's `/merged` mount alias is resolved
once; every descendant must remain inside that mount without another symlink.
The runtime verifies every merged file
against reviewed provenance and copies the model to local ephemeral disk.
Development routes, including server information, remain inside this single private job:
servers bind only loopback and no web endpoint is created. Base and trained phases use the same frozen cases
and seeds, and each server is stopped before the next one starts.

Only a runtime summary with `status: complete` and `comparison_complete: true`
permits durable success output. Regular JSON, JSONL, text and log reports plus
Modal provenance are capped at 2 GiB. The worker commits the reports explicitly;
model copies and download caches stay ephemeral. Existing run names are refused.
A caught failure removes this attempt's partial success directory and commits
bounded, sanitized metadata and log tails using the common diagnostics writer.
A provider hard kill can interrupt cleanup; an incomplete directory is not
evidence of a completed evaluation.

Review measured results before updating the submission. A completed CPU merge,
a healthy server and offline tests establish different properties from improved
payment accuracy or preserved general capability. Keep merged storage private
and remove temporary weights and reports within the reviewed retention period.
