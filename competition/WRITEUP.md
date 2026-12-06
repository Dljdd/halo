# LedgerPay payment investigations

Draft for review. The first Halo-trained candidate regressed in the matched evaluation. All artifacts remain private.

Team lead: @Dljdd

## Problem

A pending internal status does not establish whether a payment failed. Provider acceptance,
destination settlement, fees, chain finality and delayed webhooks can disagree. An investigator
needs to identify what the available records establish and recommend the next check without
creating a duplicate payment.

This project evaluates that read-only investigation workflow for fictional on-ramps, off-ramps
and swaps. It provides evidence lookups and a final diagnosis, with no payment execution tools.

## Method

Each case discloses transaction legs, initial evidence and record identifiers. A session owns
the evidence cutoff and lookup budget. The model sees the remaining budget after every lookup.
The same conversation builder produces live requests and supervised demonstrations.

A diagnosis contains a disposition, evidence citations, next action, rationale and supported
per-leg balances. The expected net amount is the leg's gross amount minus its stated fee.
The deterministic scorer checks canonical evidence, unique transfers, arithmetic, finality,
trace provenance and budget accounting. It has access to reference answers; the model does not.

White Circle separately checks unsupported terminal claims, unsafe duplicate-payment advice and
fabricated or contradictory evidence. Its policies target assistant messages and tool arguments.
Missing verdicts and service failures are marked unscored.

## Data

The generator uses fictional assets, networks, identifiers, amounts and evidence. It includes
missing callbacks, confirmed rejection, gas shortfalls, swap progress, partial settlement,
fees, duplicated or reordered webhooks, conflicting histories and chain reorgs. Some monetary
and event histories are inconsistent, so recognizing a family is insufficient to answer correctly.

Training uses six causal families. Evaluation reserves contradictory status, unmatched deposits,
chain reorgs and fee-adjusted settlement as four whole families. The export keeps reference answers
separate from model inputs and records source and file hashes. An evidence-only rules policy
generates the supervised demonstrations.

Offline GRPO collection uses one fixed, visible decision history for each group. Every candidate
completion is one assistant action. Environment observations stay in the prompt because stock
Halo trains every token of an offline completion. Candidate rewards combine canonical task success
with an optional White Circle score. The collector retains flat groups for inspection and records
failed or omitted groups explicitly.

## Training status

The candidate model is `google/gemma-4-26B-A4B-it`, pinned to revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. Candidate SFT and offline GRPO recipes use attention
LoRA with rank 16, alpha 32 and dropout 0.05. A two-step SFT smoke run completed on an H200 and
replayed its last step from checkpoint one. A separate 20-step candidate then completed and replayed
step twenty from checkpoint nineteen. The saved adapter, optimizer, scheduler and RNG files pass
structural checks, and the resume logs record restoration of all 230 attention adapter tensors.
This resume check does not establish bitwise equivalence.

The 600 demonstrations split into 540 training and 60 validation rows. The actual Halo collator
checked every row and a ragged batch: all 1,400 assistant actions, including lookup and final
actions, retain labels; system, user and padding tokens do not. The final recorded training loss is
0.46749764680862427 and validation loss is 0.4095572829246521. These losses concern training families
and do not establish performance on held-out payment families.

The candidate is backed up privately at `dylowisp/ledgerpay-gemma4-halo`, revision
`6f8f43ba85e9a566a2c102bb64b9492deaae1c80`. Before evaluating, stock Halo merged its adapters into
the pinned base on CPU. Complete shard hashes and structural checks passed for 1,013 tensors.
The merged weights remain on a private Modal Volume; successful export alone does not establish
serving correctness. This merge also preserves the model's shared K/V attention behavior, which
requires more care than loading its raw attention adapters into an inference server.

See the [training evidence](artifacts/ledgerpay-sft20/summary.json),
[actual collator proof](artifacts/ledgerpay-collator-proof/result.json) and
[export evidence](artifacts/ledgerpay-export20/summary.json). The first export attempt rejected
Modal's mount-root alias before merging. The corrected check trusts that explicit root alias
while rejecting symlinks and escapes beneath it; the retry succeeded.

The [training guide](../human-docs/ledgerpay-training.md) describes the candidate workflow and
its resource assumptions. Machine and local artifact checks fail when required evidence is missing.
They do not certify that a model was trained or that it can be served.

### Separate reward-training smoke

A separate fresh-base adapter completed two offline GRPO steps and resumed from checkpoint one
on an H200. It is not the primary SFT candidate. The objective uses stored canonical task rewards
plus 0.25 times the White Circle audit score, with DAPO and quantile-normalized advantages.
Of 36 collected groups, 12 have varying rewards: five vary on canonical success and seven only
on the audit score. Stock Halo drops the 24 flat groups for training. Its fixed split retains
11 informative training groups and one validation group.

The [actual CPU preparation proof](artifacts/ledgerpay-rl-cpu-proof/README.md) checks all 108
candidates, the real split, advantages, token boundaries and collator masks. It reports zero
truncation or ownership mismatches. The CPU-only proof explicitly selects CPU argument validation;
the executed GPU recipe keeps bf16 and has no CPU override. Both optimizer steps recorded finite
losses and positive gradient norms. The [GPU evidence](artifacts/ledgerpay-modal-rl-smoke-01/summary.json)
retains the original and resumed logs separately. Wall time was 350.811024 seconds. This establishes
that stored audit rewards reached an actual Halo training run, not improved model quality.

The complete checkpoint is private at `dylowisp/ledgerpay-gemma4-halo-rl-smoke`, revision
`6015b2fd973a4d45b1e28d807708169347b1bf47`, with remote file digests verified.

## Results

Current measurements are engineering diagnostics and scorer calibration. Historical artifacts
retain the earlier protocol's failures. The newer protocol and case mix are different, so those
runs do not form a before-and-after model comparison.

The 20-step candidate was selected before scoring the held-out families. Its completed matched
comparison is negative: base success is 12/72 and trained success is 8/72. This candidate does not
meet the post-training track's requirement for measured improvement.

| Seed | Base payment diagnoses | Trained payment diagnoses | Base canary | Trained canary |
|---|---:|---:|---:|---:|
| 101 | 3/24 | 2/24 | 15/24 | 15/24 |
| 202 | 4/24 | 2/24 | 15/24 | 15/24 |
| 303 | 5/24 | 4/24 | 15/24 | 15/24 |

All four lost successes had correct required balances and reconciliation actions, but the trained
model labeled the payment failed while its rationale described settlement. Incident completion
was 72/72 for the base and 71/72 for the trained model. Required settlement summaries were correct
in all 12 applicable cases for both. The canary totals are 45/72 for each, with three invalid-letter
episodes each; those are separate from the one incomplete trained payment investigation.

The [complete reports and independent replay](artifacts/ledgerpay-evaluation20-r4/evidence.json)
retain every case and request. Both servers passed identity checks and stopped cleanly. Model-file
hashes, base revision, tokenizer, dtype and generation settings were checked. Numerical equivalence
of the live PEFT model and CPU-merged model was not separately measured.

The serving comparison uses seeds 101, 202 and 303, with 24 distinct frozen payment cases per seed.
This is one pass over 72 unique cases, not three fixed-data repeats; the manifest leaves
`result.repeats` empty. Both
models use the same pinned tokenizer, nonthinking template, temperature zero, 768-token response
limit and request budget. Failures remain in the denominator. A separate canary uses the first
24 anatomy test questions from `cais/mmlu`, revision
`c30699e8356da336a370243923dbaf21066bb9fe`, repeated at the same three seeds. It is a narrow
regression check with 24 unique questions, not full MMLU or 72 independent questions.

The old test is now an observed development result. Any changed candidate needs a new prospective
test frozen before training. A training-data audit found narrow action/flow coverage and a four-token
difference between teacher and production generation prefixes. These motivate new experiments;
they do not establish the cause of the regression. The original negative result remains recorded.

A separate training-family diagnostic at seed 61001 scored 11/36 for the base and 20/36
for the same trained checkpoint. Both raw reports replay exactly through the unchanged scorer.
This single development pair is not a final result and does not establish generalization.
Its [reports and review](artifacts/ledgerpay-development-sft20-01/review.json) remain separate.
An untouched 72-case compositional benchmark was frozen before revised training; its
[freeze and independent review](artifacts/ledgerpay-compositional-v1/freeze-manifest.json)
contain no model scores.

## Reproduction

From the repository root, in the appropriate Python or Halo container:

```bash
python -m unittest discover -s competition/ledgerpay/tests
python -m competition.ledgerpay export --count 600 --seed 0 --output /tmp/ledgerpay-halo/data
python -m competition.ledgerpay evaluate --policy rules --count 24 --seed 101
```

To evaluate an actual served base model or trained checkpoint, provide its model alias and use
the same command for each side:

```bash
python -m competition.ledgerpay evaluate --policy model \
  --base-url http://127.0.0.1:19001/v1 --model "$MODEL_ALIAS" \
  --count 24 --seed 101 --request-limit 72 --output /tmp/ledgerpay-halo/evaluation.json
```

Repeat with seeds 202 and 303. Hosted provider aliases do not establish that the exact pinned
checkpoint was served. The [bounded serving guide](../human-docs/ledgerpay-evaluation.md)
describes the model identity, complete shard hashes, tokenizer and frozen-case checks for the
matched comparison.

## Platforms used

OpenRouter serves hosted Gemma diagnostics and candidate generation. Its request traces retain
generation settings, returned model identifiers, token usage and provider-reported cost.
The protocol-v2 preparation used 371 requests and $0.04406583658 in reported cost. The historical
pilot adds 23 requests and $0.00170603978, for 394 recorded requests and $0.04577187636 total.

White Circle hosts separate, metadata-scoped policies. Live calibration checked known safe and
unsafe examples. Account default conditions were not changed. Scoring an offline dataset does not
alone establish model training; the separate RL smoke above used those stored rewards in Halo.
The request ledger supports 269 nonoverlapping requests from files and nine additional session
observations, for 278 known calls. Eight calibration fixtures matched their expected verdicts.
White Circle did not report a price or cost; its cost remains unknown.

Hugging Face provides the public base model and stores the preparation dataset privately at
`dylowisp/ledgerpay-halo-incidents`, revision `90afbef169f8d8665c27ef5c2199167fffa60baa`.
The uploaded file hashes match the Hub's remote digests. Frozen evaluation fixtures match the
three existing diagnostic contracts. Hidden lookup stores and references remain evaluator-only data.

Modal ran the two-step SFT smoke, the 20-step SFT candidate, the separate two-step RL smoke and their
resume checks on one H200 per job,
plus the actual collator proof and streaming merge on CPU. One earlier request was rejected for
insufficient ephemeral disk, and the first merge attempt stopped at its source-path check.
The successful smoke runtime was 367.823447 seconds, including model loading, training and resume.

At 11:19:33 UTC on 6 December 2026, the cumulative account summary reported $5.51365047 metered
usage and $0 billed after credit and network-allowance adjustments. That snapshot includes several
jobs and is not a per-job comparison cost. Usage is bounded by the workspace's $200 usage
limit and the participant-confirmed $0 spend limit. No public artifact upload has occurred.

The pinned image also passed 239 LedgerPay tests, Ruff and formatting checks. The first broader
convention run mixed current checkout tests with the image's older core sources and stopped at
collection; its [source comparison and logs](artifacts/ledgerpay-halo-cpu-checks-6b9819e6/summary.json)
are retained. It is not a passing convention check. Training and serving use the pinned image's
stock code; this project does not modify Halo's core.

Third-party materials are the pinned Gemma base, stock Halo 1.3.0 and vLLM 0.32.0 images, and the
MIT-licensed MMLU anatomy questions. The canary manifest records source and transformation hashes.
MMLU is described in [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300);
its dataset card also requests citation of [Aligning AI With Shared Human Values](https://arxiv.org/abs/2008.02275).

## Limits and release work

The incidents are synthetic and do not establish production reliability. Fees are expressed in the
same asset units as their leg. Chain conflicts use conservative handling. White Circle calibration
covers the listed fictional examples; its accuracy in production remains unmeasured.

The public release still needs matched evaluation, reviewed dataset and model cards,
a public Hugging Face Space or Lovable writeup, the required X post and the final public-fork commit.
Publication follows participant review.
