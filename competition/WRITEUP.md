# LedgerPay payment investigations

Draft for review. No Halo-trained checkpoint or model improvement is claimed.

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
LoRA with rank 16. Configuration preparation and CPU checks have run; Halo configuration loading,
GPU training, exact resume, adapter export and serving remain unverified.

The [training guide](../human-docs/ledgerpay-training.md) describes the candidate workflow and
its resource assumptions. Machine and local artifact checks fail when required evidence is missing.
They do not certify that a model was trained or that it can be served.

## Results

Current measurements are engineering diagnostics and scorer calibration. Historical artifacts
retain the earlier protocol's failures. The newer protocol and case mix are different, so those
runs do not form a before-and-after model comparison.

The final result requires a Halo-trained checkpoint and base/trained evaluation on identical
case contracts, generation settings and at least three seeds. Those comparison fields remain empty
in the submission manifest.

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
checkpoint was served. The final comparison must verify that identity separately.

## Platforms used

OpenRouter serves hosted Gemma diagnostics and candidate generation. Its request traces retain
generation settings, returned model identifiers, token usage and provider-reported cost.

White Circle hosts separate, metadata-scoped policies. Live calibration checked known safe and
unsafe examples. Account default conditions were not changed. Scoring an offline dataset does not
establish that a model was optimized with those rewards; a Halo RL run is still required for that claim.

Hugging Face provides the public base model. A private Modal runner prepares a bounded H200
training and resume check using the pinned stock Halo image. Its input review, resource limits
and artifact inventory have offline coverage. Smoke attempt outcomes are recorded in the private
artifacts; training results remain pending. No public artifact upload has occurred.

## Limits and release work

The incidents are synthetic and do not establish production reliability. Fees are expressed in the
same asset units as their leg. Chain conflicts use conservative handling. White Circle calibration
covers the listed fictional examples; its accuracy in production remains unmeasured.

The public release still needs a verified checkpoint, dataset and model cards, matched evaluation,
a public Hugging Face Space or Lovable writeup, the required X post and the final public-fork commit.
Publication follows participant review.
