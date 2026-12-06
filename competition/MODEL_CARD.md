---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- en
tags:
- halo-competition
- lora
---
# LedgerPay Gemma investigation adapter

Draft model card for the White Circle Halo Competition. The private candidate is
`dylowisp/ledgerpay-gemma4-halo`, revision `6f8f43ba85e9a566a2c102bb64b9492deaae1c80`.
Stock Halo 1.3.0 completed 20 SFT steps and replayed step twenty from checkpoint nineteen on
one H200. The matched comparison completed and regressed from 12/72 to 8/72 correct payment
diagnoses. This first candidate is retained privately as a negative result; public release remains pending.

## Base and training method

- Base model: `google/gemma-4-26B-A4B-it`.
- Base revision: `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- Method: text-attention LoRA supervised fine-tuning, rank 16, alpha 32, dropout 0.05.
- Model seed: 0; twenty optimizer steps, batch size one, gradient accumulation over four microbatches.
- Dataset: 600 fictional expert conversations, split into 540 training and 60 validation rows.
- Dataset revision: `dylowisp/ledgerpay-halo-incidents@90afbef169f8d8665c27ef5c2199167fffa60baa`.
- Interface: the versioned JSON investigation protocol described in the project guide.

The [exact executed recipe](artifacts/ledgerpay-sft20/smoke.yaml), full compressed training and
resume logs, source hashes and checkpoint inventory are recorded in the
[training evidence](artifacts/ledgerpay-sft20/summary.json). The run took 419.89335 seconds,
including loading, preflight, training and resume. That duration does not measure inference speed.
The final train and validation losses are 0.46749764680862427 and 0.4095572829246521 respectively.
They concern training families and do not establish held-out task improvement.

All 600 rows passed the [actual Halo collator check](artifacts/ledgerpay-collator-proof/result.json).
Assistant actions and EOS remain supervised; system, user and padding tokens remain masked.
The resumed checkpoint has adapter, optimizer, scheduler and RNG state. The replay succeeded,
but bitwise equality was not tested. A separate fresh-base two-step offline GRPO/resume smoke
also completed with stored canonical and White Circle rewards and positive finite gradients.
Its private archive is `dylowisp/ledgerpay-gemma4-halo-rl-smoke`, revision
`6015b2fd973a4d45b1e28d807708169347b1bf47`. It is not this primary SFT candidate or a quality-gain claim.

## Loading and evaluation

Use stock Halo's streaming adapter merge with the pinned base revision before vLLM serving.
This model shares K/V projections, so generic raw-LoRA support does not by itself establish
equivalent execution. The CPU merge passed complete file and tensor checks; its weights remain
on a private Modal Volume. Both serving phases must use the same pinned tokenizer and
nonthinking template. See the [evaluation guide](../human-docs/ledgerpay-evaluation.md).

The matched comparison reserves four entire payment families and uses 24 cases at each of seeds
101, 202 and 303. The separate regression canary contains 24 unique MMLU anatomy questions,
repeated at those seeds. Payment success was 3, 4 and 5 out of 24 for the base versus 2, 2 and 4
for this adapter. The canary was 15/24 at every seed for both models. Its 24 repeated questions
do not establish preserved general capability. Incident completion was 72/72 versus 71/72.
Both servers passed identity checks; the complete reports retain every failure and regression.

## Intended use

The intended task is a read-only diagnosis of fictional payment incidents with bounded evidence
lookups. The model should cite observed evidence and report supported amounts and uncertainty.
It has no authorization to initiate, retry, refund or route a real payment.

## Required completion before publication

This candidate does not meet the track's measured-improvement requirement. A changed candidate
needs a fresh prospective test before training. The pinned base card declares Apache 2.0 and links its
[Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license). The base model's terms
continue to apply to the adapter and any merged checkpoint. Publication awaits participant review.

The adapter and dataset remain private until participant review.
