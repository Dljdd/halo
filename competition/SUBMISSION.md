# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @Dljdd
- Development branch: work. Final code has not been published.

## What changed and why

The project provides fictional payment incidents, bounded evidence lookups, a rules baseline and a canonical evaluator.
It exports SFT demonstrations and holds out incident families for evaluation.
A payment-failure replay harness checks seeded callback, retry and restart defects.
Model training and the separate trained failure-testing entry are pending.

## Result

No model improvement has been measured. CPU foundation checks are recorded in
`competition/artifacts/ledgerpay-foundation.json`.

## How to reproduce

```bash
python -m competition.ledgerpay evaluate --count 24 --seed 0
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

This runs the CPU rules baseline, not a model comparison. The final model reproduce command is pending.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
