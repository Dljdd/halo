# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: openrouter, modal
- Team lead: @Dljdd
- Development branch: work. The planned final public branch is work; final code has not been published.

## What changed and why

The project simulates payment investigations with bounded evidence lookups and canonical grading.
It covers partial settlement, fees, finality, reordered events and contradictory records.
Live requests and SFT demonstrations share an action protocol and conversation builder.
Whole incident families are reserved for evaluation. A separate payment-failure replay checks
callback, retry and restart defects.

Hosted diagnostics preserve failed cases, request traces and usage. White Circle policies are
calibrated before scoring offline candidate trajectories. Training preparation includes pinned
recipes, hardware and checkpoint checks, actual completion-label verification and bounded Modal runs.

## Result

No model improvement has been measured. A private SFT candidate completed training and checkpoint
resume on an H200. Actual Halo collator checks passed for every stored SFT row, including padding.
A CPU export passed structural checks; serving and the matched model comparison remain pending.
The historical pilot remains in
`competition/artifacts/ledgerpay-hosted`. Current diagnostics, reward collection and preparation
checks are in `competition/artifacts/ledgerpay-preparation-v2`. New training, label and export
evidence is in `competition/artifacts/ledgerpay-sft20`,
`competition/artifacts/ledgerpay-collator-proof` and `competition/artifacts/ledgerpay-export20`. The manifest's model-improvement fields remain empty.

## How to reproduce

```bash
python -m competition.ledgerpay evaluate --count 24 --seed 0
```

This runs the CPU rules baseline. The final model reproduce command is pending.
See `human-docs/ledgerpay.md` and `human-docs/ledgerpay-training.md` for data export, scoring,
training preparation and matched evaluation.

## Platforms used

OpenRouter served hosted diagnostics and candidate generation; its usage and cost reports are
retained in the artifact summaries. White Circle scored fictional trajectories under separate,
metadata-scoped policies. No Halo RL run has used those rewards yet.
Modal ran stock-Halo training/resume, CPU collator verification and structural export, with
failures and outcomes retained in artifacts. Hugging Face provides the public base model and
stores the preparation dataset and SFT candidate privately at recorded revisions.
No model, dataset or writeup has been publicly released.

## What it builds on

Halo's existing trainers and the model named in the manifest. Participant confirmation of any
additional published work reused remains pending.

## Limits

The incidents are synthetic. Production payment reliability, serving and matched model
improvement remain unverified. The private candidate is not yet judge-accessible; public release,
final candidate selection and final review remain pending.

## Acknowledgment

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
