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
recipes, hardware and checkpoint checks, a bounded stock-Halo smoke runner and a Modal adapter.

## Result

No model improvement has been measured. A bounded SFT smoke run and checkpoint resume succeeded;
serving and the final model comparison remain pending. The historical pilot remains in
`competition/artifacts/ledgerpay-hosted`. Current diagnostics, reward collection and preparation
checks are in `competition/artifacts/ledgerpay-preparation-v2`. They do not compare a pinned base
model with a Halo-trained checkpoint. The manifest's model-improvement fields remain empty.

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
Modal handles bounded stock-Halo smoke attempts, with outcomes recorded in artifacts.
Hugging Face provides the public base model and stores the preparation dataset privately.
No model, dataset or writeup has been publicly released.

## What it builds on

Halo's existing trainers and the model named in the manifest. Participant confirmation of any
additional published work reused remains pending.

## Limits

The incidents are synthetic. Production payment reliability, the final training candidate,
serving and matched model improvement remain unverified.

## Acknowledgment

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
