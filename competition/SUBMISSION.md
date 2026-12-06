# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: openrouter, modal, white-circle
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

The first matched result regressed from 12/72 base to 8/72 trained payment diagnoses.
A private SFT candidate completed training and checkpoint
resume on an H200. Actual Halo collator checks passed for every stored SFT row, including padding.
A CPU export and serving identity checks passed. The three matched 24-case batches and their
negative results are retained in `competition/artifacts/ledgerpay-evaluation20-r4`.
These are one pass over distinct cases, not three repeats of one fixed dataset.
The historical pilot remains in
`competition/artifacts/ledgerpay-hosted`. Current diagnostics, reward collection and preparation
checks are in `competition/artifacts/ledgerpay-preparation-v2`. New training, label and export
evidence is in `competition/artifacts/ledgerpay-sft20`,
`competition/artifacts/ledgerpay-collator-proof` and `competition/artifacts/ledgerpay-export20`.
A separate fresh-base two-step offline GRPO/resume smoke used the stored canonical-plus-White-Circle
rewards, with positive finite gradients. Its evidence is in `competition/artifacts/ledgerpay-modal-rl-smoke-01`;
it is not the primary SFT candidate or a measured quality gain. The manifest records the SFT regression.
A separate training-family diagnostic improved from 11/36 to 20/36; it is not a final score.
The replacement compositional test was frozen before revised training and remains unscored.
The replacement candidate has completed training and resume; task scoring remains pending.

## How to reproduce

```bash
python -m competition.ledgerpay evaluate --count 24 --seed 0
```

This runs the CPU rules baseline. `human-docs/ledgerpay-reproduction.md` gives the existing
one-model scorer, three seeds, pinned downloads, stock adapter merge and matched serving flags.
Anonymous artifact access remains unverified while the assets are private.

## Platforms used

OpenRouter served hosted diagnostics and candidate generation; its usage and cost reports are
retained in the artifact summaries. White Circle scored fictional trajectories under separate,
metadata-scoped policies; its stored rewards were then used by the separate Halo offline GRPO smoke.
Modal ran stock-Halo training/resume, CPU collator verification and structural export, with
failures and outcomes retained in artifacts. Hugging Face provides the public base model and
stores the preparation dataset and SFT candidate privately at recorded revisions.
The RL checkpoint and static writeup draft are also stored privately on Hugging Face.
No model, dataset or writeup has been publicly released.

## What it builds on

Halo's existing trainers and the model named in the manifest. Participant confirmation of any
additional published work reused remains pending.

## Limits

The incidents are synthetic. Production payment reliability is unverified, and the first candidate
does not meet the measured-improvement requirement. It is not yet judge-accessible; public release
and final review remain pending. The primary 20-step SFT candidate was selected before scoring held-out families.

## Acknowledgment

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
