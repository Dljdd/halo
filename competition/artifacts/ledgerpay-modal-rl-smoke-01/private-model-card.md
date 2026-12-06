---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: text-generation
tags:
- halo
- offline-grpo
- experimental
---

# LedgerPay offline GRPO smoke archive

Private archive of a separate two-step Halo offline GRPO experiment initialized
from the pinned Gemma base, with checkpoint-one resume to a fresh checkpoint two.
This adapter does not continue the primary SFT candidate. It is a training and
resume smoke proof, not a primary submission model or evidence of quality gain.

The complete stock checkpoint, including optimizer, scheduler and RNG state, is
under `checkpoint-2/`. The executed GPU recipe retains bf16 and contains no CPU
proof override. Stored rewards came from the collected synthetic training
trajectories; no generation or White Circle scoring calls ran during training.
No benchmark evaluation, merge or serving validation has been performed on this
RL adapter. See `training_provenance.json` for exact settings, metrics and hashes.

Only synthetic financial incidents were used. Do not use the smoke adapter for
live money movement or production decisions.
