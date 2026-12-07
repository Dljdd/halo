---
pretty_name: LedgerPe contrastive fictional payment investigations
language:
- en
license: apache-2.0
task_categories:
- text-generation
size_categories:
- 1K<n<10K
tags:
- synthetic
- finance
- halo-competition
- sft
- gemma
configs:
- config_name: aligned-decisions
  default: true
  data_files:
  - split: train
    path: runtime/aligned-dataset/train/data-*.arrow
  - split: test
    path: runtime/aligned-dataset/test/data-*.arrow
---

# LedgerPe contrastive fictional payment investigations

This package contains invented on-ramp, off-ramp and swap investigations. It has
no real customer records. The unchanged original 1,079 trajectories are followed
by 240 TRAIN-only cases in 120 single-fact pairs. The supplement teaches two
material lookups and preservation of a supported balance on one payment leg
when another leg leaves the overall outcome unresolved.

| Saved split | Cases | Decision rows |
| --- | ---: | ---: |
| train | 1,103 | 2,731 |
| test (training validation) | 216 | 507 |
| Total | 1,319 | 3,238 |

The original seed-42 split of 863 TRAIN and 216 validation cases is unchanged.
Every new pair stays in TRAIN. Validation remains known-family and teacher-forced;
it does not establish structural generalization. Reused teaching primitives in
the original source mean the case count is not a count of independent causal tasks.
The separately frozen prospective DEV, TEST and canary examples are absent.

## Exact runtime

Load `runtime/aligned-dataset` with `datasets.load_from_disk`. Each row contains
only `prompt`: visible history followed by its final target action. Stock Halo
supervises the final assistant marker, prefill, JSON and terminator while masking
prior history and padding. The actual CPU proof and training worker both checked
all 3,238 rows. The runtime bundle includes the exact source, split manifest,
recipe template, aligned Gemma template and seven small helpers.

Combined source SHA256:
`7b3f44905d0ac24b226edf9ab64ddfa5729940f5608ffc33340776ce64eaa5f3`.
Original source SHA256:
`7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f`.
Runtime inventory SHA256:
`c8b179f4e081c57ea87401f29049d10964242a3a604921eb33a5bf0b18a85559`.

`contrastive-train-only/` contains supplemental trajectories, independent expected
fixtures, pair membership, coverage and the schema-2 partition extension. Fixture
labels and pair metadata are provenance, not model inputs or extra splits.
The union preserves the original source bytes as its exact prefix.

## Executed training and limits

This experimental study has not selected a replacement for the published mixed500
model. Selection and publication decisions depend on the prospective comparisons
described in the writeup.

One fresh-base 500-step SFT run completed with exact checkpoint-499 resume and a
fresh step-500 checkpoint. It used `google/gemma-4-26B-A4B-it` revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, rank-16 attention LoRA, alpha 32,
learning rate `1e-4`, seed 0, bf16, sequence length 4,096, batch size 1 and gradient
accumulation 4. This is about 0.73 TRAIN epochs at the fixed step budget.
Training completion and low training loss do not establish improved task quality.
See the public writeup for measured outcomes, including negative results.

## Reproduce and attribution

Source and generation instructions:
https://github.com/Dljdd/halo/blob/work/human-docs/ledgerpe-contrastive-training.md

The original published training dataset remains:
https://huggingface.co/datasets/dylowisp/ledgerpe-halo-mixed-incidents/tree/5623d3f14915b07bd37808e5ea6fe9fefa0bce79

Writeup: https://huggingface.co/spaces/dylowisp/ledgerpe-halo-writeup

Fictional records use Apache 2.0. Shipped Halo code retains the Halo License.
See `licenses/`, `NOTICE.txt`, `NOTICE-original.txt` and the
[Gemma 4 terms](https://ai.google.dev/gemma/docs/gemma_4_license).
No checkpoint weights, credentials, billing information, final test examples or
canary questions are included.
