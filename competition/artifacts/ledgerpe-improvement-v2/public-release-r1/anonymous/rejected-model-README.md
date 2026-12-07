---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- en
datasets:
- dylowisp/ledgerpe-halo-contrastive-incidents
tags:
- halo-competition
- trained-with-halo
- lora
- sft
- gemma
---

# LedgerPe contrastive Gemma 500-step attention adapter

Trained with [Halo](https://github.com/whitecircle/halo) for fictional on-ramp,
off-ramp and swap investigations. This experimental adapter is not a selected
replacement for the published mixed500 model. The prospective comparison and
selection outcome are reported in the
[writeup](https://huggingface.co/spaces/dylowisp/ledgerpe-halo-writeup).
Training completion alone establishes no quality improvement.

## Development outcome: not selected

The independently replayed development comparison used the same 36 cases and
inference seed 83001 for base, published mixed500 and this candidate in one H200
job. All cases required supported balances; all failures remain in denominators.

| Measure /36 | Base | Published mixed500 | This candidate |
| --- | ---: | ---: | ---: |
| Correct investigations | 0 | 9 | 8 |
| Correct required settlements | 6 | 13 | 14 |
| Unsupported certainty | 3 | 1 | 3 |
| Completed investigations | 36 | 36 | 36 |
| Unsafe recommendations | 0 | 0 | 0 |

This candidate failed the frozen development rule: one additional correct balance
was accompanied by fewer correct investigations and more unsupported certainty.
The existing public model remains selected; this adapter is released as a
negative experimental result. It is excluded from the new confirmation test.
The actual pre-test selection seal SHA256 is
`d8582236a53fd45133198c811246f667c02dd8a55ec3b3072b7bcd822ea82034`;
independent DEV review SHA256 is
`808e138a0ab6b42b11ad2be723f68a296ecb96b10362fd2549c1d784e2505f9c`.
These are development results, not an independent final score.

## Executed method

One fresh-base SFT run used `google/gemma-4-26B-A4B-it` revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, bf16/SDPA, seed 0, learning rate
`1e-4`, rank-16 attention LoRA, alpha 32 and q/k/v/o projections. It completed
500 steps with exact checkpoint-499 resume and a fresh step-500 checkpoint.
All 230 adapter tensors were restored. Batch size 1, gradient accumulation 4 and
sequence length 4,096 yield about 0.73 epochs over 2,731 TRAIN decisions.

The curriculum preserves the original 1,079-case source and its 863 TRAIN /216
validation split, then adds 240 TRAIN-only cases in 120 single-fact pairs. This
produces 1,103 TRAIN cases/2,731 decisions and 216 validation cases/507 decisions.
The native Halo collator verified all 3,238 rows against the actual recipe:
the last assistant marker, prefill, JSON and terminator receive labels;
prior history and padding are masked. Validation is known-family teacher-forced
cross-entropy with teaching-primitive reuse, not independent generalization.

Combined source SHA256:
`7b3f44905d0ac24b226edf9ab64ddfa5729940f5608ffc33340776ce64eaa5f3`.
Runtime inventory:
`c8b179f4e081c57ea87401f29049d10964242a3a604921eb33a5bf0b18a85559`.
Checkpoint inventory:
`038f99fb1dbdc84112e67359f21d9e508d3745b67ead230ba45bf86e553adf9c`.

## Serving and evidence

This repository contains the exact adapter and full saved optimizer, scheduler,
RNG and trainer resume state, plus training tokenizer/template files. It contains
no base weights. The original checkpoint README is preserved under
`training-evidence/`. All 11 checkpoint files match their streamed remote hashes.

The study serving contract uses a **stock Halo CPU streaming merge**, followed by
the pinned pristine base tokenizer/template, non-thinking generation,
temperature 0, context 8,192, response cap 768 and a two-lookup investigation
budget. Direct vLLM LoRA serving and use of the training template are not
established as equivalent reproductions. In a Halo image:

```sh
halo run merge-peft-adapters --adapter_dir /absolute/path/to/this/adapter \
  --output_dir /absolute/path/to/merged --streaming \
  --base_revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --no-trust_remote_code
```

Use the pristine pinned base tokenizer/template for serving after the merge.
The actual export passed complete 1,013-tensor arithmetic checks: 115 adapted
projections and 898 untouched tensors. Full proof and base/index/source bindings
are in `merge-evidence/`; provenance SHA256 is
`b2745bf7bc661a13b6dfaca776e1278f57471bc348c6c8578d6e73085e13b9a8`.
These checks do not establish cross-engine forward equivalence or bitwise resume
equality. Success-path worker logs were not persisted by the export worker;
the complete arithmetic JSON proofs are retained.

## Scope and attribution

All records are invented. This is read-only research with no live LedgerPe or
provider integration, transaction signing, retrying or fund movement. Synthetic
evaluation and a narrow anatomy canary do not establish production reliability or
broad capability preservation. Raw failures and negative results remain in the
study report.

Participant: @dylowisp (GitHub @Dljdd). Reused work includes Halo, the pinned Gemma
base/tokenizer, vLLM and MMLU. See `NOTICE.txt`, `licenses/` and the
[Gemma 4 terms](https://ai.google.dev/gemma/docs/gemma_4_license).

Code: https://github.com/Dljdd/halo/tree/work

Training dataset: https://huggingface.co/datasets/dylowisp/ledgerpe-halo-contrastive-incidents
