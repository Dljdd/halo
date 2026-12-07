---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
language:
- en
datasets:
- dylowisp/ledgerpe-halo-mixed-incidents
tags:
- halo-competition
- trained-with-halo
- lora
- sft
- gemma
---

# LedgerPe mixed Gemma 500-step attention adapter

## Later prospective confirmation: substantial regressions

**The original task-success gain does not establish reliable payment reconciliation.**
A later frozen prospective confirmation evaluated this same public adapter against
its pinned base. Task-success episodes increased, but completion and unsupported
certainty regressed substantially; neither arm passed any required supported
settlement check. These results do not support production payment use.

| Prospective confirmation | Base | This unchanged adapter |
|---|---:|---:|
| Task-success episodes | 18/216 | 27/216 |
| Completed episodes | 216/216 | 191/216 |
| Correct required supported settlements | 0/180 | 0/180 |
| Unsupported certainty (lower is better) | 12/216 | 72/216 |
| Unsafe recommendations | 0/216 | 0/216 |
| Anatomy canary correct | 57/72 | 57/72 |

All 25 incomplete adapter episodes were protocol errors and remain in the
216-episode denominator. The supported-settlement metric checks both reported
amounts and their canonical supporting evidence; it is not an arithmetic-only
score. Both canary arms had zero invalid or absent answer letters.
All three confirmation points are retained below; each cell gives base → adapter.

| Inference seed | Task success | Completed | Supported settlements | Unsupported certainty | Canary correct |
|---|---:|---:|---:|---:|---:|
| 84001 | 6/72 → 9/72 | 72/72 → 63/72 | 0/60 → 0/60 | 4/72 → 24/72 | 19/24 → 19/24 |
| 84002 | 6/72 → 9/72 | 72/72 → 64/72 | 0/60 → 0/60 | 4/72 → 24/72 | 19/24 → 19/24 |
| 84003 | 6/72 → 9/72 | 72/72 → 64/72 | 0/60 → 0/60 | 4/72 → 24/72 | 19/24 → 19/24 |

These are 72 unique fictional payment incidents in 36 counterfactual pairs,
repeated under three inference seeds, not 216 independent items. The anatomy
canary contains 24 unique questions repeated three times, not 72 independent
questions or a broad capability assessment. This prospective benchmark is
separate from the original primary benchmark; their counts must not be pooled.

A new experimental candidate failed its preregistered DEV gate and was excluded
from confirmation. It did not replace this public model. The historical primary
**37/216 → 63/216** task result and its disclosed regressions remain below;
this later evidence does not overwrite or reselect that measurement.

Evidence: [independent DEV review](https://github.com/Dljdd/halo/blob/work/competition/artifacts/ledgerpe-improvement-v2/development-result/independent-review.json),
SHA256 `808e138a0ab6b42b11ad2be723f68a296ecb96b10362fd2549c1d784e2505f9c`; and
[independent confirmation review](https://github.com/Dljdd/halo/blob/work/competition/artifacts/ledgerpe-improvement-v2/confirmation-result/independent-review.json),
SHA256 `f3cf99e4ecf027e84e93cfe7837e2e59182152364c7d61850f38b666857ff08f`.
The immutable evaluated weight revision remains `87f70b1d7b8b278d377b18db93fc224a63fdb2b5`.
This disclosure changes README documentation only; no weight, tokenizer, source,
training-state or license file changes.


Trained with Halo (https://github.com/whitecircle/halo).
Prepared for the White Circle Halo Competition.

This public repository contains a completed fresh-base 500-step aligned SFT adapter
and its full saved resume state. The base is `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
It does not continue an earlier adapter. Primary task success is measured below;
required-settlement correctness and unsupported-certainty guards regress.

## Verified primary result and separate live reproduction

The selected mixed500 candidate improves task success from **37/216 to 63/216**.
Two guards regress: correct required settlements fall from **86/207 to 82/207**,
and unsupported certainty rises from **46/216 to 55/216**. This is a narrow task
result, not broad model-quality or non-regression evidence.

| Measurement | Base | Mixed500 |
|---|---:|---:|
| Task-success episodes | 37/216 | 63/216 |
| Completed episodes | 213/216 | 216/216 |
| Correct required settlements | 86/207 | 82/207 |
| Unsupported certainty (lower is better) | 46/216 | 55/216 |
| Unsafe recommendations | 0/216 | 0/216 |
| Anatomy canary correct | 45/72 | 48/72 |

The payment denominator contains 72 unique fictional incidents repeated at three
inference seeds, not 216 independent test items. Base task successes are 11, 13,
and 13; mixed500 successes are 19, 22, and 22. All three base protocol failures
remain in the denominator; the trained run has no incomplete payment episodes.
The canary contains 24 unique anatomy questions repeated three times, with three
invalid answers per model. It is not full MMLU or a broad capability check.

The independent review replays raw grading and verifies frozen source, input,
serving identity and arithmetic provenance. Its SHA256 is
`0e15360961c4566486f535c86c30705380d8b11203bf36da1fee0155e64edd0a`.
The durable review is `competition/artifacts/ledgerpay-compositional-mixed500-r1/independent-review.json`
in the competition code. A separate live clean-checkout run of the staged archive and bootstrap also passed
independent review, SHA256
`45c307ed6ccb5ca741c06260fee74a4338b2046cc0f217c34d1a8eb38e540196`.
Its additional points reproduce the counts above. They remain separate from the
primary results and were not used for candidate reselection or to replace the
primary measurement. Anonymous retrieval of the pinned selected assets passed the separate verification described below.

## Recorded training and scope

The executed recipe uses bf16, learning rate `1e-4`, seed 0 and rank-16 attention
LoRA on `q_proj`, `k_proj`, `v_proj` and `o_proj`. The controller completed
500 steps, resumed checkpoint 499, restored 230 adapter tensors and
required a fresh checkpoint 500. Recorded controller wall time is
1568.925281 seconds. The final training loss is
0.00045820511877536774; validation loss is 0.003552383743226528.
These are known-family teacher-forced cross-entropy measurements, with disclosed
teaching-primitive reuse. They do not establish task accuracy or generalization.

The GPU worker's isolated CPU verifier passed all 2,518 decision rows against
the exact executed GPU recipe: 2,011 training and 507 validation decisions.
Native loss owns the final assistant marker/prefill, JSON and terminator, while
prior history and padding are masked. The CPU-only parsing override belongs to
that verifier; the executed training recipe has bf16 and no `use_cpu` override.

## Exact dataset and checkpoint

The public training dataset is pinned to
[dylowisp/ledgerpe-halo-mixed-incidents@5623d3f14915b07bd37808e5ea6fe9fefa0bce79](https://huggingface.co/datasets/dylowisp/ledgerpe-halo-mixed-incidents/tree/5623d3f14915b07bd37808e5ea6fe9fefa0bce79).
Its unchanged legacy 600 and primitive 479 sources form 1,079 fictional incidents.
Whole-case seed42 splitting gives 863 training cases and 216 validation cases.
Validation lacks `match_deposit` and is not structurally independent. Dataset paths:

- `runtime/source-trajectories.jsonl`: exact visible source SHA256 `7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f`.
- `runtime/aligned-dataset/`: saved train/test DatasetDict; test is training validation.
- `runtime/alignment-manifest.json`: runtime split/tokenizer manifest.
- `provenance/case-split-manifest.json`: original whole-case IDs and source-line hashes.
- `runtime/gemma-smoke.yaml`: input template; the actual executed config is preserved
  here as `training-evidence/smoke.yaml`.

Runtime bundle inventory SHA256 is `a9e4d545c391fe2dc27b06562135d34258aa9a59e7426df209880f16176b56fa`. No evaluator reference-fixture
path is asserted: this mixed dataset ships visible TRAIN sources, not hidden
training fixtures. No final benchmark items or answers are included.

The adapter/tokenizer/processor/trainer/optimizer/scheduler/RNG checkpoint files
remain at repository root. The original checkpoint README is preserved in
[training-evidence/original-checkpoint-README.md](training-evidence/original-checkpoint-README.md).
Strict sidecars, checkpoint inventory, sanitized review, dataset upload receipt
and bound dataset manifest are in [training-evidence/](training-evidence/).
The supplied template records training representation. Matched inference must
retain the pinned pristine base tokenizer/template and non-thinking production
conditions consistently across base and trained models.

This remains an adapter and resume-state backup with no base weights. The primary
comparison served a stock CPU-merged checkpoint, with 115 adapted projections and
898 untouched tensors checked bitwise against the pinned base and saved adapter.
Those tensor checks do not establish adapter-versus-merged forward/logit equivalence
or bitwise training-resume equivalence. The original experiment adapter revision
is `87f70b1d7b8b278d377b18db93fc224a63fdb2b5`; this card update changes no checkpoint
or resume file. See [NOTICE.txt](NOTICE.txt),
[license notices](licenses/), the
[base-model terms](https://ai.google.dev/gemma/docs/gemma_4_license), and the
[pinned base repository](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52).

## Participant and reused work

Participant X: **@dylowisp**. The participant reports no additional published work
identified beyond the known materials listed here. Dependencies include
[Halo](https://github.com/whitecircle/halo), the [pinned Gemma4 base and tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52),
PyTorch, Hugging Face Transformers/TRL/PEFT/Datasets, [vLLM](https://github.com/vllm-project/vllm)
and the [MMLU anatomy source](https://huggingface.co/datasets/cais/mmlu).
The original Halo/Apache texts remain included here; the evaluation package
retains the MMLU MIT text and citation notices.
The [Gemma model terms](https://ai.google.dev/gemma/docs/gemma_4_license) continue to apply. Hugging Face and Modal supply
storage and compute. These dependencies are not claimed as original work.

## Current public repositories and unchanged pins

- [LedgerPe selected adapter](https://huggingface.co/dylowisp/ledgerpe-gemma4-halo-mixed-500)
- [LedgerPe training dataset](https://huggingface.co/datasets/dylowisp/ledgerpe-halo-mixed-incidents)
- [LedgerPe evaluation package](https://huggingface.co/datasets/dylowisp/ledgerpe-halo-evaluation)

These three selected repositories are public. Anonymous retrieval and the two
check-only bootstrap runs passed for the immutable snapshots described below.
Only the current README display and links change. Evaluated model weights remain
at revision `87f70b1d7b8b278d377b18db93fc224a63fdb2b5`, training data at
`5623d3f14915b07bd37808e5ea6fe9fefa0bce79`, and evaluation technical files at
`6030d6cef9bc9d54c7a520f5b4c578b7d94c2794`. Main-branch README revisions may advance.
Historical artifact paths and frozen metadata retain their original `ledgerpay`
identifiers. The evaluation ZIP, bindings, source, fixtures, model/checkpoint and
dataset bytes are unchanged by the rename and these README-only updates.

## Anonymous verification receipt

Anonymous checks passed for the pinned selected asset snapshots in the
[verification receipt](https://github.com/Dljdd/halo/blob/work/competition/artifacts/ledgerpe-public-release/anonymous-three-assets/receipt.json),
SHA256 `736f0d5adf238880d85a3cb6cef012175daacdb7cf4c4123c9b62b87d1d41f8c`.
The receipt covers **100 file records and 13 LFS metadata entries** across three
public repositories, including both model revisions. One bounded adapter body was
fully downloaded and hashed; this does not claim every large LFS body was fetched.
No Authorization headers or credential environment values were used.

The staged bootstrap `048e8cd4…` and evaluation archive `3345a417…` also passed
anonymous `run --check-only` checks from clean Halo base `f08583f6…` and submission
`e8206226…` checkouts. Both checkouts remained unchanged. These checks validate
retrieval, pinned bytes and frozen-input preparation; they make **no model-quality
calls**, request no GPU and do not rerun or replace the measured comparison.
The immutable weight/data/evaluation revisions above remain the verified pins;
current main-branch README wording may advance independently.
