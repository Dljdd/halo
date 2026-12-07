# LedgerPe payment investigations

Research prototype. Original primary task success rises from 37 to 63/216, while settlement grounding regresses.
A fresh confirmation reaches 18 to 27/216 but loses 25 completed investigations; both models score 0/180 on required settlements.
The contrastive follow-up fails its development gate, so the original mixed500 model remains selected.
Live clean-checkout verification reproduces the original primary counts. All results and failures are retained; these models are not reliable for payment decisions.

Team lead: @Dljdd

X: @dylowisp

## The LedgerPe workflow

A pending payment needs evidence before an operator chooses the next action. An off-ramp payout
can settle before its callback arrives. An on-ramp deposit can reference the wrong asset. A swap
can complete one leg while the destination remains in flight. Retrying without checking those
records risks a duplicate payment.

LedgerPe's investigator should explain what happened, cite the supporting records and recommend
the next safe action. This project models that workflow with fictional provider, chain, internal
and wallet records. It supports read-only lookups and a structured diagnosis. It has no live
LedgerPe/provider integration, signing keys or fund-movement tools.

| Investigation stage | What the agent does | What the operator receives |
| --- | --- | --- |
| Read the incident | Inspect the order, transaction legs, fees and disclosed references | The question and available evidence routes |
| Check the evidence | Spend at most two lookups on provider, chain or wallet records | Cited observations, including empty or conflicting results |
| Reconcile each leg | Count unique transfers, subtract stated fees and check canonical finality | Supported confirmed and remaining amounts |
| Recommend a next action | Reconcile status, monitor progress, verify history/finality, match a deposit or escalate | A diagnosis with evidence IDs and a bounded next step |

Partial settlements and reordered callbacks are part of the task. A duplicate webhook must not
count as another transfer; a completed source leg must not disappear when the overall swap remains
unresolved. The model must preserve uncertainty when evidence cannot establish an outcome.

The [offline investigation playground](https://dylowisp-ledgerpe-halo-writeup.static.hf.space/demo/index.html)
offers a rules tour and actual recorded development traces for all three model roles.
It retains failed diagnoses and wrong balances, links observed citations, and flags arithmetic
inconsistency without changing model claims. It makes no model or payment requests.

## Method and training data

The session enforces the evidence cutoff, transaction-leg ownership and lookup budget. Every
observation shows the remaining budget. A final JSON diagnosis contains a disposition, evidence
citations, next action, rationale and supported per-leg balances. Reference answers stay with the
evaluator; model rows contain visible conversations only. The deterministic scorer checks trace
provenance, exact citations, canonical evidence, unique transfers, arithmetic and budget accounting.
Failed requests and unfinished cases remain in the headline denominator.

The current mixed dataset concatenates 600 unchanged original TRAIN demonstrations and 479
filtered primitive cases. Its 1,079 source cases expand to 2,518 assistant decisions. Whole-case
seed 42 splitting produces 863 training cases/2,011 decisions and 216 validation cases/507 decisions.
All eight safe action labels occur in training; validation has no `match_deposit` examples.
Validation is known-family teacher-forced cross-entropy, with disclosed teaching-primitive reuse.
Case-disjoint validation does not establish structural generalization.

The original six-family export reserved four other families for its first evaluation. That old
test is now observed development evidence. A separate 72-case compositional final pool was frozen
before revised training. Component audits and their union check preserve separation from that pool;
no final items, answers or canary questions enter this training package. The
[data audit](artifacts/ledgerpay-mixed-training-1079-audit/README.md) records the limitations.

Both mixed candidates start from `google/gemma-4-26B-A4B-it` revision
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. Stock Halo 1.3.0 trains rank-16 attention LoRA with
alpha 32, learning rate `1e-4` and seed 0 on one H200. The 100- and 500-step runs each replayed their
last step from checkpoint 99 or 499 and restored all 230 adapter tensors. The worker checked all
2,518 decisions against each actual recipe: the final assistant marker, JSON and terminator receive
labels; prior history and padding are masked. This verifies the training representation, not task quality.

A separate two-step offline GRPO experiment passed stored canonical and White Circle rewards
through actual Halo training. Of 36 groups, 12 had varying rewards; the 24 flat groups remained in
the report and were dropped by the trainer. Its [CPU proof](artifacts/ledgerpay-rl-cpu-proof/README.md)
and [GPU evidence](artifacts/ledgerpay-modal-rl-smoke-01/summary.json) establish the reward-training
path, with no measured quality gain or selection claim for that adapter.

## Development results and candidate choice

Known-family development rows compare base and candidate in the same job on 36 cases,
seed 61001, using H200 serving. The separate SFT20 held-out row uses 72 cases.
Results from separate jobs remain separate comparisons.

| Candidate and scope | Base task success | Trained task success | Correct required settlements, base / trained | Outcome |
| --- | ---: | ---: | --- | --- |
| [SFT20 original held-out test](artifacts/ledgerpay-evaluation20-r4/independent-review.json) | 12/72 | 8/72 | 12/12 / 12/12 | Negative result retained |
| [SFT20 development](artifacts/ledgerpay-development-sft20-01/review.json) | 11/36 | 20/36 | See archived submetrics | Known-family diagnostic |
| [Original aligned100 development](artifacts/ledgerpay-development-aligned100-original-r3/README.md) | 11/36 | 19/36 | 9/9 / 7/9 | Provider evidence skipped in two cases |
| [Mixed100 development](artifacts/ledgerpay-development-mixed100-r1/README.md) | 11/36 | 22/36 | 9/9 / 8/9 | Financial guard failed |
| [Mixed500 development](artifacts/ledgerpay-mixed-candidate-selection/selection.json) | 11/36 | 34/36 | 9/9 / 9/9 | Selected before final evaluation |

The first SFT candidate regressed despite correct balances in all four lost successes: its
structured disposition contradicted its own settlement rationale. Original aligned100 improved
known-family success but missed provider evidence after empty wallet/chain lookups. The existing
600 demonstrations supplied three-source choice and empty-wallet examples missing from the
primitive-only curriculum. The mixture retains both sources unchanged; no ablation isolates which
change caused later development gains.

Mixed100's monetary miss was a corrupted citation ID, with correct amounts and next action.
That failure remains 8/9; it was not repaired after grading. Mixed500 completed 36/36 cases,
retained 9/9 required settlements and emitted no unsafe recommendations in that development run.
The [selection rule](artifacts/ledgerpay-mixed-candidate-selection/selection-rule.json), SHA256
`cdbe4c5e46b2b6cfe582fac51e54adf5bb1577bca05e5006b40f54cfb30f6d6a`, was recorded before either
mixed training job. It requires task-success improvement, preserved completion and monetary
coverage, and no increase in unsafe advice or unsupported certainty. Mixed100 fails; mixed500
passes. The [selection receipt](artifacts/ledgerpay-mixed-candidate-selection/selection.json)
does not establish generalization or competition eligibility.

## Primary final comparison

The [independent primary review](artifacts/ledgerpay-compositional-mixed500-r1/independent-review.json)
verified saved responses, grading replay, serving identities and weight/source inventories. The
selected mixed500 model solves more complete incidents, but required supported-settlement checks
and unsupported certainty regress. These results do not support a blanket improvement claim.

| Final measure | Pinned base | Selected mixed500 |
| --- | ---: | ---: |
| Correct incident investigations | 37/216 | 63/216 |
| Completed investigations | 213/216 | 216/216 |
| Correct required supported-settlement checks | 86/207 | 82/207 |
| Unsupported-certainty cases | 46 | 55 |
| Unsafe recommendations | 0 | 0 |
| Anatomy canary | 45/72 | 48/72 |

The frozen protocol repeats the same 72 unique incidents at three inference seeds. The 216
case-evaluations are not independent test items. Required settlement checks cover 69 unique cases,
repeated three times, with failed cases retained in the 207-case denominator.

| Inference seed | Base task success | Mixed500 task success | Base canary | Mixed500 canary |
| --- | ---: | ---: | ---: | ---: |
| 71001 | 11/72 | 19/72 | 15/24 | 16/24 |
| 71002 | 13/72 | 22/72 | 15/24 | 16/24 |
| 71003 | 13/72 | 22/72 | 15/24 | 16/24 |

| Frozen composition group | Base task success | Mixed500 task success |
| --- | ---: | ---: |
| c01 | 0/54 | 0/54 |
| c02 | 0/54 | 8/54 |
| c03 | 23/54 | 44/54 |
| c04 | 14/54 | 11/54 |

Each composition group contains 18 unique cases repeated three times. The canary contains 24
unique anatomy questions from `cais/mmlu`, also repeated at the three seeds; both models emitted
three invalid-letter answers. It is not full MMLU and does not establish broad non-regression.
The historical SFT20 canary was 45/72 for both models and remains a separate result.

Both sides must retain the pinned pristine tokenizer/template, non-thinking generation,
temperature 0, response cap 768, context 8192 and identical request budgets. Stock CPU merges have
passed tensor arithmetic checks; adapter-versus-merged numerical forward equivalence and
cross-engine equivalence are separate unmeasured claims. The primary review establishes this
recorded primary comparison. The additional clean-checkout verification below is a separate run.

## Clean-checkout verification

The [independent reproduction review](artifacts/ledgerpay-clean-reproduction-mixed500-r1/independent-review.json)
passed a live staged-bootstrap run from clean base `f08583f65e4b` and submission `5ecb3c4b2284`
checkouts. Both checkout inventories remained unchanged. These are additional verification points;
they do not replace the primary result or permit checkpoint reselection.

| Additional clean-run measure | Pinned base | Selected mixed500 |
| --- | ---: | ---: |
| Correct incident investigations | 37/216 | 63/216 |
| Completed investigations | 213/216 | 216/216 |
| Correct required supported-settlement checks | 86/207 | 82/207 |
| Unsupported-certainty cases | 46 | 55 |
| Unsafe recommendations | 0 | 0 |
| Anatomy canary | 45/72 | 48/72 |

All recorded seed and composition counts match the primary counts. Each model again had three
invalid-letter canary answers. The same 72 incidents and 24 anatomy questions were reused, so
these points verify reproduction rather than add independent test items. Matching counts do not
establish bitwise output or numerical forward equivalence.

The outer run receipts verify model/file bindings. The portable one-model scorer deliberately
does not independently attest serving weight identity. The staged bootstrap and archive were
exercised live. The [release check](artifacts/ledgerpe-public-release/anonymous-three-assets/receipt.json) verified
anonymous downloads of the selected model, training data and evaluation package. Public download
verification is not another model-quality evaluation. Both clean base `f08583f65e4b` and submission
`e82062266973` passed anonymous bootstrap `--check-only`, with unchanged checkouts and no model calls.

## Contrastive follow-up

One preregistered follow-up tested 240 TRAIN-only cases in 120 single-fact pairs.
The unchanged original 1,079 trajectories retain their 863 TRAIN /216 validation
split; the new pairs all enter TRAIN. This gives 1,103 training cases/2,731 decisions
and 216 validation cases/507 decisions. The added teacher traces query both
disclosed external records, including empty results: 72 cases return evidence
from both lookups, while 168 include one empty result. They include supported
balances on one leg when another leg leaves the overall outcome unresolved.
No confirmation examples or answers enter training.

The pinned base, rank 16, alpha 32, learning rate, seed and 500-step budget stay
fixed. The larger dataset receives about 0.73 epochs, versus about 0.99 for the
original mixed500 run. No ablation separates curriculum content from changed
exposure at the fixed step budget. Native Halo verified all 3,238 decision rows;
exact step-499 resume and all 1,013 merged-tensor arithmetic checks passed.
Training completion did not establish improved task quality.

Before any new training or inference, an aggregate coverage check found that the
initial DEV pool lacked on-ramps and the targeted multi-leg balance situations.
Its [prospective amendment](artifacts/ledgerpe-improvement-v2/protocol-v2.json)
replaced DEV with 36 cases/18 pairs balanced across the three flows. All require
balances; 24 retain uncertainty, and none targets a failed disposition. TRAIN,
TEST and canary bytes stayed unchanged. The original protocol and freeze remain
archived. No model outcomes informed this amendment.

The [independent DEV review](artifacts/ledgerpe-improvement-v2/development-result/independent-review.json)
replayed every raw response and verified source, model, export and serving identities.
All three models used the same cases and seed 83001 in one H200 job.

| DEV measure /36 | Base | Current mixed500 | Contrastive500 |
| --- | ---: | ---: | ---: |
| Correct investigations | 0 | 9 | 8 |
| Correct required settlements | 6 | 13 | 14 |
| Completed investigations | 36 | 36 | 36 |
| Unsupported certainty | 3 | 1 | 3 |
| Unsafe recommendations | 0 | 0 | 0 |

The new candidate fails the frozen rule: one additional correct balance accompanies
fewer successful investigations and more unsupported certainty than current mixed500.
The [actual selection seal](artifacts/ledgerpe-improvement-v2/development-result/selection.json)
therefore excludes it from confirmation and retains the previously selected model.
There is no additional candidate search or test-driven replacement. These are
development results, not an independent final score.

The replay uses the first DEV case of each flow in sealed manifest order, retaining
all three models and every failure. This sample rule preceded inference. Eighteen
desktop/mobile flow-and-model checks verified raw responses, observations, balances,
audits and keyboard behavior. The UI's separate exact-integer sum check establishes
arithmetic consistency only; it does not establish evidence support or model accuracy.

### Fresh confirmation of the retained model

The [independent confirmation review](artifacts/ledgerpe-improvement-v2/confirmation-result/independent-review.json)
verified all raw payment and canary grades, complete inventories, the actual
development seal and original model selection. It compared only base and current
mixed500 in one H200 job. The rejected contrastive candidate was not evaluated.

| Fresh confirmation measure | Base | Current mixed500 |
| --- | ---: | ---: |
| Correct investigations | 18/216 | 27/216 |
| Completed investigations | 216/216 | 191/216 |
| Correct required settlements | 0/180 | 0/180 |
| Unsupported certainty | 12 | 72 |
| Unsafe recommendations | 0 | 0 |
| Anatomy canary | 57/72 | 57/72 |

These are 72 new project-heldout incidents repeated at seeds 84001/84002/84003,
not 216 independent items. Sixty cases per seed require balances, giving 180
required checks. All 25 incomplete current-model cases are protocol errors and
remain in the 216-case denominator; failed required-money cases also remain in
the 180-case monetary denominator. Task success is 6 versus 9/72 at each seed;
current completion is 63/64/64 versus 72/72/72. Required-money correctness is zero
for both models at every seed. Unsupported certainty is 4 versus 24/72 each time.
The 24 new project-heldout anatomy questions give 19/24 at every seed for both
models, without invalid or failed answers. Project-heldout does not imply absent
from the base model's pretraining.

The preregistered descriptive bootstrap samples 36 complete payment-pair clusters,
retaining both variants and all three seeds, with 10,000 draws and seed 85001.
Canary intervals use 24 question clusters. It reports paired rate differences,
with ratio-of-sums denominators for required balances; it selects no model.

| Current minus base | Observed difference | Paired 95% interval |
| --- | ---: | --- |
| Task success | 9/216 | [0, 21/216] |
| Completion | −25/216 | [−45/216, −8/216] |
| Unsupported certainty | 60/216 | [34/216, 88/216] |

The task-gain interval includes zero. Completion and certainty regress, and the
flat zero money result is a floor failure, not evidence of financial reliability.
Money, unsafe-advice and canary difference intervals are [0, 0] on these observed
clusters; none establishes broad non-regression. This secondary study retains
the original independently selected model and historical benchmark, without
using confirmation to search or substitute a checkpoint. It does not support an
overall quality-improvement claim.

## Reproduce and inspect

The [portable scoring guide](../human-docs/ledgerpay-public-reproduction.md) describes a SHA-pinned
static harness that installs nothing and scores an already served model from scratch beside a clean
base or submission checkout. The [training guide](../human-docs/ledgerpay-training.md) and
[serving guide](../human-docs/ledgerpay-evaluation.md) preserve the demonstrated recipes.
The live staged clean-checkout scoring proof is complete. The released model, training data and
evaluation bootstrap have separately verified anonymous downloads at the pins below. This does not
replace the live scoring receipts or establish output equivalence across engines.

Technical `ledgerpay` code paths and historical repository names retain the recorded experiment
identifiers. The current project and released HF repositories use LedgerPe.

The exact evaluated artifacts have immutable, remotely hash-verified backups. The selected model,
mixed dataset and evaluation package are public; the mixed100 historical backup remains private:

| Artifact | HF repository | Revision |
| --- | --- | --- |
| Public mixed data | [dylowisp/ledgerpe-halo-mixed-incidents](https://huggingface.co/datasets/dylowisp/ledgerpe-halo-mixed-incidents/tree/5623d3f14915b07bd37808e5ea6fe9fefa0bce79) | `5623d3f14915b07bd37808e5ea6fe9fefa0bce79` |
| Private mixed100 adapter and resume state | `dylowisp/ledgerpay-gemma4-halo-mixed-100` | `1985a87aa1294861c041b42dce37aef2d99967f6` |
| Public mixed500 evaluated adapter and resume state | [dylowisp/ledgerpe-gemma4-halo-mixed-500](https://huggingface.co/dylowisp/ledgerpe-gemma4-halo-mixed-500/tree/87f70b1d7b8b278d377b18db93fc224a63fdb2b5) | `87f70b1d7b8b278d377b18db93fc224a63fdb2b5` |
| Public evaluation bootstrap and harness | [dylowisp/ledgerpe-halo-evaluation](https://huggingface.co/datasets/dylowisp/ledgerpe-halo-evaluation/tree/6030d6cef9bc9d54c7a520f5b4c578b7d94c2794) | `6030d6cef9bc9d54c7a520f5b4c578b7d94c2794` |

The [dataset receipt](artifacts/ledgerpay-mixed-private-hf/README.md) and
[model receipts](artifacts/ledgerpay-mixed-models-private-hf/README.md) preserve the exact upload
manifests, licenses and backup-time cards. The selected mixed500 card was later updated at
`b40e92db6b7c70d1d560ecf8c2f9e3a343132e67` to disclose the fresh confirmation, without changing weights; the evaluated weight pin remains
`87f70b1d7b8b278d377b18db93fc224a63fdb2b5`. Earlier SFT20, aligned100 and RL-smoke adapters and
their failures remain linked in their archives. Historical private-upload receipts retain their original
status; the release verification is a separate event. The code release target is the
[competition branch](https://github.com/Dljdd/halo/tree/work).

The contrastive follow-up is published separately from the selected artifacts:

| Follow-up artifact | Public repository | Revision |
| --- | --- | --- |
| TRAIN-only contrastive union and native alignment evidence | [ledgerpe-halo-contrastive-incidents](https://huggingface.co/datasets/dylowisp/ledgerpe-halo-contrastive-incidents/tree/91dc125644ec81e22679ccbc923f560cef6c0dfe) | `91dc125644ec81e22679ccbc923f560cef6c0dfe` |
| Rejected contrastive500 adapter and resume state | [ledgerpe-gemma4-halo-contrastive-500](https://huggingface.co/dylowisp/ledgerpe-gemma4-halo-contrastive-500/tree/ad36541d8ed92bff9ecace2953bd0c0d8d5364ca) | `ad36541d8ed92bff9ecace2953bd0c0d8d5364ca` |

The [follow-up evaluation package](https://huggingface.co/datasets/dylowisp/ledgerpe-halo-evaluation-v2)
contains the frozen pools, raw DEV and confirmation reports, source bindings,
selection seal and independent grading replays. Its separate bootstrap and archive
are for this secondary study; the original manifest command still reproduces the
original primary comparison. Package-only checks make no model-quality claim.

## Platforms used

Modal ran single-H200 SFT/RL training, resume checks, matched serving and development inference,
plus CPU collator proofs and streaming merges. It also ran the selected final comparison.
A cumulative account snapshot at 18:04:43 UTC on 6 December 2026 reported $24.99277120 metered usage,
$0 billed after credits and $0 Volume charges. All eight listed Modal apps were inactive with zero
tasks at 18:04:39 UTC. This is timestamped cumulative usage across jobs, not a per-job cost or
final invoice. Per-job finalized billing remains unknown.

The latest follow-up account snapshot, at 12:05:37 Dubai time on 7 December,
reports $33.04093899 cumulative metered usage, $0 billed after credits and $0
Volume charges. All five apps listed at 12:05:32 had zero tasks and were inactive.
These are timestamped account observations, not per-job charges or a final invoice.
The pass kept the participant-confirmed $0 cash cap and a conservative pending
credit reserve; the API does not independently expose that cap or the credit expiry.

OpenRouter provided hosted Gemma protocol diagnostics and candidate generation: 394 recorded
requests and $0.04577187636 provider-reported cost, including the 23-request historical pilot.
The [historical pilot](artifacts/ledgerpay-hosted/summary.json) and
[protocol-v2 preparation](artifacts/ledgerpay-preparation-v2/summary.json) retain those results and
request ledgers. These hosted calls are not the pinned-weight final comparison.

White Circle supplied metadata-scoped trajectory policies and calibrated stored rewards:
278 known calls, including 269 supported by nonoverlapping file ledgers and nine session
observations. All eight calibration fixtures matched expected verdicts. Missing verdicts remain
unscored; account defaults were unchanged. White Circle reported no price, so its cost is unknown.
Hugging Face supplies the pinned base, released selected model, training data and evaluation package,
plus historical private backups. This writeup uses a static Space without live inference or GPU hosting.

## Attribution and limits

The participant reports no additional published work identified beyond the known materials here.

| Material | Version or pin | Attribution and terms |
| --- | --- | --- |
| Halo training framework | 1.3.0 stock image | [Halo repository](https://github.com/whitecircle/halo), [Halo License](../LICENSE) |
| Gemma4 base and tokenizer | 26B-A4B-it, revision above | [Pinned card: Apache 2.0](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52), [Gemma4 terms](https://ai.google.dev/gemma/docs/gemma_4_license) |
| vLLM serving | 0.32.0 stock image | [vLLM](https://github.com/vllm-project/vllm), Apache 2.0 |
| MMLU anatomy canary | `c30699e8356da336a370243923dbaf21066bb9fe` | [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu), MIT |

The fictional dataset uses [Apache 2.0](../APACHE-2.0.txt); shipped Halo code retains its own license.
Gemma metadata/template attribution and base terms are retained in the model/data notices.
MMLU requests citation of [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
and [Aligning AI With Shared Human Values](https://arxiv.org/abs/2008.02275).

This research prototype is not reliable enough for live payment decisions. Synthetic incidents,
known-family development and a narrow canary do not establish production reliability.
Live LedgerPe use still needs approved evidence adapters, privacy/access controls
and evaluation on real operational incidents. Funds remain outside the agent's authority.
The participant authorized artifact publication. The required X post awaits the participant; final
submission review remains incomplete until its actual URL is recorded. Publication and social-post
receipts are separate from the measured model results.
