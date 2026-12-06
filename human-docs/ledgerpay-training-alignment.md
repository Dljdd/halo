# Aligning training decisions with production prompts

The aligned path exports fictional training trajectories into case-grouped decision rows.
The recorded [mixed100](../competition/artifacts/ledgerpay-mixed-100/summary.json) and
[mixed500](../competition/artifacts/ledgerpay-mixed-500/summary.json) runs completed training
and final-step resume with this representation. The
[primary comparison](../competition/artifacts/ledgerpay-compositional-mixed500-r1/independent-review.json)
has task-count gains and financial/certainty regressions; it does not establish production reliability.
The original candidate and its negative benchmark remain separate evidence.

The pinned Gemma template renders a stored assistant JSON action immediately
after its model-role header. Its non-thinking generation prompt additionally
opens and closes an empty thought channel before the model generates JSON.
The original full-trajectory demonstrations therefore do not train that exact decision prefix.
Correct token ownership in the earlier mask proof does not establish matching
training and inference prefixes.

## Representation

[training_alignment.py](../competition/ledgerpay/training_alignment.py) validates
the visible protocol trace, splits complete cases deterministically, and then
expands each trajectory into one row per assistant decision. Every row contains
only the history available before that decision and its one target JSON action.
The original action content and earlier user/assistant messages stay unchanged.

The template transformation accepts only the pinned original template hash. It
adds the empty thought channel to a completed row's last assistant turn, while
leaving prior turns and the generation-prompt branch unchanged. Production
inference continues using the pinned original template with thinking disabled
for both the base and trained models.

[gemma-sft-aligned.yaml](../competition/ledgerpay/gemma-sft-aligned.yaml) uses
Halo's supported `chat_template`, `force_chat_template` and
`train_on_last_assistant_only` fields. Its assistant marker includes the complete
role and empty thought-channel prefix. Halo's native padded policy deliberately
supervises that final actor marker as well as the target JSON and terminator.
It requires a generated template file and a pre-split dataset. The bounded runner accepts it
through explicit `--method sft-aligned`; the [training guide](ledgerpay-training.md#explicit-aligned-sft-experiment)
owns its supported step counts, budgets and runtime proof requirements.

## Case grouping

After splitting source cases, expand each split separately and write one
Hugging Face `DatasetDict` with `train` and `test` through `save_to_disk`.
Point `dataset` at that directory and set `test_size: null`.

Halo loads that directory through `load_from_disk`. Its
[`_load_whole_dataset`](../halo/data/sources/loading.py) preserves the supplied
splits when `test_size` is null. A non-null value combines and re-splits them,
which could place earlier and later decisions from one case in different
splits. Validate case-ID disjointness both before saving and after the actual
Halo loader reads the binary Arrow dataset. File names and hashes alone do not
establish that semantic property.

## CPU proof before any training

Use every row of the actual pre-split training input with the pinned tokenizer/configuration,
alignment module and executed recipe. The proof needs the stock Halo image and no model
weights, GPU or credentials. A small diagnostic probe can test the mechanism but cannot
replace the all-row proof required for training.

For every selected decision, compare the original template's generation prompt
with the transformed template's text before the target JSON. Require byte and
token equality. Verify historical turns remain unchanged. Then use actual Halo
tokenization and `select_data_collator` with last-assistant-only loss; require
exactly the final actor marker, target JSON and terminator tokens to receive
labels. All earlier history, user observations and padding must stay masked.
Derive those boundaries independently from the pristine historical rendering
and the actor prefix, rather than from collator output. Count actor-marker,
JSON and terminator supervision separately. Exercise both a single-row batch and
a padding batch. Save and load the small `DatasetDict` through stock Halo, and
verify its case IDs, row counts and target actions survive without re-splitting.

The argument-parsing proof may explicitly select `use_cpu: true`. Record that
as a proof-only override, retain bf16 and hash the unchanged GPU recipe.
Each run requires its actual CPU proof result; local unit tests do not establish Halo collator
or GPU compatibility. The recorded mixed runs checked all 2,518 rows, with their actual recipe
hashes and proof results retained in their training archives.

The first CPU attempt incorrectly required the final actor marker to be masked
and failed that assertion. The native `PADDED_SPAN_POLICY` sets
`include_marker: true`; no Halo policy change is proposed. The revised proof
retains the failure and requires the exact native final-assistant span, with
no allowance for labels on prior context. `verify_runtime_alignment` executes
that proof in a CPU child with a 180-second limit, pinned metadata assets,
offline loading and no inherited provider credentials. It checks every row
against the reconstructed split before token and label validation. A saved
receipt cannot replace this execution.

## Training coverage

These requirements guide the recorded primitive and mixed curricula; the
[training-source audit](../competition/artifacts/ledgerpay-mixed-training-1079-audit/README.md)
records actual coverage and teaching-primitive reuse. Keep benchmark fixtures and references out
of future preparation. Reserve development cases before selecting checkpoints or changing settings.

| Safe next action | Evidence primitive to teach |
| --- | --- |
| `reconcile_status` | Observed final movements reconcile the required net balances. |
| `investigate_rejection` | An authoritative record establishes rejection before acceptance. |
| `monitor_destination` | Acceptance, partial progress or insufficient confirmations leave work outstanding. |
| `verify_provider_history` | Observed provider records cannot establish one consistent outcome. |
| `verify_chain_finality` | Canonical-chain or confirmation evidence is incomplete or inconclusive. |
| `fund_gas` | An unsubmitted operation has sufficient principal and insufficient gas. |
| `match_deposit` | Observed inbound movement cannot yet be matched to the order. |
| `escalate` | Available evidence remains insufficient after useful disclosed lookups or budget exhaustion. |

Cover on-ramps, off-ramps and swaps, with varied assets, amounts, record order and
identifiers. Exercise both provider and chain lookup routes, using the existing
leg kinds `source_transfer`, `destination_transfer`, `deposit` and `payout`.
Keep the current output enums. Include empty or unavailable first observations and teach the
appropriate remaining disclosed lookup. An empty result alone cannot establish
failure. Include uncertainty at exhausted budgets and distinguish source-leg
finality from completion of an entire swap. Keep `resubmit_payment` excluded.

Every established per-leg balance needs an explicit numeric target, including
fully settled legs and source legs of incomplete swaps. Unknown balances stay
absent. Compute fee-adjusted net amounts with integers in the asset's minor
units, and include multi-leg settlement arrays. A globally unresolved case can
still establish a balance on an unaffected leg; retain that supported balance
without inventing amounts for other legs. Expected settlement arrays must include these targets;
an omitted expected array cannot test numeric completeness. Preserve recorded graders and
comparisons; version any new scoring contract before measuring a changed candidate.

## Exporting an approved training source

[`training_export.py`](../competition/ledgerpay/training_export.py) accepts only
the exact reviewed SHA256 of `source-trajectories.jsonl`. Every source row must
contain just its visible `prompt` conversation. Evaluator fixtures, primitive
labels and overlap-audit records remain outside the model bundle. Unsafe
resubmission targets are rejected.

The exporter uses seed 42 and splits complete cases before expanding their
decisions. The 479-case primitive export used 96 whole validation cases; the selected 1,079-case
mixed export uses an explicit 216-case validation split. The training source and overlap gate
must be approved before export. The receipt
reports action, flow and disposition counts for both splits, including action
labels absent from validation. A label may not be withheld entirely from
training. This split is chosen from training data before model-quality calls;
no final-test item or result participates.

Provide a directory containing the three original pinned tokenizer assets,
the aligned candidate recipe, and the reviewed runtime helper directory. The
exporter writes a fresh output directory and refuses to overwrite one. It
stages seven explicit code files, the unchanged source JSONL, generated
template, exact manifest, JSON-serialized recipe and pre-split `DatasetDict`.
Arrow shards are limited to 8 MB. It reads them back through the actual
semantic validator and compares every ordered decision against reconstruction.

The exported recipe declares 100 steps, per-step checkpoint saving, two saved
checkpoints and evaluation every ten steps as an input template. The controller emits the actual
selected step count; aligned500 evaluates every 100 steps. It requires an explicit reviewed run
plan and its time cap. Export never launches a
model, and its receipt marks runtime token/mask validation as incomplete. The
actual all-row CPU verifier and independent non-overlap gate must pass before
any GPU training. Private storage and publication remain separate actions.
