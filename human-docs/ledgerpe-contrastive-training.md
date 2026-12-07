# Corrective LedgerPe training pairs

This TRAIN-only supplement adds 120 single-fact pairs, or 240 cases, to the
unchanged 1,079-case source. It has no measured model-quality result. The original
model, public artifacts and all historical scores remain unchanged.

Ten causal types each cover all three flows with four replications: partial versus
complete net amounts, sufficient confirmations, canonicality, asset/network identity,
provider-history agreement, rejection before acceptance, gas sufficiency, duplicate
transfer identity and valid confirmation requirements. Every pair shares its visible
case context except for an opaque case ID; exactly one evidence fact changes.
The intervention must change the justified disposition, action or numeric balance.

Flows and causal types have equal counts. Action labels follow the evidence and
have unequal counts; all eight safe actions appear, and resubmission is never an
expert target. Fees are positive integers. Swap cases retain an independently
supported leg even when the other leg prevents a terminal overall conclusion.

The observable teacher queries both disclosed external records within the unchanged
two-lookup budget. It reads only the visible case and actual session observations.
Existing evidence rules establish support separately for each leg. Generator-only
causal branches specify expected labels independently; they are never policy input.
Every trajectory is parsed and replayed through the unchanged protocol, session and
canonical scorer before export. Tests also require corrupted citations, incorrect
amounts, dropped required balances, unsupported certainty and premature finishes to fail.

## Generate and audit

Run in Python 3.12 with no model, GPU or API credentials:

```bash
python -m competition.ledgerpay.contrastive_curriculum \
  --output /tmp/ledgerpe-contrastive-training-72001 \
  --base-source /absolute/path/to/original1079/source-trajectories.jsonl
```

The base must match SHA256
`7df4aae8f91e326529654456611e1a657a04bbbd9ce5204edece44b4ff1c236f`.
The union preserves every original byte and appends the new visible trajectories.
An existing output directory is refused. The separate fixture and pair manifests
contain evaluator labels and grouping metadata; model rows contain only `prompt`.

Preserve the original seed-42 split of 863 training and 216 validation cases.
All 240 supplemental cases go to training, keeping both members of every pair
together. The resulting counts are 1,103 training cases and 216 validation cases,
with 2,731 and 507 decision rows. Pair IDs must not be chosen to manipulate a hash
split. The schema-2 extension declares the immutable base prefix and complete
train-only group membership; it does not silently change the original split.

The old source has disclosed teaching-primitive reuse, so case-disjoint validation
still does not establish structural generalization. A custodian must independently
audit the new source against reserved test and development data without sharing
those examples or answers. Freeze development data and selection rules before model calls.
The exported receipt is explicitly unaudited until that external check passes.

The prospective experiment keeps the pinned Gemma base, native aligned completion
supervision, rank 16, alpha 32, learning rate `1e-4`, seed 0 and 500 SFT steps.
No training, serving, model selection or publication is performed by this generator.
