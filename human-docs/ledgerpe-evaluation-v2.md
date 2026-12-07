# Evaluate the prospective LedgerPe candidate

The prospective evaluator runs the pinned base, the published mixed500 model and
one new candidate sequentially on one H200. It imports the unchanged canonical
payment grader and chat protocol. The original seventeen scoring modules remain
byte-exact. Current-model copies use the legacy review contract; the new candidate
uses the strict schema2 training review and complete stock-merge arithmetic proof.
No model or dataset is published by these commands.

Before training or model calls, seal the complete custodian data, witness and
overlap receipts and the amended study protocol. The original study and data
freezes remain historical records. The runtime pins the amended study SHA256
`7dcaf9c8dc0f5eea7650d468c9271ac2c0372aa559bf9f733ea46b56476e6497`.
Run the actual native CPU label proof before GPU training, and keep the runner's
additional pre-weight proof enabled.

## Stage development inputs

Use the Cloud operator's existing Python 3.12/Modal 1.7 Docker client. Its wrapper
mounts the checkout at `/workspace`, temporary files at `/local`, and the verified
host CA bundle at both the system and SDK certificate locations. It forwards the
Modal authentication names from the secure environment. No credential is added
to the source bundle or model process.

```bash
bash /tmp/ledgerpay-modal-client.sh python -m competition.ledgerpe_evaluation.staging \
  --source "$CUSTODIAN_FREEZE" --output "$NEW_DEV_INPUTS" --split dev
```

All paths in this command refer to the client container's namespace. The stage
copies only the manifest, development cases and fixtures, execution metadata and
the explicit source allowlist. It does not copy or open final fixtures or canary
questions. It refuses an existing output directory and writes outside the
checkout. Keep the returned inventory with the review packet.

## Review the private job

After the new model has a complete training, resume, stock merge and arithmetic
review, construct a development plan:

```bash
bash /tmp/ledgerpay-modal-client.sh python -m competition.ledgerpe_evaluation.modal \
  --bundle "$NEW_DEV_INPUTS" --run-name "$UNIQUE_DEV_RUN" --split dev \
  --model-volume ledgerpay-private-exports --output-volume "$PRIVATE_REPORT_VOLUME" \
  --current-review "$PUBLISHED_EXPORT_REVIEW" --candidate-review "$NEW_EXPORT_REVIEW" \
  --base-review "$PINNED_BASE_REVIEW" --protocol "$AMENDED_STUDY_PROTOCOL" \
  --billing-evidence "$FRESH_BILLING_RECORD" --workspace dylanmoraes1502 --dry-run
```

A dry run makes no provider call and constructs no Modal App, Image or function.
Inspect its model, source, dataset, resource and billing bindings. Actual
execution uses the same arguments with `--expected-plan-sha256` and the complete
reviewed hash in place of `--dry-run`. Source or input changes invalidate that
hash. The submitter also checks the authenticated workspace before allocating.

The development job uses the same 36 cases at seed 83001 for all three models.
Its global runtime limit is 2550 seconds, with 750 seconds per model and a 2700-second
worker limit. Final scoring uses the same 72 cases at each of 84001/84002/84003,
plus 24 fresh project-heldout anatomy questions at each seed. Its limits are 5250
seconds globally, 1600 seconds per model and 5400 seconds for the worker. Every job
has one H200, 8 physical CPU cores, 128 GiB RAM, 512 GiB ephemeral disk, a 600-second
startup limit, one container and no automatic retries. Request limits remain
three attempts per payment case, with temperature 0 and output cap 768.

The operator's $40 pass envelope is a planning allowance, not a provider spending
limit. Source-bound evidence must preserve a pending reserve of at least $60,
explicit net spend 0 and sufficient free storage. Evidence must be at most 15 minutes
old at submission and worker admission. Known credit expiry must cover startup
and the complete job. SDK observations do not establish the participant's credit
balance, spend-limit setting or expiry.

## Seal selection before final access

The selection receipt binds the amended study, both export identities, complete
three-model development plan, full dataset manifest and independent review. It
records the same development and required-settlement case sets for all models.
All 36 development cases require money balances. Both ordered case-ID hashes
must match the sealed DEV list, and correct-balance cases cannot exceed completed
cases.
Inclusion of the study candidate in confirmation requires higher task success
than current, completion and required
settlement counts at least both references, unsupported certainty no higher than
either reference, and zero unsafe recommendations. The receipt's decision must
match these computed guards. This selects confirmation phases only; it never
changes a public checkpoint or publication state.

Only after that receipt is sealed may final inputs be staged:

```bash
bash /tmp/ledgerpay-modal-client.sh python -m competition.ledgerpe_evaluation.staging \
  --source "$CUSTODIAN_FREEZE" --output "$NEW_FINAL_INPUTS" --split test \
  --selection "$SEALED_SELECTION" --dev-plan "$REVIEWED_DEV_PLAN"
```

Create the final private plan with `--split test`, the staged final bundle and
`--selection`. If the candidate fails the development guards, final scoring runs
base and current only. It retains the rejected candidate's development result.
Final outcomes never trigger another candidate, retry, tuning or reselection.

The job preserves each model's serving identity, full raw payment and canary
reports, transport/protocol failures, logs and source provenance. An interrupted
job retains private incomplete reports and diagnostics without claiming a
complete comparison. Source files are verified before the runtime process starts;
model files and arithmetic sidecars are verified before serving. Current and
candidate use distinct served aliases, `ledgerpe-current` and `ledgerpe-candidate`.
The frozen lifecycle helper writes `serving-identity-base.json` and `server-base.log`
inside each separately named phase directory; their alias and model-root fields
identify the actual phase. Copied report
bytes are verified before Volume commit. All durable paths are private and use
fresh run names.

## Score an existing endpoint

The separate [scoring implementation](../competition/ledgerpe_evaluation/scoring.py)
owns endpoint calls, unchanged grading and raw-report retention. It imports no
Modal SDK or schema2 candidate lifecycle module. The controlled worker calls it
inside the verified local server; an endpoint-only CLI must mark weight identity
and matched comparison unverified. The [data loader](../competition/ledgerpe_evaluation/data.py)
validates one sealed split without regenerating its cases or gold.
