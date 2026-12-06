# Diagnose training-family behavior

You can compare the pinned base and SFT checkpoint 20 on 36 fresh training-family
cases before choosing another training experiment. This is one development pair,
not a final evaluation or an improvement claim. The original final evaluation
and its three-repeat requirement remain separate.

## Freeze the cases before model requests

Run this CPU-only command in the Halo image from the reviewed checkout:

```bash
python -m competition.ledgerpay.training_diagnostic \
  --output /tmp/ledgerpay-development-61001
```

It refuses an existing output directory and queries no model. Seed 61001 fixes
six cases from each of the six training families. Whole-family held-out cases
are excluded. The manifest hashes the exact visible cases, complete evaluator
fixtures and runtime sources, and records temperature zero, 768 output tokens
and a maximum of 108 requests per model. Gold fixtures stay inside the evaluator;
the model sees the same visible investigation protocol as the matched runtime.

## Review a development plan

Prepare a separate bundle using the same package files as the
[matched evaluation](ledgerpay-evaluation.md#review-the-inputs), adding
`competition/ledgerpay/training_diagnostic.py`. Replace all final evaluation
files with only `development_manifest.json`, `development_cases.jsonl` and
`development_fixtures.jsonl` from your freeze. Include no canary, old final
fixtures or newly reserved final test data. The purpose-specific allowlist
rejects those files and rejects changed case or source bytes.

Use the same completed checkpoint-20 export review and fresh
[credits-only billing record](ledgerpay-evaluation.md#review-billing-and-the-plan):

```bash
python -m competition.ledgerpay.modal_evaluate \
  --purpose training_family_development_only \
  --bundle /absolute/path/to/development-inputs \
  --run-name ledgerpay-development-61001 \
  --model-volume ledgerpay-private-exports \
  --model-run ledgerpay-gemma-export-20-r2 \
  --output-volume ledgerpay-private-development \
  --workspace dylanmoraes1502 \
  --billing-evidence /absolute/private/path/modal-billing-evidence.json \
  --export-review /absolute/path/to/completed-export-provenance.json \
  --dry-run > /tmp/ledgerpay-development-plan.json
```

You must review the full plan and its hash before execution. The existing Modal
wrapper enforces the same image, resources, private read-only model mount,
local-copy hashes, billing limits and cleanup. No model secret is passed to the
server. Preparation does not launch a job.

## Interpret the reports

The shared runtime starts the pinned base, scores all 36 cases, stops its process
group, then starts and scores the stock-merged trained weights. Both phases use
the same pinned tokenizer, disabled thinking template, serving settings and
canonical failure-inclusive scorer. Server identity and cleanup checks remain
active. It writes `base-seed61001.json`, `trained-seed61001.json`, serving logs,
identities, `comparison.json` and `summary.json`.

Inspect failures and results by training family before proposing a training
change. Each payment report, comparison and summary carries
`purpose: training_family_development_only` and `not_valid_final_score: true`.
A completed development pair does not pass the final three-seed comparison
check. Preserve the existing negative final result and keep future final test
items out of this development workflow.
