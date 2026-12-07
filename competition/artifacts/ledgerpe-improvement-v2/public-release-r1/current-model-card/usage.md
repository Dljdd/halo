# Current public model-card disclosure — prepared, not uploaded

This helper targets only the existing public model
`dylowisp/ledgerpe-gemma4-halo-mixed-500`, at exact parent
`6984bb9e0a93e4f28997747448f2a9ea1f7f1361`.
It updates only README.md. The immutable evaluated weight revision stays
`87f70b1d7b8b278d377b18db93fc224a63fdb2b5`.

The actual anonymous parent inventory contains 25 files: README.md,
`.gitattributes`, and 23 other files. All 24 non-README entries must remain exactly
unchanged in size, Git blob identity and LFS SHA256. No weights are downloaded or
uploaded by this helper, and no repository, visibility, settings or hardware
operation exists. Only one parent-bound README addition is implemented.

Reviewable local files:

- `/tmp/ledgerpe-current-model-confirmation-disclosure.md`: generated disclosure.
- `/tmp/ledgerpe-current-model-disclosure-stage-r1/README.md`: actual parent card
  with the disclosure inserted immediately after its H1. All original bytes,
  including YAML frontmatter, original primary 37→63/216 result and historical
  evidence, remain in their original order without alteration.
- `/tmp/ledgerpe-current-model-disclosure-plan-r1.json`: reviewed source/README,
  disclosure, baseline inventory and updater SHA pins.
- `/tmp/ledgerpe-update-current-model-disclosure.py`: new guarded helper.
- `/tmp/test_ledgerpe_model_disclosure.py`: six passing offline mock tests.

The section is generated from exact independently reviewed DEV `808e138a…` and
confirmation `f3cf99e4…` receipts. It preserves the failed candidate's exclusion,
reports all three confirmation seed points, explains the supported-settlement
metric includes evidence support, and does not pool this benchmark with the
historical primary result. Root's actual confirmation review established all
25 incomplete current-model episodes as protocol errors. No new evaluation was
run to prepare this documentation.

Default local validation (no HF SDK import or provider calls):

```sh
/tmp/ledgerpay-final-hf-client.sh python /local/ledgerpe-update-current-model-disclosure.py \
  --manifest /local/ledgerpe-current-model-disclosure-plan-r1.json \
  --manifest-sha256 174be413007a703543791a304cff476de773c8eb01072f704a377dd3cb7b9ae1 \
  --baseline-inventory /local/ledgerpe-v2-current-model-card-parent-inventory.json \
  --original-readme /local/ledgerpe-v2-current-model-card-parent.md \
  --dev-review /workspace/competition/artifacts/ledgerpe-improvement-v2/development-result/independent-review.json \
  --test-review /local/ledgerpe-v2-test-independent-review-r1/independent-review.json \
  --disclosure /local/ledgerpe-current-model-confirmation-disclosure.md \
  --readme /local/ledgerpe-current-model-disclosure-stage-r1/README.md
```

Only after root reviews the exact local files, use that same command with
`--execute --journal /local/ledgerpe-current-model-disclosure-r1-intent.jsonl`.
The journal must be fresh. An initial intent is exclusively created and fsynced
before the only provider mutation. Later status records only append. Any
ambiguous failure records `needs_readonly_reconciliation_no_retry`; existing
intent blocks further execution. Inspect the parent/current HEAD and files
read-only to reconcile an ambiguity, rather than selecting a new journal and
retrying. No automated retry is implemented.

The helper scans all seven configured actual credential values and credential
patterns in the plan, original card, both reviews, disclosure, payload and
journal. They must all be supplied locally through the existing final HF wrapper;
none is printed or uploaded. HfApi and anonymous parent README retrieval use the
fixed official HF endpoint. Current public state and the complete 25-file parent
metadata must match before mutation; afterward only README metadata may change.

The helper's successful post-commit receipt verifies repository metadata and
README Git blob identity. A separate anonymous public retrieval check is still
required before claiming the new card is anonymously verified. This preparation
performed no provider calls or mutations.
