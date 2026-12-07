# Independent prospective LedgerPe review preparation

The DEV runner binds the full reviewed runtime plan and source/input inventory,
complete same-job reports, actual H200 server identities and clean stops, private
export provenance and copied weights, then replays every raw response through the
unchanged canonical evaluator. Failures remain in all denominators. Reviewer
mismatches raise a RuntimeError-derived exception so they cannot become apparently
valid model failures. Output supplies `candidate_passed_development` and exact
case/required-case identity digests for the root's later selection seal.

Run the reviewer in offline Python3.12 with PYTHONPATH naming the exact staged DEV
bundle before this directory. Mount `/tmp` as `/local` if the reviewed plan's
review_file paths use that namespace. Pass `--split dev --plan PLAN
--expected-plan-sha256 SHA --bundle BUNDLE --reports REPORTS --output NEW_REVIEW`.
The input bundle must contain DEV only, not TEST or canary bytes. The amended
DEV requires all36cases to have required monetary targets, identical ordered case
and required-case digests, and correct-money counts no greater than completion.
The reviewer enforces these before emitting any selection metrics.

TEST admission is fail-closed. It requires actual selection and DEV review hashes,
matching identities, metrics and the full freeze before any TEST file access; full
TEST/canary execution is intentionally disabled until the separate root-authorized
after-seal extension. The independent reviewer has opened no new data items.

`paired_uncertainty.py` supplies 95% paired percentile intervals,10000 resamples,
seed85001. Payment units are36 whole counterfactual pair clusters retaining both
cases and all3seeds; canary units are24 questions retaining3repeats. Required
settlement rates use ratio-of-sums and actual required masks. Undefined resamples
are explicit; intervals are not silently conditioned by dropping them. These
intervals never select a candidate or establish broad non-regression.

Eight synthetic tests pass, including transport/protocol failures, grade/identity
tampering, financial denominator loss, paired ratios and canary clustering.
No account, model, GPU or network operation was performed.

Exact offline DEV invocation (replace every uppercase path/hash with the reviewed binding):

```bash
docker run --rm --network none \
  -v /tmp:/local:ro -v /tmp/ledgerpe-v2-independent-review:/review:ro \
  -v /tmp/ledgerpe-v2-review-output:/out \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/local/DEV_BUNDLE:/review -w /review \
  python:3.12-slim python /review/review.py \
    --split dev --plan /local/REVIEWED_DEV_PLAN.json \
    --expected-plan-sha256 REVIEWED_PLAN_SHA256 \
    --bundle /local/DEV_BUNDLE --reports /local/COMPLETE_DEV_REPORTS \
    --output /out/independent-review.json
```

Create the empty output directory locally first. The reviewed plan's absolute
export-review paths must exist under the same `/local` namespace; retain those
small provenance files beside the downloaded reports. No account credentials or
model weights are needed. Use a fresh output path, never overwrite a prior review.
