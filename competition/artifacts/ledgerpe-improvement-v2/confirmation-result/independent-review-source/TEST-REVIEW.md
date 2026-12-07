# After-seal confirmation review

The actual development seal is `d8582236…`, bound to independently replayed review
`808e138a…`; the new candidate failed development. This extension accepts only the
prescribed base/current confirmation. It never opens candidate confirmation results
or selects another model. The previously published current model retains its original
independent selection, recipe and export identity.

The original DEV reviewer, raw replay core and bootstrap implementation are preserved
at their executed SHA256 pins. `review_test.py` checks those pins, the actual seal,
DEV facts and original model selection before any TEST input or report access.
The full freeze is `1ad64577…`; TEST has72 unique cases in36 counterfactual pairs,
three repeated seeds, and60 required-money cases per seed. The separate narrow canary
has24 unique questions, repeated at the same three seeds.

After the root supplies the actual reviewed TEST plan and complete report directory,
run offline with the staged TEST source first on PYTHONPATH. Substitute the exact
reviewed plan SHA and paths; do not read partial results or regenerate data.

```bash
docker run --rm --network none \
  -v /tmp:/local:ro -v /workspace/halo-private:/repo:ro \
  -v /tmp/ledgerpe-v2-independent-review:/review:ro \
  -v /tmp/ledgerpe-v2-test-independent-review-r1:/out \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/local/ACTUAL_TEST_INPUTS:/review -w /review \
  python:3.12-slim python /review/review_test.py \
    --authorize-test-review \
    --plan /local/ACTUAL_TEST_REVIEWED_PLAN.json \
    --expected-plan-sha256 ACTUAL_TEST_PLAN_SHA256 \
    --bundle /local/ACTUAL_TEST_INPUTS \
    --reports /local/ACTUAL_COMPLETE_TEST_REPORTS \
    --selection /local/ledgerpe-v2-development-selection.json \
    --dev-review /local/ledgerpe-v2-dev-independent-review-r1/independent-review.json \
    --dev-plan /local/ledgerpe-v2-dev-reviewed-plan-r1.json \
    --original-selection /repo/competition/artifacts/ledgerpay-mixed-candidate-selection/selection.json \
    --original-rule /repo/competition/artifacts/ledgerpay-mixed-candidate-selection/selection-rule.json \
    --uncertainty-plan /repo/competition/artifacts/ledgerpe-improvement-v2/uncertainty-plan.json \
    --output /out/independent-review.json
```

Create the empty output directory first. Plan-bound export-review paths must be
available under `/local`, as in the actual evaluation client. No model weights,
credentials, Modal client or internet connection are needed.

All six payment reports are replayed through the unchanged canonical evaluator;
all six canary reports are replayed through its exact single-letter scorer. The
review verifies complete source/output inventories, server identities and clean
stops, copied weight hashes, H200 and same-job provenance. Failures stay in all
case/required-case/question denominators. Every seed point is retained.

Uncertainty uses the unchanged prospective method:95% paired percentile bootstrap,
10000 resamples, seed85001. Whole pair clusters retain both cases and all three
seeds; question clusters retain all three repeats. Required-money rates use the
actual mask and ratio of sums. Undefined bootstrap denominators are explicit.
The intervals are descriptive and cannot change the failed development decision or
trigger another checkpoint search. Canary invalid/absent interval counts include
request failures; exact invalid-letter and failure counts remain separate.
