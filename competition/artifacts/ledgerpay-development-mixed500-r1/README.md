# Mixed500 matched development and frozen candidate selection

The same-job H200 comparison completed all 36 TRAIN-family cases for each model.
Task successes were 11 for base and 34 for mixed500, with 9/9 required settlement
cases correct for both. Unsafe recommendations stayed at zero; unsupported
certainty decreased from 9 to 1. The paired base unsupported count is 9 in this
job and 10 in DEV100; both observed points remain unchanged, with no cross-job
output-equivalence claim.

The frozen two-candidate selector rejected mixed100 after its 8/9 money result
and selected mixed500 after both complete independent reviews were available.
The decision and both reviews were committed in b5eb8a86 before the primary final
launch. Selection is based only on TRAIN-family development and establishes no
final score, generalization result, or model promotion.

All ten raw outputs, full gzip server logs, submetrics and family results, original
review sources, exactly 18 frozen TRAIN inputs, canonical audited model provenance,
and selection/validation receipts are retained. The large callback is represented
by its raw hash and verified exact parsed-summary equality instead of another copy
of that summary. No final/canary data, running primary-final outcomes, or model
weights were read or archived. No review, model run, or API call was rerun here.
