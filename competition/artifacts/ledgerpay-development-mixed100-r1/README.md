# Mixed100 matched development result

The same-job H200 comparison completed all 36 TRAIN-family cases for each model.
Task successes were 11 for base and 22 for mixed100, but required settlement
correctness fell from 9/9 to 8/9 on the same nine cases. The frozen financial guard
therefore failed. This result does not select or promote the candidate and is not
a final benchmark score.

The ten original output files, full server logs, every submetric and family result,
independent review, and exactly 18 frozen TRAIN inputs are retained. The callback
is represented by its full hash and verified summary equality instead of a second
copy of that large summary. `export-proof/` retains the exact audited tensor
provenance and sidecars; no model weights are included. The archived review source
and historical self-test are provided without rerunning them during archival.

No final/canary input or running mixed500 outcome was read for this archive.

The one failed required settlement case had the correct confirmed amount 16,376
and remaining amount 81,058, and the correct in-flight/monitor recommendation.
A corrupted long receipt ID in its citation caused canonical citation validity to
fail, evidence coverage to fall to 0.5, and settlement correctness to fail. This
was not an arithmetic error or a skipped provider lookup. The frozen 8/9 result
and financial-guard failure are retained unchanged; `money-miss-evidence.json`
contains the complete TRAIN-case diagnosis.
