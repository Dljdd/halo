# Primary final: mixed outcome

Mixed500 improved task successes from **37 to 63 of 216 case-evaluations**, but
**supported required-settlement checks regressed from 86 to 82 of 207**, and
**unsupported-certainty flags rose from 46 to 55**. Completions rose from 213 to 216;
unsafe recommendations were zero for both. All failures remain in their original
denominators. This is not an across-the-board quality or safety improvement.

The benchmark has **72 unique synthetic payment cases repeated at three matched
inference seeds**, not 216 independent test items. The anatomy canary has **24
unique questions repeated three times**, not 72 independent questions: correct
responses were 45 versus 48 of 72, with three invalid letters for each model.
It does not establish broad capability non-regression.

| Inference seed | Task successes base → mixed500 (/72) | Supported settlement checks (/69) | Unsupported certainty base → mixed500 | Canary correct (/24) |
| --- | --- | --- | --- | --- |
| 71001 | 11 → 19 | 28 → 26 | 16 → 17 | 15 → 16 |
| 71002 | 13 → 22 | 29 → 28 | 15 → 19 | 15 → 16 |
| 71003 | 13 → 22 | 29 → 28 | 15 → 19 | 15 → 16 |

`independent-review.json` retains all three points, compositions, variants,
counterfactual-pair outcomes, exact payment replay and canary response replay.
All 16 original outputs and exactly 23 frozen inputs are retained byte for byte;
large JSON files and logs use deterministic gzip. `archive-receipt.json` maps
every archive file to its original raw byte count and SHA256. The large callback
is represented by its full hash and verified exact parsed-summary equality.

Mixed500 was selected from TRAIN-family development using the frozen rule before
this final execution. The code, fixtures, prompts and grades were not changed in
response to final outcomes. Audited standalone-model provenance and same-H200
server identities are retained; no local weight reload or forward-equivalence
proof is claimed. No model weights are included.

This archive establishes no clean live reproduction result. That separate job is
pending. No new model call, review run, API call, result promotion or runtime edit
was performed for archival.
