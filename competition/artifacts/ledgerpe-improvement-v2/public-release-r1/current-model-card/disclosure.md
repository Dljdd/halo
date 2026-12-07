## Later prospective confirmation: substantial regressions

**The original task-success gain does not establish reliable payment reconciliation.**
A later frozen prospective confirmation evaluated this same public adapter against
its pinned base. Task-success episodes increased, but completion and unsupported
certainty regressed substantially; neither arm passed any required supported
settlement check. These results do not support production payment use.

| Prospective confirmation | Base | This unchanged adapter |
|---|---:|---:|
| Task-success episodes | 18/216 | 27/216 |
| Completed episodes | 216/216 | 191/216 |
| Correct required supported settlements | 0/180 | 0/180 |
| Unsupported certainty (lower is better) | 12/216 | 72/216 |
| Unsafe recommendations | 0/216 | 0/216 |
| Anatomy canary correct | 57/72 | 57/72 |

All 25 incomplete adapter episodes were protocol errors and remain in the
216-episode denominator. The supported-settlement metric checks both reported
amounts and their canonical supporting evidence; it is not an arithmetic-only
score. Both canary arms had zero invalid or absent answer letters.
All three confirmation points are retained below; each cell gives base → adapter.

| Inference seed | Task success | Completed | Supported settlements | Unsupported certainty | Canary correct |
|---|---:|---:|---:|---:|---:|
| 84001 | 6/72 → 9/72 | 72/72 → 63/72 | 0/60 → 0/60 | 4/72 → 24/72 | 19/24 → 19/24 |
| 84002 | 6/72 → 9/72 | 72/72 → 64/72 | 0/60 → 0/60 | 4/72 → 24/72 | 19/24 → 19/24 |
| 84003 | 6/72 → 9/72 | 72/72 → 64/72 | 0/60 → 0/60 | 4/72 → 24/72 | 19/24 → 19/24 |

These are 72 unique fictional payment incidents in 36 counterfactual pairs,
repeated under three inference seeds, not 216 independent items. The anatomy
canary contains 24 unique questions repeated three times, not 72 independent
questions or a broad capability assessment. This prospective benchmark is
separate from the original primary benchmark; their counts must not be pooled.

A new experimental candidate failed its preregistered DEV gate and was excluded
from confirmation. It did not replace this public model. The historical primary
**37/216 → 63/216** task result and its disclosed regressions remain below;
this later evidence does not overwrite or reselect that measurement.

Evidence: [independent DEV review](https://github.com/Dljdd/halo/blob/work/competition/artifacts/ledgerpe-improvement-v2/development-result/independent-review.json),
SHA256 `808e138a0ab6b42b11ad2be723f68a296ecb96b10362fd2549c1d784e2505f9c`; and
[independent confirmation review](https://github.com/Dljdd/halo/blob/work/competition/artifacts/ledgerpe-improvement-v2/confirmation-result/independent-review.json),
SHA256 `f3cf99e4ecf027e84e93cfe7837e2e59182152364c7d61850f38b666857ff08f`.
The immutable evaluated weight revision remains `87f70b1d7b8b278d377b18db93fc224a63fdb2b5`.
This disclosure changes README documentation only; no weight, tokenizer, source,
training-state or license file changes.
