# Separate clean reproduction measurement

This is a separate actual measurement from the preregistered primary final run.
The original base checkout and the submission checkout stayed clean, with identical
before/after inventories. The same standalone scoring command completed all three passes for base and
mixed500 using the staged bootstrap `048e8cd4…` and staged evaluation archive
`3345a417…`. The independent offline review passed. This exercised local staged
inputs; anonymous public HTTP download verification remains pending.

All three payment and canary metric points match the primary run. The mixed
outcome is retained: task success 37 → 63/216, supported required-settlement checks
86 → 82/207 (regression), unsupported certainty 46 → 55 (regression), completion 213 → 216,
and unsafe recommendations 0 for both. Canary correct responses were 45 → 48/72,
with three invalid letters for each model. These reuse 72 unique payment cases
and 24 unique anatomy questions under the same three seeds; they are not new
independent test items. The primary result is unchanged and was not reselected.

Every one of the 24 raw output files is retained without truncation. Large JSON
and logs use deterministic gzip with original byte hashes. The actual controller
callback is preserved whole, including its untouched nested callback; the review's
extraction receipt binds that exact field. Clone inventories, commits, archive
hashes and cleanup/source proofs are included, while both private clone tarballs
and all actual Git object/history bytes are excluded. Git-path entries in clone
inventory JSON are names and hashes only.

Retired plan 942660 was never executed and remains marked unexecuted. Its original
source and metadata are retained separately from the actual plan 3eb431/runtime 50f6.

The initial generic credential-name scan omitted MODAL_CREDIT_CODE and included
GH_TOKEN. Its original receipt remains under procedure-history with this explicit
scope correction. The full current draft was subsequently scanned against all six
named configured credentials plus GH_TOKEN as a seventh supplemental value. The
independent review packet also includes root's separate seven-value scan.

Archival generated no extra model or API calls, grader/reviewer reruns, runtime
edits, or result promotion. Root reviewed all 89 staged files and authorized only
this artifact commit. The reviewed draft receipt, scan history, and final local
review record are retained; no provider or public action occurred during
finalization.
