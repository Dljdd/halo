# Ledgerpe — held-result and publication draft

Team lead: `@Dljdd`; X/Hugging Face: `@dylowisp`; Halo `ft-gemma`. Held confirmation completed, but the
predeclared release gate failed. Current work is private staging for a limited base/parent-improvement submission;
no public write is authorized in this phase. K is the combined
data-plus-decision-value-mask method: fixed 768 TRAIN /
384 internal-CE rows, 96 fresh-AdamW steps initialized from the exact original E500
adapter, stock Halo merge and complete arithmetic audit. No causal-ablation claim
is made. The original E500 initialization itself used 500 steps from the pinned base.

The DEV comparison uses 48 unique cases and one inference seed, 500001. The four
controls below are previously reviewed R9 results; K96 is the only newly evaluated
candidate. This table is not a fresh multi-arm DEV run. The closed J96 result is
retained separately as a historical prior candidate.

| Arm | Evidence scope | Task successes | Completed | Correct required settlements | Invalid citations | Unsupported certainty | Unsafe recommendations |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | Historical reviewed R9 control | 14/48 | 48/48 | 36/36 | 0 | 0 | 0 |
| Current | Historical reviewed R9 control | 31/48 | 48/48 | 36/36 | 0 | 0 | 0 |
| Prior D | Historical reviewed R9 control | 36/48 | 48/48 | 36/36 | 0 | 0 | 1 |
| E500 | Historical reviewed R9 control | 36/48 | 48/48 | 36/36 | 0 | 0 | 0 |
| Closed J96 | Historical prior candidate | 34/48 | 48/48 | 36/36 | 0 | 0 | 0 |
| New K96 | New candidate only | 41/48 | 48/48 | 36/36 | 0 | 0 | 0 |

K96 exceeded the best historical control task count by 5/48. Its independent
review is identified in `development-results.draft.json` by the actual
35,427-byte report SHA256
`4786ac169afaaeb3b7246e4625aa7756068e09f82a26f77074fa99f2b247d6c8`.
These are DEV aggregates. The separate full held result follows; the actual
R8 native CPU proof has passed under the ECR-based Modal Sandbox with
ENTRYPOINT[] override; clean GPU/server reproduction remains pending. Do not pool DEV, prior studies or
held results or infer general nonregression from payment outcomes.

## Held confirmation — release gate failed

The original full 96 payment cases were evaluated at seeds 501001, 501002 and
501003: 288 evaluations per arm. The full 48-question MMLU canary used the same
three seeds: 144 evaluations per arm. Every arm completed 288/288 payment
evaluations, correctly handled 216/216 required settlements, and had zero invalid
citations or unsupported-certainty cases. K96, BASE, Current and E500 had zero
unsafe recommendations; Prior D had six. Every arm scored
135/144 on the canary. Capacity and contract checks were admitted.

| Arm | Task successes | Canary correct |
|---|---:|---:|
| Base | 101/288 | 135/144 |
| Current | 188/288 | 135/144 |
| Prior D | 207/288 | 135/144 |
| E500 | 206/288 | 135/144 |
| K96 | 237/288 | 135/144 |

The predeclared gate required the paired task-success interval's lower bound to
be positive against **all four controls**. The paired bootstrap used 10,000
resamples, seed 502001, with 96 payment clusters and 48 canary clusters. Reported
rate differences and intervals are:

| K96 minus control | Rate difference | Paired interval |
|---|---:|---:|
| Base | 0.472222 | [0.375, 0.5729167] |
| Current | 0.170139 | [0.0625, 0.2777778] |
| Prior D | 0.1041667 | [-0.0104167, 0.21875] |
| E500 | 0.1076389 | [0.0069444, 0.2118056] |

The Prior D interval includes zero, so `confirmation_passed` is **false** despite
the higher K point estimate. The gate and controls are unchanged; the result is
not relabeled as a pass. Exact evaluation files are now privately staged under explicit Root authorization.
Public model/data release and final submission actions have not occurred. The authoritative independent review is 243,476 bytes,
SHA256 `4b20165bf19c2d7c0877e7921b5a7df7f1428a83df80d19ff99b4d56a3286237`.
`held-confirmation-results.draft.json` records these safe aggregates separately
from DEV and the earlier experiments.

The old primary study remains a separate negative/limited experiment: 37/216 to
63/216 task successes; required-settlement success fell 86/207 to 82/207 and
unsupported certainty rose 46 to 55. There were 72 unique cases repeated three times,
not 216 independent cases. The anatomy canary had 24 unique questions repeated three
times; it was not full MMLU or evidence of broad nonregression.

The later separate confirmation also remains visible: 18/216 to 27/216 task
successes, completions 216 to 191, supported settlements 0/180 in both arms and
unsupported certainty 12 to 72. Its task-gain interval included zero. Contrastive500
failed DEV and remains an excluded negative experiment. Existing mixed500 and
contrastive500 public weights are neither the exact original E500 parent nor K.

All studies use synthetic teacher/world/primitive reuse with corresponding
generalization limits. The held 96 payment cases and 48 canary questions are each
repeated at three seeds, not 288/144 independent items. The unchanged narrow canary
score does not establish broad capability nonregression. Publication must keep the
earlier settlement regressions and failed confirmation visible alongside any
later result. This draft claims no passing held gate, clean native reproduction,
full runtime compatibility or completed participant X post/submission.

## Platforms used

Halo supplies the actual E500 and K training method and stock merge. Modal hosted
historical training, native proofs, merge/audit and model evaluation; exact
run/account usage and credits must be taken from the final approved evidence,
not inferred from source tests. Hugging Face hosts existing public negative
experiments and the writeup; new K/E500/evaluation/source asset publication is
on hold. Exact usage, immutable links and the failed held gate must remain clear
in any later authorized publication. Source assembly starts no provider job.

The actual R8 CPU proof is91,468bytes at SHA256
`1ed87131bddc2e7775a2ba99ec3d56fca0502e8da4f2d504ec932bb676e1bf2b`.
It verifies the unchanged native decoder/renderer/vendor cohort with the independent
code observer under a Modal Sandbox ENTRYPOINT[] metadata override. The public
server now uses the exact already measured wire-body validator; all native
validator and other server ASTs are unchanged. This is not a bare-image claim or
a clean GPU command receipt. The limited claim is measured improvement over BASE
and the E500 parent; the original all-controls criterion remains failed.
