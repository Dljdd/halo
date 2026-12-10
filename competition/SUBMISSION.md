# Ledgerpe payment investigations

Track: `ft-gemma`; model: `google/gemma-4-26B-A4B-it`. Team lead: @Dljdd.
Hugging Face and X: @dylowisp. Intended public branch: `Dljdd/halo:ledgerpe-k96-final`.

K96 combines four-leg synthetic coverage and decision-value-only supervision.
Halo trains for96 fresh-AdamW updates from the exact E500 adapter; the stock
merge and complete tensor audit passed. Both changes were tested together.

Historical matched H200 confirmation measured K237/288 tasks versus base101,
current188, priorD207 and E500206 on96 unique cases at three seeds. Every arm
completed288 responses and passed216/216 required settlements through the shared
verified executor. K had0 unsafe recommendations, invalid citations and unsupported
certainty; priorD had6 unsafe recommendations. Every arm scored135/144 on48 MMLU
questions repeated three times. The exact review is in the listed artifacts.

The original all-four-control gate remains failed because the K-minus-priorD
paired interval includes zero. Intervals versus base, current and E500 were positive.
Synthetic worlds, shared teachers/primitives and inherited pools limit transfer.
Settlement correctness does not establish learned arithmetic; the narrow canary
does not establish broad nonregression.

The model, E500 parent, training corpora, full evaluation and source are public at
the immutable refs in the manifest. Run `bash competition/artifacts/ledgerpe-k96-release/eval-command.txt`
on H200 in the stated inference runtime with a large mounted `/scratch`.
The identical inline command in `run.command` and `finetune.eval_command` also works
from BASE without these added files. Select BASE with `LEDGERPE_EVAL_MODEL=base`;
the default is candidate. Each invocation keeps every case/question and all three seeds.
Clean public GPU scoring and measured wall time remain pending.

`finetune.command` records the actual historical provider invocation. Its public
source and exact reconstructible spec are linked in `extra`; provider mount paths
are historical. The separate [portable command](artifacts/ledgerpe-k96-release/portable-train-command.txt) prepares fresh local
inputs/proofs, trains and audits without those mounts; it has not been executed.

Reused work includes Halo, Google Gemma, MMLU, vLLM and XGrammar. Modal hosted the
actual training, audits and evaluations; Hugging Face hosts the public artifacts.
No Hugging Face compute was used. Final-source R4 conventions collected770 items
on each side and retain52 failed node/phase keys on both BASE and overlay, with
no added failed keys; the strict traceback gate remains false. Ruff0 and
root33/K11/native23 focused checks passed. The scoped pre-server CPU integration passed.

The current branch is private review preparation. The final writeup, participant
X URL and public-fork push remain pending; `final_review` stays false.

## Acknowledgment

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
