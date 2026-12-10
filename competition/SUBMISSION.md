# Ledgerpe payment investigations

Track: `ft-gemma`; model: `google/gemma-4-26B-A4B-it`. Team lead: @Dljdd.
Hugging Face and X: @dylowisp. Final public branch: `Dljdd/halo:ledgerpe-k96-final`.

Clean anonymous H200 reproduction scored K 237/288 tasks versus BASE 101/288.
The benchmark has 96 unique synthetic payment cases repeated at three seeds.
Both arms completed 288 responses and passed 216/216 required settlements through
the same verified executor, with zero unsafe recommendations, invalid citations
and unsupported certainty. Both scored 135/144 on 48 MMLU questions repeated three
times; six invalid-letter responses per arm counted wrong. Every required model
file/full shard hash and all raw reports were independently verified.

K96 combines four-leg coverage and decision-value-only supervision. Halo trains
for 96 fresh-AdamW updates from exact E500 weights; stock merge and full tensor
audit passed. The historical five-arm study also measured K 237, BASE 101,
current 188, prior D 207 and E500 206 of 288. Prior D had six unsafe recommendations.
The original all-four-control gate remains failed because K-minus-prior-D's paired
interval includes zero; intervals versus BASE, current and E500 were positive.
The combined changes lack a causal ablation. Shared teachers/primitives, inherited
pools and the narrow canary limit transfer and broad nonregression claims.
Executor-provided settlement amounts do not establish learned arithmetic.

Public immutable model/data/source/index refs are in the manifest. Run
`bash competition/artifacts/ledgerpe-k96-release/eval-command.txt` on H200 in the
stated inference runtime with a large mounted `/scratch`. The identical inline
`run.command`/`finetune.eval_command` also runs from BASE without added files.
Select BASE with `LEDGERPE_EVAL_MODEL=base`; candidate is the default. Each command
keeps every case/question and all three seeds. Exact whole-command times are in
`run.minutes` and `extra`. Each arm had fresh checkout/output/model directories,
but job-level Hugging Face caches were shared; candidate timing is not an
independent empty-cache cold measurement.

`finetune.command` records the actual historical provider invocation; its source
and exact reconstructible spec are public. The separate [portable training command](artifacts/ledgerpe-k96-release/portable-train-command.txt)
uses fresh local inputs/proofs and remains unexecuted. Reused work includes Halo,
Google Gemma, MMLU, vLLM and XGrammar. Modal hosted training, audits and evaluations;
Hugging Face hosts artifacts and supplied no compute. The cash/cleanup artifact
records zero billed cash and no running apps. Final-source R4 QA retains the same
52 failed node/phase keys on both sides; its strict traceback gate remains false.
Ruff and root/K/native focused checks passed.

The final evidence and [updated writeup](https://huggingface.co/spaces/dylowisp/ledgerpe-halo-writeup) are public, with complete
anonymous file verification recorded in the manifest. The public [X post](https://x.com/dylowisp/status/2131105357271564529)
links the writeup. This is the final reviewed version for public branch
`ledgerpe-k96-final`, with `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
