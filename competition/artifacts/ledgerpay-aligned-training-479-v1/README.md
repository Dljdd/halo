# Aligned training export and full CPU proof

The [export receipt](export-receipt.json) identifies the exact overlap-cleared
visible training source, ordered case split, label coverage and runtime file
hashes. [Export provenance](export-provenance.json) records the reviewed helper
commit and pinned local Arrow packages. Neither raw trajectories, evaluator
fixtures nor Arrow data are stored in this Git artifact directory.

Seed 42 split 479 complete cases into 383 training and 96 validation cases
before expansion. The saved dataset contains 888 training and 230 validation
decisions. All eight safe source actions remain in training. Validation has no
`match_deposit` examples; that coverage limit is retained without changing the
split. The SDK's `test` split is training validation, not the frozen final test.

The [full CPU result](proof/result.json) passed all 1,118 decisions in 43.581
seconds using the exact [reviewed plan](proof/plan.json). Maximum sequence
length was 2,083 tokens under the 4,096-token cap. Native assistant supervision
covered 7,826 actor-marker tokens, 101,355 JSON tokens and 1,118 terminators.
The verifier masked 1,202,382 historical tokens and checked 438,665 padding
positions in its padding batch. Both batch sizes had zero ownership mismatches.

The archived [verifier](proof/training_alignment.py) is the executed source,
with SHA256
`cf69a6c63bdad58fa836b9afb0cb67654f014e483995dec0d44c56e143c76333`.
The report also records the stock native completion-policy hash. Expected
label boundaries came from the pristine historical render and known final
assistant prefix, independently of collator output. The earlier failed
[mask assumption](../ledgerpay-sft-alignment-cpu-proof/README.md) remains
preserved alongside its correction.

This proof used public tokenizer/configuration metadata and the approved
training bundle. It loaded no model weights and ran no forward pass, backward
pass, generation or scoring API request. The [recipe](gemma-smoke.yaml)
declares a prospective 100-step run; the [runner plan](runner-plan.json) checks
the bounded resume path but launches nothing. The GPU worker must still rerun
the verifier against its exact executed normalized recipe before training.
These records establish data preparation and assistant-label ownership, with
no model-quality claim.
