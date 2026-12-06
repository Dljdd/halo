# Aligned 100-step training evidence

One Halo 1.3.0 attention-LoRA run completed 100 steps on one H200 and resumed
checkpoint 99 through step 100. The resume log records restoration of 230
attention-adapter tensors. The elapsed time, including preflight and resume,
was 811.381041 seconds. These files record training completion and structural
checks; model task quality remains unmeasured.

The runtime CPU proof checked all 1,118 decisions before loading model weights.
It verified the pinned production prefix, native final assistant marker, JSON
and terminator ownership, case-group separation and padding masks. The 479
source cases split into 383 training cases and 96 validation cases. Validation
uses the same primitive families, so its cross-entropy is not a generalization
or matched base/trained task score. `trainer_state.json` preserves all 100
training loss events and ten validation loss events.

The four training sidecars are copied byte for byte: `smoke.yaml`,
`alignment-manifest.json`, `alignment-proof.json` and `metadata.json`.
`binding-review.json` checks their hashes, the exact reviewed/executed Modal
plan, full checkpoint inventory and private dataset receipt. Both logs use
gzip with zero modification time; `summary.json` records compressed and raw
hashes. No weights, optimizer state, RNG state, raw dataset or Arrow files are
included in this directory.

The private dataset upload receipt records 38 verified files at
`dylowisp/ledgerpay-halo-aligned-incidents`, revision
`c6ea65e43e737693a52df15269a22db177802eae`. It is archived without another Hub
request. The model's private upload is pending. Per-job cost, serving quality,
forward equivalence and bitwise resume equivalence are unverified. The original
20-step candidate and its negative matched evaluation remain separate evidence.
