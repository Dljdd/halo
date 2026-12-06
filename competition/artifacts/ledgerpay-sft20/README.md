# SFT20 candidate evidence

This directory preserves small receipts and metadata from a completed Halo run and
checkpoint resume on one H200. `smoke.yaml` is the exact executed configuration,
including the temporary input/output paths and save-every-step schedule.
`metadata.json` retains both actual Halo launch commands; `trainer_state.json`
retains the complete training/validation diagnostic history. `train.log.gz` and
`resume.log.gz` are lossless deterministic gzip archives (mtime 0); `summary.json`
records their original and compressed hashes.

The private candidate upload receipt verifies remote file digests at a pinned Hub
revision. It does not make that repository public or judge-accessible. No weights,
optimizer state, tokenizer payload or raw dataset is in this Git evidence.
The resume completed step 20 from checkpoint 19; bitwise-equivalent resume was not
measured. Losses are training diagnostics, not matched task scores. The cumulative
account snapshot is not an allocation of actual billing to this run.

Serving and matched base-versus-candidate evaluation remain pending.
