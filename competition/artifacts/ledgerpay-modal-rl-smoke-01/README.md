# Offline GRPO training and resume smoke

The [summary](summary.json) records the actual H200 run, exact checkpoint metrics,
settings, file hashes and verification results. This is a separate adapter
initialized from the pinned Gemma base. It does not continue or replace the
primary SFT candidate. No model-quality gain is established by this smoke run.

The executed GPU recipe is [smoke.yaml](smoke.yaml), with bf16 enabled and no
CPU-proof override. Its stored rewards and trajectories were checked by the
[earlier CPU data preparation proof](../ledgerpay-rl-cpu-proof/README.md).
Training made no generation or White Circle scoring requests. The model's
validation losses refer to the split from the scored training file, not the
held-out benchmark.

The [training log](train.log.gz) and [resume log](resume.log.gz) are compressed
without changing their decompressed bytes. The summary retains the rounded
stdout records from each phase separately from the exact history in
[trainer_state.json](trainer_state.json). Resume restored the preceding save,
skipped the already consumed batches, and produced a fresh final checkpoint.
Bitwise equivalence between the original and replayed final states was not
checked.

[verify.py](verify.py) ran locally in a network-disabled Python container. It
checked the adapter structure, finite losses, positive finite gradient norms,
resume log markers, and the saved optimizer, scheduler and RNG archives. It
checked ZIP integrity and expected state keys without executing checkpoint
pickles or loading weights. The complete checkpoint is kept outside Git; the
repository holds only small metadata, receipts and compressed logs.

The [private upload receipt](private-checkpoint-upload.json) records a pinned
Hugging Face revision and verified remote digests for the complete checkpoint.
Privacy and account identity were checked before and after uploading. The
[archived model card](private-model-card.md) identifies this as a separate
fresh-base experiment and states that no quality gain has been established.
