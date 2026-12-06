# Offline GRPO CPU preparation proof

These are the original scripts, reviewed plans, normalized recipes and results
from two CPU invocations in the pinned Halo 1.3.0 Hopper image. The
[manifest](manifest.json) hashes every archived input and result. Each attempt's
plan also records the exact mounted assets and serialized worker hash. The
tokenizer and model configuration are metadata; no model weights were mounted.

[Attempt 01](attempt01/result.json) failed during Hugging Face argument parsing.
The GPU training recipe had `bf16: true`, and the CPU proof had not selected
`use_cpu`. It stopped before data preparation. The original failure is retained.

[Attempt 02](attempt02/result.json) passed after adding `use_cpu: true` to the
in-memory argument values for this CPU proof. Its result records that override,
the original recipe hash and the unchanged `bf16: true` setting. Neither the
recipe file nor the normal GPU training configuration was changed.

The successful invocation used stock Halo's offline script renderer, dataset
loader, split tokenizer, stored-reward advantage function, collator and trainer
row-joining function. It checked all 36 groups and 108 assistant candidates. The
actual fixed-seed split retained 11 informative training groups and one
informative validation group after dropping flat-reward groups. No held-out
benchmark cases were supplied; this validation split comes from the scored
training file.

The maximum prompt and completion lengths were 1,969 and 389 tokens. No prompt
or completion was truncated. Assistant-turn boundaries and terminators passed,
and both the production batch size and a padding stress batch had zero token
ownership mismatches. Stored rewards produced finite advantages with positive
and negative signal in each retained group. The source dataset hash remained
unchanged.

This proof ran no model forward or backward pass, loaded no weights, initialized
no CUDA context, and made no generation or scoring API requests. It verifies CPU
data preparation and tensor layout. GPU training, optimization, checkpoint
resume and model quality require separate evidence.

The archived launch scripts retain their original `/local` staging paths and
original filenames inside each reviewed inventory. Copying a script to a new
location or changing its source changes the review hash; regenerate a plan and
review it before any new invocation. The supported preparation command omits
`--submit`, while an actual invocation additionally requires the exact reviewed
plan SHA256 and a fresh billing-evidence file.
