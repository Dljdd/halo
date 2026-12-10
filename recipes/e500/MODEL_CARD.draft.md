---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: text-generation
tags:
- halo-competition
- ledgerpe
- synthetic-data
---

# Ledgerpe Halo E500 parent — release draft

Team lead: @Dljdd; X/Hugging Face: @dylowisp

Prepared for the White Circle Halo Competition, `ft-gemma`. This is the original
E500 initialization dependency for the later K experiment. It is not a new quality
result. Public repository ID and immutable revision remain unassigned until an
actual authorized upload and anonymous readback.

The required adapter is exactly23,013,024bytes, SHA256
`01c3ce84f7f84f6e73bb4ccc8f49738ed12b93f41cd40570f189acf6f9d39b7a`.
Its7742byte adapter_config SHA256 is
`1f2f925a2e61ec93f79be174e81ba9b43f3748adaf82a97360c6a1a010396ff9`.
Load it against `google/gemma-4-26B-A4B-it` at
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. Existing public mixed500 and
contrastive500 adapters have different weight hashes and are different experiments.
A shared config is insufficient to identify weights.

The source run was `ledgerpe-evidence-e-500`: fresh-base LoRA SFT for500steps,
BF16, SDPA, attention q/k/v/o projections, rank16, alpha32, learning rate1e-4,
cosine schedule, two warmup steps, batch1 with accumulation8, seed/data_seed0,
maximum length8192, no packing, gradient checkpointing. The native final actor
marker, complete selected assistant JSON and terminator were supervised; all
previous turns were masked. The original training template is distinct from the
pristine nonthinking serving template. All44 declared settings are preserved in
`effective-recipe.json`; framework defaults also depend on the original runtime.

The historical procedure completed500steps and separately replayed its final step
from its own checkpoint499. It did not warm start from either public500 adapter.
The checked source runner and lineage retain that history. The later K run uses
E500 adapter weights with fresh optimizer state; it is not an E499 resume.

Data comprises1248 synthetic worlds /1440 history variants /3840 selected
decisions from16 coverage and3 preservation batches, rootseed620001. Connected
world/case/composition/intervention groups were split with seed42 before row
expansion: TRAIN1115worlds /1307variants /3447rows and internal teacher-forced
CE133worlds /133variants /393rows. The Arrow split called `test` is internal CE,
not held competition TEST. See the paired dataset card and exact raw hashes.

The task uses synthetic payment investigations, shared scenario primitives,
programmatic teachers and calculator-assisted visible inputs. These dependencies
limit independence and generalization claims. This parent card supplies lineage,
not a broad capability or safety guarantee. Historical mixed500, contrastive500
and later K outcomes must remain separately labeled; this release replaces none
of their measurements or negative disclosures.

Platforms used: Halo for training; Modal for the historical compute and artifact
storage; Hugging Face for the planned model/data distribution. Draft preparation
started no provider compute or training jobs and performed no publication. The pinned Gemma4 upstream card declares Apache-2.0; retain its license and
upstream notices without adding restrictions from other model generations. Source and
runtime dependencies must retain their upstream notices.

Actual E500 artifact refs now exist privately and have authenticated raw readback.
They are not anonymously available or publicly released; current private revisions
and descriptor amendments are recorded in the root release-assets draft.
