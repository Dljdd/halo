---
license: apache-2.0
task_categories:
- text-generation
tags:
- halo-competition
- ledgerpe
- synthetic
---

# Ledgerpe Halo E500 curriculum — release draft

Team lead: @Dljdd; X/Hugging Face: @dylowisp

Prepared for the White Circle Halo Competition, `ft-gemma`. Public ID and revision
are placeholders until actual publication and readback. This dataset belongs to
the original E500 run, not the public mixed500 or contrastive500 experiments.

The original source is48,609,541bytes, SHA256
`8a676643b862db76e461ebe40d0921254eb49f175446605c14b1109da458ae92`.
The selected assisted decision source is22,079,313bytes, SHA256
`175193fc9b63e70360fc1996200d55ffa4e1bc79db0ab7af3187e76365a98559`.
These identities are mandatory. The original source retains worlds, history
variants, selected action ordinals and canonical witnesses; the assisted source
contains only selected prompt/message rows. Financial arithmetic in each visible
input is derived from observations available at that prefix; it is not extra gold
evidence. Compact rationale transformation retains original action values.

The fixed mixture uses rootseed620001,16coverage batches and3full preservation
batches. It includes1248worlds,1440variants and3840selected decisions. Irrelevant
or unknown internal lookups remain reachable context but are excluded as positive
targets. No hard cases are filtered. The seed42 connected-component split keeps
world/case identity, conservative observable composition and intervention groups
together before selected-prefix expansion. TRAIN has1115worlds /1307variants /
3447rows; internal CE has133worlds /133variants /393rows. Arrow `test` means
internal teacher-forced CE; no competition TEST or canary payload is included.

`source/` preserves the14 actual E500 generator/training/alignment sources by
hash plus12 import dependencies verified against the original generation freeze
receipt. The first release reconstruction used default JSON whitespace and failed
the original byte hash. Reserializing the recovered original objects with that
same serializer exactly reproduces the failed generated stream; the original
compact serializer reproduces every original line. This cryptographically proves
identical ordered content and a whitespace-only controller error. The failure is
retained, and a narrowly repaired fixed-seed verification is separately recorded;
there was no seed search, filtering, relabeling or resampling.

The exact original TRAIN generation plan `aff4c1c8…`, controller and full20-source
import closure are included as lineage. All12 dependencies match that closure.
Original generation used an8136byte composition module; the later actual E500
training source is8340bytes and is preserved here. The portable generator uses
the actual training sources and original compact serializer, and refuses any
change in original corpus, selected corpus, raw manifest/audit or split counts.

`generate_data.py --regenerate-original` uses the fixed620001 mixture;
`generate_data.py --source` verifies the exact original bytes and reconstructs all
selected rows and group splits, refusing mismatched hashes, manifests or audit
bytes. `prepare.py export-arrow` uses the original export implementation and
pinned tokenizer assets under datasets5.0.1. Its receipt is a fresh export check,
not a historical native mask proof. All artifacts and scripts are local; none
uploads, submits a job or downloads protected evaluation data.

Synthetic scenarios, teachers, shared primitives and visible arithmetic limit
independence and real-world generalization. This dataset carries no measured new
quality result. Attribution: @dylowisp; upstream Halo and Google Gemma dependencies
remain identified in the model card and source notices.

Actual E500 artifact refs now exist privately and have authenticated raw readback.
They are not anonymously available or publicly released; current private revisions
and descriptor amendments are recorded in the root release-assets draft.
