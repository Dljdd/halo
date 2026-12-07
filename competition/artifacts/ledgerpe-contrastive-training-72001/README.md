# TRAIN-only corrective pair preparation

The generator replayed all 240 cases through the unchanged protocol, session and
canonical scorer. This is CPU data preparation, with no model calls or GPU jobs.
The 1,079-case source prefix is byte-preserved; all 120 new pairs are training-only.

The receipt records exact source, fixture, group and union hashes. Raw JSONL and
Arrow data are kept outside Git. The independent overlap audit and actual runtime
collator proof remain required before training. These receipts establish no score
improvement, selected model or publication.

See [the generation guide](../../../human-docs/ledgerpe-contrastive-training.md).
