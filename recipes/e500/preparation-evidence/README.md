# Original E500 parent release preparation

Team lead: @Dljdd; X/Hugging Face: @dylowisp. White Circle Halo Competition, `ft-gemma`.

This local draft preserves the original E500 initialization dependency and its
actual source/config/data identities. Nothing has been published. Proposed model
and dataset names have no assigned public IDs or revisions. No provider compute,
GPU, inference, native token proof or new training was run during this preparation.

The exact parent adapter is recovered locally in `recovered-original-adapter/` and
serves as an explicit local input:23,013,024bytes SHA256
`01c3ce84f7f84f6e73bb4ccc8f49738ed12b93f41cd40570f189acf6f9d39b7a`;
config7742bytes SHA256
`1f2f925a2e61ec93f79be174e81ba9b43f3748adaf82a97360c6a1a010396ff9`.
Existing public mixed500 and contrastive500 weights are different experiments.
`prepare.py attach-adapter --input /absolute/E500/checkpoint-500 --output
/absolute/fresh-parent` validates and copies only those exact two files. The
provided `recovered-original-adapter/` directory can also be used directly. It loads
no model and restores no optimizer. The later K reproduction can use that local
directory as its E500 adapter input.

`source-inventory.json` binds all14 actual original E500 training sources to the
historical run's hashes, plus12 explicit generator import dependencies frozen
here. Historical14source hashes are not a proof of every generation-time
transitive dependency. All source files in `source/` are unchanged copies. The
original runner/admission source is retained for audit; the portable tools below
use the data frontend directly and ordinary Halo CLI training.

The first fixed-seed reconstruction failed the raw original byte hash because
its controller used default JSON whitespace instead of the original compact
serializer:49,259,901bytes,
`f72575107f59ee1aaa294bf35fc31d4a65fa69000f2d2fbd15fec0ce999cc988`.
`data/reconstruction-report.json` and `data/failed-regeneration-driver.py` preserve
that failure unchanged. Reserializing only the1440 recovered original objects
with that failed serializer reproduces exactly the same f725… bytes and size;
reserializing them with the original compact serializer reproduces every original
line and the exact8a676… hash. This proves a whitespace-only controller error,
with identical ordered record content. The diagnostic is retained in
`data/recovered-object-serialization-diagnostic.json`.

The exact original generation plan `aff4c1c8…` and controller were recovered from
recorded TRAIN-only Git artifacts and preserved in `lineage/`. The original
controller explicitly used compact sorted-key JSON, root620001,16coverage and
3preservation batches. Its complete20-source import closure verifies all12 added
import dependencies;19of20 generation sources match this bundle. The one
historical difference is `composition.py`:original generation used8136bytes,
while actual E500 training used the8340byte source frozen here. Corpus generation
and all selected rows remain guarded by their exact original hashes. Original
plan/driver/freeze receipts remain historical evidence; this portable command uses
the actual E500 training sources and original serialization.

The exact original files are recovered in `recovered-original-inputs/`. The
recovered-file frontend route passed and is recorded in
`verified-data/reconstruction-report.json`; TRAIN and internal CE rows are in
`verified-data/train.jsonl` and `verified-data/test.jsonl`. The one authorized fresh
fixed-seed verification after the mechanical serializer repair is retained in
`verified-generation-after-serializer-fix/`; its report passed every exact original corpus, selected corpus, raw manifest/audit
and split check. The six original/selected/manifest/audit/TRAIN/CE files also
match the recovered-file frontend route byte for byte.
No seed, lesson, world, variant, target or row selection was changed.

## Portable data and training route

Run with Python3.12. Corpus reconstruction needs only the standard library. Use a
fresh output directory; all mismatches stop the tool. `test.jsonl` always means
internal teacher-forced CE, never competition TEST.

```bash
python generate_data.py --source /absolute/original-source-trajectories.jsonl --output /absolute/fresh-verified-data
```

The from-scratch route uses the exact original serializer and fixed seed:

```bash
python generate_data.py --regenerate-original --output /absolute/fresh-generated-data
```

Both commands check exact original8a676… bytes, reconstructs the selected175193…
bytes, all group partitions and selected prefixes, and verifies the original raw
manifest/audit hashes. It writes TRAIN3447rows /1115worlds /1307variants and
internalCE393rows /133worlds /133variants without selecting new rows.

With the three original tokenizer assets already present locally, run the
original Arrow exporter in the pinned original training runtime:

```bash
python prepare.py export-arrow --original-source /absolute/original-source-trajectories.jsonl --base-assets /absolute/gemma-base-assets --output /absolute/fresh-arrow-bundle
python prepare.py recipe --bundle /absolute/fresh-arrow-bundle --checkpoints /absolute/new-training/checkpoints --output /absolute/new-training/sft.json
```

The original runtime packages recorded in lineage are Halo1.3.0,
transformers5.24.1, datasets5.0.1, torch2.11.0+cu130 and trl1.14.2. A public immutable
OCI image for this exact training runtime is not yet verified. The inference
runtime5.19 is not a substitute. Export and fresh native all-row proof have not
been executed here. `source/competition/ledgerpe_assisted/alignment.py` and
`source/competition/ledgerpay/training_alignment.py` retain the native CPU proof
implementation, including exact tokenizer pins and final actor/JSON/EOS ownership.
The original trainer should only receive data after that proof passes in the
actual target runtime. The exporter checks saved Arrow values, not byte-identical
Arrow serialization or native token masks.

To reproduce the original training method, in an already supplied compatible
Halo runtime with required GPUs and local/public base assets, the ordinary
command is:

```bash
halo launch sft /absolute/new-training/sft.json -n 1 --report_to=none
```

This command is documentation, and was not run. Recipe preparation preserves all44
original settings except three explicitly declared filesystem relocations. The
historical run additionally replayed step500 from its own checkpoint499 using
`--resume_from_checkpoint=/absolute/new-training/checkpoints/checkpoint-499`;
retain the first final checkpoint separately before that replay. Never initialize
this run from a public mixed500 or contrastive500 adapter. Retraining does not
establish byte identity of the adapter; the exact artifact route above does.

`MODEL_CARD.draft.md` and `DATASET_CARD.draft.md` state provenance, method,
limitations and placeholder publication fields. `release-status.json` tracks
remaining dependencies. Provider recovery scripts and failed-reconstruction
records are preparation evidence, not a credential-free public generation step.
No protected TEST/canary payload is included.
