# Exact E500 parent — isolated source recipe

This directory contains the frozen original 14-source training roster and explicit
generation import dependencies, local generation/export/recipe tools, original
44-field recipe and provenance metadata. It contains no adapter or raw corpus.
The portable scripts locate all dependencies relative to this directory and run
in their own Python process. Preserved historical provider runners are audit
source only; the portable route never calls them.

The current authoritative preparation plan contains 55 proposed files: 44
code/docs/metadata files, nine dataset files and two model files. The refreshed
assembly rehashed all 44 source/metadata entries and checked the payload entries'
declared identities and local sizes without reading or copying their bodies.
`metadata-refresh.json` records the scope. `preparation-evidence/` preserves the
current upstream README, plan, release status and validation report; their local
recovered-file paths and 55-file checks describe that upstream preparation, not
payloads distributed in this source tree or a new execution here.

The required exact parent adapter is 23,013,024 bytes SHA256
`01c3ce84f7f84f6e73bb4ccc8f49738ed12b93f41cd40570f189acf6f9d39b7a`;
config 7742 bytes SHA256
`1f2f925a2e61ec93f79be174e81ba9b43f3748adaf82a97360c6a1a010396ff9`.
Public mixed500 and contrastive500 are different experiments. Parent public
repo/revision are pending in the root asset manifest; no existing asset is used
as a substitute.

The authoritative preparation has recovered the exact original adapter/config and
seven original input files locally. Its recovered-file frontend route passed,
and the one authorized fresh fixed-seed reconstruction after the serializer repair
passed the exact original/selected corpus, raw manifest/audit and split checks.
All six original/selected/manifest/audit/TRAIN/internal-CE artifacts matched the
recovered-file route byte for byte. This resolves local artifact recovery and
fixed-seed generation gaps; public distribution and native alignment remain open.

From any working directory, with Python3.12:

```sh
python -B recipes/e500/generate_data.py --regenerate-original --output /scratch/fresh-e500-data
```

Use absolute paths to the script when outside this checkout. Alternatively use
`--source /public/exact-original-source-trajectories.jsonl` instead of
`--regenerate-original`. Generation uses fixed root 620001, original compact sorted
JSON serialization, 16 coverage/3 preservation batches and split 42. Every raw,
selected, manifest/audit and group/split identity is guarded. TRAIN has 3447 rows,
1115 worlds/1307 variants; internal CE has 393 rows, 133 worlds/133 variants. The split
named `test` always means teacher-forced internal CE, never competition TEST.

The first independent fixed-seed check failed because its controller used default
JSON whitespace. A later mechanical serializer repair reproduced all original
ordered objects/bytes and selected/split artifacts exactly. Neither changes the
method nor establishes native training. No new generation was run during this
assembly.

The initial failure remains in `lineage/first-serializer-failure.json`: it produced
49,259,901 bytes at `f72575107f59ee1aaa294bf35fc31d4a65fa69000f2d2fbd15fec0ce999cc988`.
The original compact serializer reconstructs 48,609,541 bytes at
`8a676643b862db76e461ebe40d0921254eb49f175446605c14b1109da458ae92`.
`lineage/serializer-diagnostic.json` retains the recovered-object reserialization
diagnosis, and `lineage/fresh-fixed-seed-reproduction.json` retains the successful
single verification. These are historical preparation records, not fresh native
proofs or quality measurements.

All 14 actual E500 training sources remain pinned. The separately recovered
original generation import closure has 20 files: 19 match these training-era
sources, while `composition.py` was originally 8,136 bytes at
`21d85a4db94faeeb4f65d80f68ba4aef3054435eea1c3d6cccdc4ce08050f491`;
the actual E500 training version preserved here is 8,340 bytes at
`af9891622d19c7433d16164a2ea434def9ad9619fe09c74ea86748961c4fe952`.
The 12 explicit added import dependencies match the original generation receipt.
The portable generator uses the preserved training sources plus the original
compact serializer, and exact corpus hashes guard every result. This is not a
claim that all 20 historical generation-source versions are identical.

With the three exact local tokenizer assets and actual compatible training runtime:

```sh
python -B recipes/e500/prepare.py export-arrow --original-source /public/exact-original-source-trajectories.jsonl --base-assets /public/base-assets --output /scratch/fresh-e500-arrow
python -B recipes/e500/prepare.py recipe --bundle /scratch/fresh-e500-arrow --checkpoints /scratch/e500-training/checkpoints --output /scratch/e500-sft.json
halo launch sft /scratch/e500-sft.json -n 1 --report_to=none
```

Export verifies original frontend/saved Arrow values; it is not a native all-row
token/mask proof. Run the preserved alignment proof in the actual target runtime
before training. The original run used Halo 1.3.0, Transformers 5.24.1,
Torch 2.11.0+cu130, datasets 5.0.1 and TRL 1.14.2. No compatible public immutable
training image is yet verified. The inference 5.19 image is a different runtime.
The historical original final step was also replayed from its own checkpoint 499;
retain the initial step 500 checkpoint separately before any such replay. A new
training run does not prove byte identity with the exact parent adapter.

For authorized exact local parent inputs, `prepare.py attach-adapter --input
/public/exact-e500 --output /scratch/fresh-e500-adapter` verifies/copies only the
two pinned files without loading a model. Source preparation performs no network,
provider job, model inference, training, native proof or publication.
