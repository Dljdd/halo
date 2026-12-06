# Private mixed-model backups

Both mixed-data adapters were backed up to new private HF model repositories,
with all 24 uploaded file hashes and sizes verified for each model:

| Model | Immutable private revision |
| --- | --- |
| `dylowisp/ledgerpay-gemma4-halo-mixed-100` | `1985a87aa1294861c041b42dce37aef2d99967f6` |
| `dylowisp/ledgerpay-gemma4-halo-mixed-500` | `87f70b1d7b8b278d377b18db93fc224a63fdb2b5` |

The exact [100-step receipt](100/upload-receipt.json) and
[500-step receipt](500/upload-receipt.json) record private visibility, remote
Git/LFS identity checks, and no modification of existing repositories or public
publication. Their manifests and local validations are retained beside them.
The [summary](summary.json) independently matches every immutable stage file
against the corresponding manifest and remote-verification receipt. This archive
makes no account or network request.

The [100-step card](100/card-at-backup.md.txt) and
[500-step card](500/card-at-backup.md.txt) are exact backup-time snapshots.
Their relative links belong to the complete private HF model packages, not this
metadata-only archive. Both cards preserve unmeasured model-quality status.
Staging provenance retains its historical `uploaded: false`; the later upload
receipts establish successful private backup. Completed training and finite
known-family token losses establish neither task quality nor candidate selection.
No serving, numerical merge or bitwise resume equivalence is claimed here.

Each model directory preserves checkpoint-file inventories, sanitized strict
reviews, the actual executed training config, all-row alignment proof and source
provenance. These records bind fresh checkpoint99-to-100 or checkpoint499-to-500
replay, the same 2,518-decision dataset and each actual GPU recipe. Validation
is case-disjoint known-family CE with disclosed teaching-primitive reuse.
The shared [dataset receipt](dataset-binding/upload-receipt.json) and
[dataset manifest](dataset-binding/upload-manifest.json) pin dataset revision
`5623d3f14915b07bd37808e5ea6fe9fefa0bce79` and its real runtime/split paths.

The exact executed [staging builder](source/stage-mixed-model.py.gz) is stored as
deterministic gzip; its decompressed hash and the unchanged private-only uploader
hash are in the summary. [Source references](source/code-references.json),
[100-step notices](100/NOTICE.txt), [500-step notices](500/NOTICE.txt) and
[licenses](licenses/) preserve attribution and license terms.

This folder contains metadata and small source code only. Adapter/base weights,
optimizer/scheduler/RNG payloads, tokenizer binaries, raw data, Arrow shards,
final benchmark or canary items, account credentials and billing records are absent.
