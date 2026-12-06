# Private mixed-training dataset backup

The private dataset `dylowisp/ledgerpay-halo-mixed-incidents` was uploaded at
revision `5623d3f14915b07bd37808e5ea6fe9fefa0bce79` on 6 December 2026.
The exact [upload receipt](upload-receipt.json) records all 44 remote Git/LFS
size and digest checks, private visibility, and no modification of existing
repositories or publication. The [upload manifest](upload-manifest.json) binds
all uploaded bytes. This archive independently matches that receipt and manifest
against the immutable local stage; it makes no network or account request.

The dataset contains 1,079 source cases and 2,518 decisions, split into
863/2,011 training cases/decisions and 216/507 training-validation cases/decisions.
Its [exact upload-time card](card-at-upload.md.txt) retains the planned,
UNMEASURED status of the 100/500-step experiments. The card's relative links
belong to the complete HF package; raw data and Arrow files are absent here.
The [staging provenance](provenance/package-provenance-at-staging.json) also
retains its historical `uploaded: false` flag; the later upload receipt establishes
the actual private upload. Neither historical file is rewritten after training.

[Stage validation](stage-validation.json), [code references](provenance/code-references.json),
[v2 runtime receipt](provenance/runtime-v2-stage-receipt.json), and
[v2 runtime inventory](provenance/runtime-v2-inventory.json) preserve source and
helper identities, the source/Arrow semantic checks and evaluation-cadence policy.
Validation is case-disjoint known-family CE with disclosed teaching-primitive
reuse; it is not structurally independent generalization evidence. This archive
establishes no training completion or model quality.

The [summary](summary.json) records hashes, the unchanged manifest-bound uploader
identity, visibility policy and local verification. See [NOTICE.txt](NOTICE.txt)
and [licenses](licenses/) for the copied dataset/code notices. This metadata-only
archive contains no raw JSONL, Arrow shards, tokenizer binaries, model weights,
checkpoints, final benchmark items, canary, billing data or credentials.
