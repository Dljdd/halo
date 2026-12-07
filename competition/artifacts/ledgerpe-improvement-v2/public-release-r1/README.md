# Three public updates and anonymous verification

This packet records three distinct public updates. It does not change model
selection or replace any earlier experiment result.

| Asset | Exact public revision | Anonymous verification |
|---|---|---|
| TRAIN dataset `dylowisp/ledgerpe-halo-contrastive-incidents` | `91dc125644ec81e22679ccbc923f560cef6c0dfe` | All 38 metadata records and all 38 full file bodies |
| Rejected experimental adapter `dylowisp/ledgerpe-gemma4-halo-contrastive-500` | `ad36541d8ed92bff9ecace2953bd0c0d8d5364ca` | All 31 metadata records and all 31 full file bodies |
| Existing public model `dylowisp/ledgerpe-gemma4-halo-mixed-500` | `b40e92db6b7c70d1d560ecf8c2f9e3a343132e67` | All 25 metadata records; the updated README full body |

[The anonymous receipt](anonymous/receipt.json) binds 94 file metadata records
and 70 complete downloaded bodies, 134,014,976 bytes. Every staged body SHA256,
Git blob identity and applicable LFS identity matched. The original current
model's other 24 entries were checked through metadata. Only its updated README
body was downloaded.
The current evaluated weight pin remains
`87f70b1d7b8b278d377b18db93fc224a63fdb2b5`.

The check ran in a separate Python 3.12 container without the seven credential
environment values or provider Authorization headers. Only bounded HTTPS GETs to
Hugging Face and its allowed HTTPS redirects were used. No model calls, uploads,
repository mutations or pickle/code execution occurred. Full downloaded TRAIN,
checkpoint, optimizer and tokenizer bodies stay outside Git. The public cards,
API metadata, exact download hashes and [verification source](anonymous/check.py)
are retained here. This proves pinned public retrieval, not model quality.

The TRAIN and rejected-model visibility changes preserved their existing content
revisions. Their publication receipts remain separate from the private upload
records. The rejected model's original post-upload guard stopped because Hugging
Face added its tokenizer LFS tracking rule to `.gitattributes`. That original
failure and `original_verifier_passed: false` are preserved. Subsequent read-only
reconciliation verified the completed upload and exact managed append; it did
not repeat the upload or fabricate an original guard pass.

`journals/` preserves the private upload and publication event files, including the
stopped evaluation-repository create attempt. The latter records are historical;
this anonymous check makes no claim about a later evaluation-repository release.
`logs/` retains full stdout/stderr and helper-test logs with deterministic gzip.
`source-and-storage-inventory.json` records original and stored byte counts/hashes
for copied evidence, including decompressed log identities.

The README-only update on the existing current model inserts the material
confirmation disclosure after its H1. Every original card byte remains in order,
including the historical primary task result from 37/216 to 63/216. The new disclosure reports
task success from 18/216 to 27/216 alongside completion from 216/216 to 191/216,
supported settlements at 0/180 in both arms and unsupported certainty from
12/216 to 72/216. It preserves failed-candidate
exclusion and the distinct 72-case/24-question repeated statistical units. All
24 non-README file identities stayed unchanged. This update does not republish
weights or promote the rejected candidate.

The separate [r2 demo evidence](../demo-replay/r2/README.md) retains all 18 actual
DEV replay UI points after the arithmetic display flag was added. Earlier demo
and release evidence remains unchanged.
