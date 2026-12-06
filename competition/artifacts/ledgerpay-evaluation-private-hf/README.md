# Private evaluation package upload evidence

Eight evaluation-package files were uploaded to the private HF dataset repository
`dylowisp/ledgerpay-halo-evaluation` at revision
`a3ef26c5cedd774dc083ceaf54d65c99cf9ab9e1`. The root task verified their remote
hash bindings. This directory preserves metadata only: the exact staging inventory,
upload receipt, uploaded dataset card and pre-upload binding file. It contains no
harness ZIP, raw final fixtures, training data, model weights or credentials.

`dataset-card.md.txt` is the exact uploaded README. Its contents remain a private
package awaiting publication review. `evaluation-bindings.json` is also preserved
exactly, including its pre-upload null revision. The actual immutable revision is
recorded in `upload-receipt.json` and `summary.json`.

The initial upload attempt rejected a relative `license_link` with HTTP400 before
payload-file upload. Its newly created private repository contained only
`.gitattributes`. After the root task checked that empty state, the retry used a
valid HTTPS license link and completed. The receipt truthfully records that an
existing repository was modified while no previously populated repository was
modified. This is an operations outcome, with no model-quality implication.

The remote archive remains pinned to SHA256
`5727c46aaeee5266875bd6cd35f4b85743044e325a1d0a727210561621f04bfb`, and the
standalone bootstrap to
`048e8cd421bb36b4c967d7634d63871ebd198d6d5ea4dcf60ca6d3ed9674672c`.
The evaluator covers the same 72-case pool over three inference passes plus a
24-question canary repeated three times. These bindings establish stored bytes.
They establish no model gain, selected candidate, server identity or public access.

Public availability remains false. A later authorized release must verify
anonymous retrieval and the full matched scoring recipe. No API, download, upload,
publication or model call was made while preparing this metadata archive.
