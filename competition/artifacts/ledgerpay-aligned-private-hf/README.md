# Private dataset and model upload-time metadata

These snapshots record the verified private uploads:

- Dataset: `dylowisp/ledgerpay-halo-aligned-incidents`, revision
  `c6ea65e43e737693a52df15269a22db177802eae`.
- Model: `dylowisp/ledgerpay-gemma4-halo-aligned`, revision
  `9ecbb76870b37ce923e46fb25260294688edf6e1`.

Both exact stage manifests and upload receipts are retained. Local payload
sizes and SHA256 values were checked again for all 38 dataset files and 24
model files, then compared with every remote-verification receipt entry.
Both receipts state that existing repositories were unchanged. This archive
made no new API calls.

The [dataset card](dataset-card-upload-time.md.txt) and
[model card](model-card-upload-time.md.txt) preserve the exact uploaded README
bytes. They are stored as text snapshots because their relative links resolve
inside their respective Hugging Face repositories. The model's upload-time
card explicitly states that quality remains unmeasured. Later evaluation or
primary-model card changes must use a separate revision and preserve these
snapshots. The [notices](model-NOTICE.txt) retain the Halo attribution.

Stage manifests retain their original pre-upload status fields. The later
receipts establish the private uploads; historical flags were not rewritten.
[summary.json](summary.json) records repository revisions and verification
scope, while [manifest.json](manifest.json) hashes the archived metadata.

No weights, optimizer state, tokenizer binary, raw JSONL or Arrow payloads are
stored here. The manifests contain file names and hashes, not those files.
