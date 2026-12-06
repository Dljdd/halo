# SFT alignment CPU proof attempts

Both attempts use the same twelve existing training cases and their 28 expert
decisions. No new final-test data was supplied. Each folder retains the exact
script, launcher, reviewed plan, recipe, result and alignment helper source.
The [manifest](manifest.json) hashes these files; the plans identify the other
mounted metadata assets.

[Attempt 01](attempt01/result.json) failed an incorrect internal assumption:
it required every actor-prefill token to be masked. Stock Halo's padded
completion policy intentionally sets `include_marker: true`.

[Attempt 02](attempt02/result.json) passed the corrected native ownership
contract. Expected boundaries came independently from the pristine historical
rendering plus the known final assistant prefix, not from collator labels.
Exactly the final actor marker, JSON body and turn terminator receive labels.
All earlier history, user observations and padding remain masked. No Halo
policy was changed or skipped.

The successful proof checked seven actor-marker tokens per decision: 196
marker tokens, 2,469 JSON tokens and 28 terminators. It masked 33,740 historical
tokens, and the padded batch additionally checked 11,979 padding tokens. Both
batch sizes had zero ownership mismatches. The result includes bounded marker
position/token/label diagnostics and the actual stock policy source hash.

The full verified helper hash is
`5d22f0579ce8c448b33434ab02b363ca5ef0b3abe0a89a5e9bbce5507083aa21`.
The observed stock completion-policy hash is
`bbce22331ad55bf2f69bb31f0e5b14b76b609b1ad1196def147de15daf362987`.
These identify the executed files. Later mechanical additions to the helper
require another full-data proof before training.

[Tokenizer provenance](tokenizer-provenance.json) distinguishes the first
attempt's saved checkpoint tokenizer configuration from the second attempt's
pristine pinned public configuration. Their serialized config bytes differ;
the tokenizer engine and original chat-template bytes are identical. The
second attempt resolved only reviewed metadata through an offline-seeded
standard Hugging Face cache. Its GPU recipe stayed unchanged, with bf16;
`use_cpu: true` was applied only inside the CPU verifier.

This evidence verifies rendering, binary Arrow split preservation and native
assistant-label ownership for this small cohort. It loads no model weights,
runs no model forward or backward pass, and establishes no quality gain. The
entire replacement dataset must pass the runtime verifier separately.
