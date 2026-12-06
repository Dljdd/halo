# Actual Halo collator proof

`result.json` records the single bounded CPU invocation in the pinned stock Halo image.
`check.py` is the exact proof source (its SHA-256 is retained in the result). It uses
Halo's actual tokenizer, collator factory and padded completion-only collator.
The independent oracle assigns ownership using per-message template prefixes and
fast-tokenizer character offsets; it does not reuse Halo's completion span resolver.

All 600 stored SFT rows were checked with production batch size 1 and a batch-4 padding
stress check. All user/system/BOS/padding labels were masked; all 1,400 assistant JSON
actions and their EOS labels were supervised. Assistant-owned headers and trailing
whitespace may be masked or supervised. No weights, model forward or GPU was used.
This proves labels for this dataset and recipe, not learned task quality.

The proof used the checkpoint-2 tokenizer (its three asset hashes match the SFT20
candidate) and the public pinned model config. Generation configuration was derived
from that config, with EOS IDs 1 and 106. The proof recipe and executed SFT20 recipe
share all mask-relevant settings: completion-only, unpacked, assistant marker, pad
token, context limit and batch size. Their output/checkpoint schedules differ.
Inputs are referenced by hashes and are not committed here. A clean rerun needs those
public/released assets; private development assets are not judge-accessible yet.

Inside the same Halo image, with the recorded assets mounted read-only:

```bash
python check.py --train /proof/train.jsonl --tokenizer /proof/checkpoint-2 \
  --model-config /proof/config.json --recipe /proof/gemma-sft.yaml \
  --output /tmp/collator-mask-check.json
```
