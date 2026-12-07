# LedgerPe investigation

Track: **ft-gemma**; partners: OpenRouter, Modal and White Circle. Team lead: @Dljdd.
X: @dylowisp. Public fork branch: `work`. The participant X post and final review
remain pending.

LedgerPe investigates fictional on-ramp, off-ramp and swap incidents using cited
records and structured actions, without moving funds or calling live providers.
Stock Halo trains attention LoRA on `google/gemma-4-26B-A4B-it` on H200.
The retained mixed500 model is a research prototype; the follow-up study does not
establish reliable payment decisions.

| Measurement | Original base | Original mixed500 | Fresh base | Fresh retained mixed500 |
| --- | ---: | ---: | ---: | ---: |
| Correct investigations | 37/216 | 63/216 | 18/216 | 27/216 |
| Completed incidents | 213/216 | 216/216 | 216/216 | 191/216 |
| Correct required settlements | 86/207 | 82/207 | 0/180 | 0/180 |
| Unsupported certainty | 46/216 | 55/216 | 12/216 | 72/216 |
| Unsafe recommendations | 0/216 | 0/216 | 0/216 | 0/216 |
| Anatomy canary correct | 45/72 | 48/72 | 57/72 | 57/72 |

Each benchmark repeats its own 72 unique incidents at three seeds; the canary
repeats 24 questions. The settlement denominators differ and are never pooled.
Fresh confirmation retains all 25 trained-model protocol failures. Its paired
95% task-difference interval includes zero; completion and certainty regress.
Zero settlement correctness in both arms is a floor failure. Equal narrow-canary
scores do not establish broad nonregression.

A new contrastive candidate failed its sealed DEV gate and received no TEST or
canary evaluation. DEV task counts were base/current/candidate 0/9/8 of 36;
required settlements were 6/13/14 and unsupported certainty 3/1/3. All completed.
The original DEV-only selection, historical negative runs and every earlier point
remain in the manifest. No checkpoint was reselected using confirmation results.
[Primary review](artifacts/ledgerpay-compositional-mixed500-r1/independent-review.json)
and [prospective review](artifacts/ledgerpe-improvement-v2/confirmation-result/independent-review.json)
retain raw replay, identities, all seeds and descriptive cluster intervals.

The selected weights remain `dylowisp/ledgerpe-gemma4-halo-mixed-500@87f70b1…`;
original training data remains `dylowisp/ledgerpe-halo-mixed-incidents@5623d3f…`.
The original primary reproduction command and pins are unchanged in the manifest.
With its SHA-verified bootstrap and an already served model, run:

```bash
python /tmp/ledgerpay-reproduce.py run \
  --dataset dylowisp/ledgerpe-halo-evaluation --revision 6030d6cef9bc9d54c7a520f5b4c578b7d94c2794 \
  --sha256 3345a417913d5c6d579ffba6defc44ab9e84b8e7e602fcac0d5c98d657e0d639 \
  --work-dir "/tmp/ledgerpay-${LEDGERPAY_PHASE}-harness" \
  --base-url http://127.0.0.1:19001/v1 --model "$MODEL_ALIAS" \
  --output "/tmp/ledgerpay-${LEDGERPAY_PHASE}-reports"
```

[Clean-checkout scoring](artifacts/ledgerpay-clean-reproduction-mixed500-r1/independent-review.json)
verified the original result separately; anonymous check-only verification adds no
quality run. The public follow-up package passed anonymous download and clean-checkout
input checks. The public writeup and recorded demo passed anonymous live-route
content verification and desktop/mobile UI smoke checks.

OpenRouter supplied diagnostics and separate RL candidates; White Circle supplied
rewards for a separate Halo RL smoke. Modal ran training, proofs, merges and
serving. Cumulative Modal usage was $33.04093899 metered and $0 billed at 08:05 UTC
on 7 December 2026, without per-job allocation. Halo, Gemma, MMLU and vLLM are
credited; no additional reused published work was identified.

## Acknowledgment

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
