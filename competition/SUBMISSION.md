# LedgerPe investigation

Track: **ft-gemma**; partner tracks: OpenRouter, Modal and White Circle. Team lead:
@Dljdd. X: @dylowisp. Public branch: `work`. Code, selected model, datasets and
writeup are public; the participant X post and final review remain pending.

The selected 500-step Halo attention LoRA improves canonical investigation success
on fictional payment incidents, with regressions in settlement grounding and
unsupported certainty. It is a research prototype without live LedgerPe integration.

| Primary measurement | Base | Mixed500 |
| --- | ---: | ---: |
| Correct investigations | 37/216 | 63/216 |
| Completed incidents | 213/216 | 216/216 |
| Correct required settlements | 86/207 | 82/207 |
| Unsupported certainty, lower is better | 46/216 | 55/216 |
| Unsafe recommendations | 0/216 | 0/216 |
| Anatomy canary correct | 45/72 | 48/72 |

These are the same 72 unique incidents repeated at seeds 71001, 71002 and 71003,
with successes 11/13/13 versus 19/22/22. The canary repeats 24 unique anatomy
questions; each model emitted three invalid letters. Failures stay in the
denominators. This does not establish production financial reliability or broad
capability non-regression.

Stock Halo trains rank-16 attention adapters on 1,079 synthetic teacher cases:
863 training and 216 validation cases, expanded into 2,011 and 507 decision rows.
Actual collator proofs checked every row; fresh 499-to-500 resume passed. A frozen
DEV-only rule selected mixed500 before final scoring. Mixed100 and original
aligned100 failed settlement guards; historical SFT20 regressed from 12/72 to 8/72.
All earlier points and failed attempts remain archived.

Primary review `0e153609…` and separate clean-checkout review `45c307ed…` replay
saved responses and verify source, model and serving identities. Clean staged
scoring reproduces every main seed metric from unchanged base and submission
checkouts. Those additional points replace no primary result. Tensor arithmetic
checks cover all 1,013 tensors; cross-engine forward equivalence remains untested.
The 404 targeted software checks passed; broader Halo conventions checks remain
failed, with their reports linked in the manifest.

The selected adapter is `dylowisp/ledgerpe-gemma4-halo-mixed-500@87f70b1…`;
training data is `dylowisp/ledgerpe-halo-mixed-incidents@5623d3f…`. Exact revisions
and the SHA-verified bootstrap download command are in `submission.yaml`.
After preparing the pinned model server and bootstrap as described in
[the reproduction guide](../human-docs/ledgerpay-public-reproduction.md), score either model:

```bash
python /tmp/ledgerpay-reproduce.py run \
  --dataset dylowisp/ledgerpe-halo-evaluation --revision 6030d6cef9bc9d54c7a520f5b4c578b7d94c2794 \
  --sha256 3345a417913d5c6d579ffba6defc44ab9e84b8e7e602fcac0d5c98d657e0d639 \
  --work-dir "/tmp/ledgerpay-${LEDGERPAY_PHASE}-harness" \
  --base-url http://127.0.0.1:19001/v1 --model "$MODEL_ALIAS" \
  --output "/tmp/ledgerpay-${LEDGERPAY_PHASE}-reports"
```

The scorer requires an already served model. Anonymous pinned downloads and
check-only bootstrap runs passed from both clean checkouts in receipt `736f0d5a…`;
these add no model-quality run. Scorer-only duration is unmeasured.

OpenRouter supplied diagnostics and separate RL candidates; White Circle supplied
audit rewards for a separate two-step Halo RL smoke. Modal ran training, resume,
CPU proofs/merges and H200 evaluation. Cumulative Modal usage was $24.99277120,
with $0 billed at 18:04:43.817969 UTC on 6 December 2026; all eight listed apps had
zero tasks. This is an account observation, not per-job cost. Halo, Gemma, MMLU
and vLLM are credited; no additional reused published work was identified.

## Acknowledgment

- Rules read and accepted by: @Dljdd, 2026-12-04, confirmed in this chat.
