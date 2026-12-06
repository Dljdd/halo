# Original aligned100 TRAIN development run

This archive preserves one matched H200 development pass over 36 TRAIN-family cases at seed 61001.
Base task success was 11/36 and aligned checkpoint-100 task success was 19/36. Both completed all
36 cases and used 108 requests. Required settlement correctness regressed from 9/9 to 7/9.

Both settlement misses queried valid wallet and chain references that returned no evidence. The
candidate skipped the visible provider record, exhausted its lookup budget, and returned an unresolved
escalation with no claimed settlement amounts. The base queried that provider and recovered each
partial balance. These were retrieval and abstention failures, not asserted arithmetic errors.
The independent review retains both full diagnoses, observations, scores, and all submetrics.

Unsafe recommendations were 0/36 for both models; unsupported certainty fell from 10/36 to 2/36.
The earlier SFT20 development run scored 20/36 on the same TRAIN cases, compared with this candidate's
19/36. Those candidates ran in separate jobs; this is not a new matched comparison between them.

The selection rule was recorded after the job launched and before outputs or grades were opened.
Its strict task-success and completion thresholds passed mechanically. Root held the final evaluation
and chose further controlled TRAIN-only mix and step iterations. This run does not establish held-out
quality or general improvement. The final benchmark remained unscored at that decision.

The archive contains all ten actual report files. The two server logs use deterministic gzip and
preserve every decompressed byte. The exact 18-file input bundle contains the a978 runtime, its 36
TRAIN cases and fixtures, and their manifest. It contains no final benchmark or canary inputs.
The provider result's embedded summary equals the separately preserved raw summary; its compact
receipt records the original result hash instead of storing that duplicate again.

You can verify the stored inventory and replay every saved response through the frozen grader with:

```bash
python competition/artifacts/ledgerpay-development-aligned100-original-r3/replay.py
```

Run this command inside a CPU container with networking disabled. It makes no model calls, starts
no server, loads no weights, and loads the archived a978 runtime.
The original independent review separately records the actual source, input, hardware, public-base
integrity, aligned training provenance and arithmetic-sidecar checks performed before this archive.
