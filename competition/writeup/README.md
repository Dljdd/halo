---
title: LedgerPay competition writeup
sdk: static
app_file: index.html
---

# LedgerPay writeup preview

This static page renders the [source writeup](../WRITEUP.md). It uses no JavaScript,
external fonts, analytics, images or live service calls. The draft badge and private
repository links identify it as a review artifact. Nothing here publishes a Space.

From the repository root, regenerate it with Python 3.12 and `markdown-it-py`, which
is already included in the Halo image:

```bash
python competition/writeup/build.py
python competition/writeup/build.py --check
python -m unittest competition.writeup.test_build
```

The build is deterministic and reads facts only from `competition/WRITEUP.md`.
Run it again after changing the source. `--check` returns a nonzero status for a
stale page. Its HTML metadata records the source file's SHA256.

Relative repository links default to the private `Dljdd/halo-private` work branch.
For a future approved release, explicitly set the public code URL before building:

```bash
CODE_REPOSITORY_URL=https://github.com/Dljdd/halo/blob/work python competition/writeup/build.py
```

Use the actual final branch when that differs from `work`. The setting changes
links only. Use the same setting with `--check`. Publication, final source review,
and approval remain separate steps.
The Space configuration needs no hardware, secret or account settings.
