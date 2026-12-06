---
title: LedgerPe competition writeup
sdk: static
app_file: index.html
---

# LedgerPe static writeup

This static page renders the [source writeup](../WRITEUP.md). It uses no JavaScript,
external fonts, analytics, images or live service calls. Preview rendering uses a
draft badge and private repository links. Release rendering uses a research-prototype
badge and the reviewed public code URL. Building files does not publish a Space.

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
For the participant-approved release, use the explicit release setting:

```bash
python competition/writeup/build.py --release --code-repository-url https://github.com/Dljdd/halo/blob/work
python competition/writeup/build.py --release --code-repository-url https://github.com/Dljdd/halo/blob/work --check
```

Release rendering requires the reviewed `Dljdd/halo` work-branch URL and keeps
the source SHA256 metadata. It changes labels and links, without changing results.
Publication verification remains a separate recorded step.
The Space configuration needs no hardware, secret or account settings.
