# LedgerPe investigation playground

An offline, read-only payment investigation playground with a rules tour and recorded model outputs. Choose an on-ramp, off-ramp or swap; reveal local evidence; reconcile each leg; and inspect the supporting records.

The rules tour uses fictional training examples. The recorded mode replays saved development responses. Neither runs live inference, connects to a payment system or moves funds. Five local HTML, JavaScript and CSS assets supply both modes; no credentials, CDN or external requests are needed.

Serve this directory with any local static server, then open its local URL. For example, with Python 3.12:

```sh
python -m http.server 3000 --bind 127.0.0.1 --directory competition/demo
```

The examples come from `primitive_curriculum.build_curriculum(seed=62001, count=480)`, a training-only generator. The existing rules teacher supplies each visible evidence prefix. The builder validates the complete traces with the unchanged canonical scorer and exports no expected-answer fields. This fixture validation is not a trained-model result. The generated file records the original source commit and the relevant module hashes. No final evaluation fixtures were read to build this demo.

Regenerate the fixture from the repository root in the existing Python environment:

```sh
python -m competition.demo.build_examples
```

The browser check requires the existing `playwright` Node package and Chromium at `/usr/bin/chromium`. It starts a temporary loopback-only server and tests all three flows at desktop and mobile sizes, native keyboard controls, lookup limits, citations, unknown balances, reset, and absence of external requests. It writes screenshots and a JSON receipt outside the repository:

```sh
node competition/demo/test_demo.cjs
# /tmp/ledgerpe-demo-check/{demo-1440.png,demo-390.png,checks.json}
```

All amounts use integer asset minor units. Assets, networks and identifiers are fictional. The demo supplies no token precision, exchange-rate conversion or production policy.

## Recorded development replay

The rules tour remains the default. `recorded.js` contains the first DEV case of
each flow from the sealed manifest, with every base/current/candidate outcome.
All 36 cases for all three models passed independent raw-response replay before
these examples were selected. The new candidate failed its development gate;
the existing mixed500 model remains selected.

The actual review SHA256 is
`808e138a0ab6b42b11ad2be723f68a296ecb96b10362fd2549c1d784e2505f9c`;
the recorded payload SHA256 is
`27579e34eb8627b5bde9a770709de16ca34880dadbfb66c63bb0817a04348cb3`.
Eighteen desktop/mobile flow-and-model checks verified exact raw responses,
observations, balances, audits, keyboard controls and absence of external calls.
These examples are development evidence, not an independent test or an accuracy
estimate. Synthetic browser fixtures remain separate test data under `/tmp`.

To reproduce a reviewed three-arm DEV replay, the builder requires the explicitly
pinned review receipt, matching manifest/plan, report hashes and serving/weight
copy metadata. It replays every DEV response through the unchanged protocol,
session and canonical scorer before selecting examples. The fixed sample rule
is the first DEV case in each flow in sealed manifest order, retaining all base,
current and candidate outcomes, including failures. It never opens TEST/canary
payloads or makes a model request.

```sh
python -m competition.demo.build_recorded \
  --evaluation-manifest /tmp/DEV-BUNDLE/evaluation_manifest.json \
  --reports /tmp/COMPLETED-DEV-REPORTS \
  --independent-review /tmp/REVIEW/independent-review.json \
  --review-sha256 EXPLICIT_REVIEW_SHA256 --plan /tmp/REVIEWED-PLAN.json \
  --output /tmp/reviewed-recorded.js
```

Review the generated file before replacing `recorded.js`. The
view labels these as recorded development outcomes, not a live model,
production integration or independent test. It shows exact requests/responses,
actual lookup observations, unmodified canonical audit fields and lossless
decimal model-reported balances. Malformed/transport/budget failures remain
visible. Only observed citations link to evidence; unseen citations stay marked
unverified. No model-supplied string becomes HTML or a DOM selector.

The recorded view also checks each reported leg's arithmetic using exact integer
strings: confirmed + remaining must equal the disclosed gross − fee. A mismatch
is flagged without correcting any value. Missing or duplicate claims and contract
amounts beyond JavaScript's exact integer range remain unchecked. This local
arithmetic fact check establishes neither evidence support nor model accuracy;
the original canonical audit and raw responses remain unchanged.

`node competition/demo/test_arithmetic.cjs` exercises this flag with synthetic
correct, inconsistent, missing, duplicate and oversized integer claims at desktop
and mobile sizes. It does not open the actual replay data file. Use a fresh output
path through `LEDGERPE_ARITHMETIC_CHECK_OUTPUT` to preserve previous screenshots.

Offline synthetic checks:

```sh
python -m unittest competition.demo.test_recorded -v
mkdir -p /tmp/ledgerpe-recorded-check
python -m competition.demo.test_recorded --write-synthetic-browser-fixture
mv /tmp/ledgerpe-recorded-synthetic.js /tmp/ledgerpe-recorded-check/
node competition/demo/test_recorded.cjs
```

The browser tests mark their synthetic fixture explicitly. They check desktop,
mobile, keyboard, hidden-by-default mode, all model roles, preserved failures,
exact large integers, inert hostile text, citation behavior and zero external
requests. The scripts reuse the existing Playwright/Chromium installation.
