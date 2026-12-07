# LedgerPe investigation playground

An offline, read-only rules demonstration of a payment investigation. Choose an on-ramp, off-ramp or swap; reveal local evidence; reconcile each leg; and inspect the exact records supporting the next step. Unknown balances remain unknown until the records support them.

This is a simulator using fictional training examples. It does not run the trained model, connect to a payment system, move funds or demonstrate model accuracy. Its only assets are `index.html` and `examples.js`; no credentials, external JavaScript, CDN or external requests are needed.

Serve this directory with any local static server, then open its local URL. For example, with Python 3.12:

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory competition/demo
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

## Optional recorded development replay

The rules tour remains the default. `recorded.js` currently contains `null`, so
the recorded-model mode is hidden. No actual saved model outputs are bundled by
this change. Synthetic browser fixtures are written only under `/tmp` for tests.

After an actual three-arm DEV run finishes and passes independent review, the
custodian can generate a separate data file. The builder requires the explicitly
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

Review the generated file before replacing the `recorded.js` placeholder. The
view labels these as recorded development outcomes, not a live model,
production integration or independent test. It shows exact requests/responses,
actual lookup observations, unmodified canonical audit fields and lossless
decimal model-reported balances. Malformed/transport/budget failures remain
visible. Only observed citations link to evidence; unseen citations stay marked
unverified. No model-supplied string becomes HTML or a DOM selector.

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
