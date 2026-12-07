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
