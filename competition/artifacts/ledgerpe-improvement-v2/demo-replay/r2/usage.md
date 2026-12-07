# Deferred actual DEV replay browser check

Prepared without opening actual DEV reports, recorded.js or TEST/canary payloads.
Only `node --check` has run; no actual-data pass is claimed.

Run after the completed DEV report has passed independent review and root has
built and reviewed the actual replay data. Supply its exact reviewed SHA256:

```sh
node /tmp/ledgerpe-check-actual-replay.cjs \
  --demo-root /workspace/halo-private/competition/demo \
  --recorded /tmp/REVIEWED-ACTUAL-recorded.js \
  --sha256 EXACT_REVIEWED_RECORDED_FILE_SHA256 \
  --output /tmp/ledgerpe-actual-replay-browser-r1
```

Use a fresh output directory. Prior screenshots/results are never overwritten.
The script serves only the five local demo assets on loopback, substituting the
supplied reviewed recorded.js bytes for that request. It does not modify the
checkout, start a model, call an endpoint/provider, install or upload anything.
No synthetic product data is injected. The data assignment is parsed as JSON,
not evaluated as JavaScript, and must identify an actual reviewed DEV run with
all base/current/candidate report/source provenance, not a synthetic fixture.

At each viewport (1440/390), it checks all three flows × all three roles. It steps
through every raw request/response and actual observation, checks the complete
canonical audit JSON without assuming correctness, verifies the model-reported
balance cells without repair, checks unsupported leg claims, links only observed
citations, preserves malformed/transport/budget failure labels, tests keyboard
activation/reset/return to rules, and rejects active model markup, external
requests, HTTP errors, page errors or horizontal overflow.

Outputs: 18 distinct full-page screenshots plus
`actual-replay-browser-checks.json` binding source/data/review/manifest hashes and
per-combination checks. Failure retains the completed checks with failed status;
there is no automatic retry. This is UI verification of a recorded DEV run, not a
new model-quality evaluation or an independent-test result.
