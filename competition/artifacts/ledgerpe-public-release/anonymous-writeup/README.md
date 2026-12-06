# Anonymous LedgerPe writeup verification

The original read-only check captured six successful anonymous HTTP responses: public static Space metadata, all four repository files, and the live page. All repository files match the approved publication bytes. The strict live-page equality check failed because Hugging Face adds a creator-variable script and four social-preview tags to the HTML head.

The separate offline r2 check preserves those raw responses. It removes exactly the two reviewed literal head insertions once each, verifies the complete normalized HTML against the uploaded SHA256, and checks the unchanged body and source hash. No other normalization, network request or source change occurs. The raw live page remains different from the repository HTML; both hashes are recorded.

The publication revision is `682721d9bdabff2d2dd9cac2c9fbaf7078aa47b7`. The r2 receipt retains SHA256 `c2b5ad755628bc0ce3c8e658fbf628d79b8941041e1c5b79e136d0696f1df067`. Raw HTML and README captures use deterministic gzip to preserve their bytes without treating their remote relative links as local documentation.
