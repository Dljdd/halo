# Ledgerpe — Halo `ft-gemma`, private release preparation

Team lead: @Dljdd; X/Hugging Face: @dylowisp. The original all-four-control confirmation remains false.
Root approved private staging for a limited claim of measured improvement over
BASE and the E500 parent, with every control and the failed criterion retained.
The current phase authorizes no public writes. Asset refs stay null until actual
immutable readback. No weights, raw corpora or protected evaluation payloads are
inside this source tree.

DEV uses48 unique cases at seed500001: base14, current31, prior D36, E50036,
closed J9634 and new K9641 task successes. The four R9 controls and closed prior
candidate are historical; only K96 was newly evaluated for DEV. All completed48,
handled36/36 required settlements, and had zero invalid citations or unsupported
certainty; prior D had one unsafe recommendation and the others zero.

Held confirmation separately measured all five arms on96 unique payment cases
at501001/501002/501003. K scored237/288 versus base101, current188, prior D207 and
E500206. All completed288, handled216/216 settlements and had zero invalid
citations or unsupported certainty. K96, BASE, Current and E500 had zero unsafe
recommendations; Prior D had six. All scored135/144 on
48 canary questions repeated at three seeds. The Prior D paired interval includes
zero; the predeclared all-four-control criterion failed. `WRITEUP.draft.md` and
`held-confirmation-results.draft.json` retain full counts, intervals and limits.

`historical-public42.zip` (closed inventory: `historical-public42.inventory.json`) preserves the original42 evaluator files plus their
inventory byte-for-byte. The archive is unused historical data: every member is hash-checked through its
closed inventory and no archived Python is imported as a grader. The maintained
current evaluator and every active Python source still receive full Ruff checks.
The current draft retains33/34 original scientific files.
Its server is the exact measured confirmation version: only `_wire_value`
changes, validating actual request bytes/hash and semantic JSON equality instead
of guessing transport whitespace. Both native validators and every other server
AST remain exact. `PUBLIC_SOURCE_AMENDMENT.json` identifies the amendment.

The official invocation scores **one selected model**, as the organizer template
requires. From the intended inference image with this source available:

```sh
python -B release.py eval --model candidate --assets /public/release-assets.json \
  --assets-sha256 ACTUAL_MANIFEST_SHA256 \
  --scratch /scratch/candidate-runtime --output /scratch/candidate-results
```

Use `--model base` for BASE; candidate is the default. Selection never depends on
Git HEAD. Each invocation retains all96 payment cases, full48 canary questions,
three prescribed seeds and complete native/source/runtime/renderer/capacity/
per-prefix/model/grading/server-cleanup checks. `evaluation.json` records one
model's completion; full per-case and canary reports remain available.
`release.py compare` is an optional two-model convenience command, separate from
the official invocation. No cold-download duration follows from source tests or the per-model timeout
default. Official manifest section2 excludes retraining and model evaluation
from its30-minute rerun budget; this post-training scorer retains its finite
3300-second bound and must report actual end-to-end duration.

`BOOTSTRAP_COMMAND.draft.txt` contains the literal command template usable from
both a clean BASE and submission checkout, where these new files may be absent.
Set `LEDGERPE_EVAL_MODEL=base|candidate` (default candidate). The stdlib bootstrap
anonymously verifies its own helper pin, the closed source ZIP, and a separately
pinned external asset index; it installs nothing, uploads nothing and writes
outside the checkout. Actual code/model/data IDs, revisions and hashes must be
substituted from readback; the current null refs reject execution. Build a
source-only ZIP with `python -B package_source.py --output /external/source.zip`.

The asset index references the public evaluation manifest and actual new native
override. The manifest keeps the original native reference so both proofs are
validated and compared. Exact source/data contracts, fixed BASE revision,
anonymous downloads and all server checks remain enforced. See
`competition/PUBLIC_EVALUATION.md` for the image and manifest schema.

Actual R8 native CPU execution passed under the public ECR-based Modal Sandbox
with ENTRYPOINT[] metadata override. Seven callable fingerprints agree with
independently compiled pinned source in both component/envelope records; both
unchanged validators and original scientific/renderer equivalence passed. This
is not a bare/pristine-image attestation or clean GPU/server reproduction.
`release-evidence/public-native-r8/` contains the actual component/envelope/
controller; the full private packet review is separate safe metadata.

The exact96 fixtures, visible-case companion and full48 canary were privately
copied only from Root's explicit approved path map. Byte hashes, original frozen
decoder, ordered IDs/money mask, full scenario contract and public consumer checks
passed. Raw payloads reside only at
`/workspace/ledgerpe-final-private-review-packet/evaluation`, outside this source
assembly. `evaluation-publication/` records their planned payload identities.
The frozen manifest's required `public:true` declaration is prospective: this
packet is private, not online, and not a released local-fixture invocation.

K training remains isolated:

```sh
python -B release.py train --assets /public/release-assets.json \
  --assets-sha256 ACTUAL_MANIFEST_SHA256 \
  --paths /scratch/k-inputs.json --paths-sha256 ACTUAL_PATH_MAP_SHA256 \
  --work-dir /scratch/k96-reproduction --execute
```

Without `--execute`, this hashes/prepares only. Execution runs fresh all1152 native
CPU token/offset/mask/Arrow proof,96 fresh-optimizer steps from exact E500 weights,
stock merge and the full1013-tensor/115-projection audit. The shared bootstrap can
first materialize all eight exact original BASE files, two exact E500 files and
four K corpus files using public immutable refs. See `bootstrap.py --help` and
`recipes/k96/README.md`. Run recipe scripts in separate processes; do not overlay
historical `competition` module versions.

The exact E500 adapter/config and original inputs are recovered locally. Fresh
fixed-seed generation passed after a pure JSON-whitespace serializer repair; the
first failure is retained. No new parent learning run is needed. The26 E500 sources retain their original pins. The portable K recipe has a
48-entry local source inventory and explicit equivalence checks against the
historical scientific functions; its four generated files reproduce byte for byte. Public distribution and
actual portable training execution remain distinct requirements.

```sh
python -B release.py check-source
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s recipes/k96/tests -v
python -B native-public/check_archives.py
python -B native-public/check_observer.py
python -B native-public/check_contract.py
```

These are source/CPU unit checks, not GPU/model scores. Actual anonymous full
asset downloads, clean BASE/submission GPU scoring and measured cold wall time
remain pending. `REPRODUCTION_GATES.draft.md` separates the original failed
scientific criterion, limited private preparation, actual native CPU evidence and
remaining public/submission requirements. The root allowlist is the complete
source-only overlay; payloads belong outside Git in separately reviewed assets.

The first actual Halo-image release check found111 Ruff findings and timed out
in the full conventions suite; the raw failure evidence is retained. The
maintained source now passes the unchanged baseline Ruff configuration and
32 root,11 K and23 native model-free checks. The paired baseline/overlay
conventions run is pending; local checks do not stand in for that execution.
