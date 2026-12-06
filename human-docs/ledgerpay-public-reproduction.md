# Run the shared LedgerPe evaluator

The same SHA-pinned evaluation harness can run from scratch beside a clean base
checkout or a clean submission checkout. It uses the existing
`competition.ledgerpay.serve_evaluate score` interface: three passes over the same
72 frozen cases and three passes over the 24-question anatomy canary. It installs
nothing and changes neither checkout. A live staged run from both clean checkouts
has passed independent review. The selected model, training data and evaluation
package are public at the immutable bindings below. Anonymous file verification
and bootstrap contract preflight passed separately, without another quality run.

The score command expects an already served model on an unauthenticated loopback
`/v1` endpoint. It does not start a server, verify its weights or complete a paired
comparison. Retain the separate serving identities, both models' reports and all
failures. These are 216 case-evaluations of 72 unique incidents per model, plus 72
canary episodes of 24 unique questions.

## Prepare the archive

Use an explicit input directory prepared by the evaluation custodian after the
runtime and selected candidate are frozen. Include only the 17 modules listed by
`SOURCE_MODULES` in `competition/ledgerpay/reproduce.py`, under
`competition/ledgerpay/`, plus:

```text
frozen_eval_manifest.json
frozen_eval_cases.jsonl
frozen_eval_fixtures.jsonl
execution_protocol.json
regression/questions.jsonl
regression/manifest.json
```

The packager copies these bytes without interpreting the fixtures. It requires
the complete allowlist, including `merge_report.py`; it rejects extra files,
symlinks, individual files over 10 MiB and total contents over 16 MiB. It writes a
deterministic ZIP with a canonical file inventory. Existing output files are
preserved by refusing to overwrite them.

```bash
python competition/ledgerpay/reproduce.py pack \
  --input-bundle "$LEDGERPAY_INPUTS" \
  --archive /tmp/ledgerpay-evaluation-harness.zip \
  > /tmp/ledgerpay-harness-pack-receipt.json
```

Keep the printed archive SHA256. After publication is approved, publish the exact
standalone `reproduce.py` and archive as explicitly identified evaluation-code
assets in the public dataset repository. Pin its immutable 40-character revision,
script SHA256 and archive SHA256. Keep matching source in the public fork. Do not
replace these pins with a branch name or call the harness training data.

## Check staged bytes before publication

Copy the standalone script into scratch, then run this command from each clean
checkout. It needs no submission package in the base checkout:

```bash
python /tmp/ledgerpay-reproduce.py run \
  --archive /tmp/ledgerpay-evaluation-harness.zip \
  --sha256 "$LEDGERPAY_ARCHIVE_SHA256" \
  --work-dir /tmp/ledgerpay-base-entrypoint-check \
  --check-only
```

Use a new work directory for every attempt. The check verifies the archive before
extraction, imports the extracted runtime in an isolated Python child and calls its existing
`compositional_batches` and `verify_compositional_canary` functions. It checks three
identical ordered pools of 72 unique cases and the 24-question canary. Its receipt
prints counts and hashes only. It makes no model request and establishes no model
quality, endpoint identity or public availability. Check both worktrees remain unchanged.

## Pinned anonymous bootstrap for an approved release

The following command fetches the standalone script, verifies its bytes before
execution, then asks it to fetch and verify the archive. The immutable pins name
the anonymously verified public evaluation package; the script and archive share
that revision. Anonymous `--check-only` execution passed from both clean checkouts.
The live scored comparison remains the separately recorded staged run.

Set `MODEL_ALIAS` to the explicit model served in this phase and use fresh scratch
and result directories for each phase. The Python command below is the proposed
single command; its two environment assignments identify that phase. Replace the
two phase-specific values before running; keep the reviewed artifact pins.

```bash
MODEL_ALIAS=TO_BE_FILLED
LEDGERPAY_PHASE=TO_BE_FILLED
python - "$MODEL_ALIAS" "$LEDGERPAY_PHASE" <<'PY'
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

dataset = "dylowisp/ledgerpe-halo-evaluation"
revision = "6030d6cef9bc9d54c7a520f5b4c578b7d94c2794"
script_sha256 = "048e8cd421bb36b4c967d7634d63871ebd198d6d5ea4dcf60ca6d3ed9674672c"
archive_sha256 = "3345a417913d5c6d579ffba6defc44ab9e84b8e7e602fcac0d5c98d657e0d639"
if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", dataset)
    or not re.fullmatch(r"[0-9a-f]{40}", revision)
    or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in (script_sha256, archive_sha256))
    or not re.fullmatch(r"[a-z0-9_-]+", sys.argv[2])):
    raise ValueError("Fill the immutable pins and a simple phase name first")

def hf_https(url):
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
        or parsed.port not in (None, 443) or parsed.fragment
        or not (host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co"))):
        raise ValueError("Only Hugging Face HTTPS downloads are allowed")

class Redirects(HTTPRedirectHandler):
    count = 0
    def redirect_request(self, request, response, code, message, headers, newurl):
        hf_https(newurl)
        self.count += 1
        if self.count > 4:
            raise ValueError("Too many redirects")
        return super().redirect_request(request, response, code, message, headers, newurl)

url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/reproduce.py"
opener = build_opener(Redirects())
with opener.open(Request(url, headers={"Accept-Encoding": "identity"}), timeout=15) as response:
    hf_https(response.geturl())
    content = response.read(256 * 1024 + 1)
if len(content) > 256 * 1024 or hashlib.sha256(content).hexdigest() != script_sha256:
    raise ValueError("Bootstrap script differs from its reviewed SHA256")
scratch = Path(tempfile.mkdtemp(prefix="ledgerpay-bootstrap-", dir="/tmp"))
for parent in (Path.cwd(), *Path.cwd().parents):
    if (parent / ".git").exists() and scratch.is_relative_to(parent):
        raise ValueError("Bootstrap scratch must be outside the checkout")
script = scratch / "reproduce.py"
with script.open("xb") as stream:
    stream.write(content)
os.execv(sys.executable, [
    sys.executable, "-I", "-B", str(script), "run",
    "--dataset", dataset, "--revision", revision, "--filename", "evaluation-harness.zip",
    "--sha256", archive_sha256, "--work-dir", str(scratch / "harness"),
    "--base-url", "http://127.0.0.1:19001/v1", "--model", sys.argv[1],
    "--output", f"/tmp/ledgerpay-{sys.argv[2]}-reports",
])
PY
```

The archive loader limits downloads to Hugging Face HTTPS and respects system
proxy settings. It sends no Hugging Face authorization header. Proxy credentials,
when configured, belong to the system transport route. It verifies the full archive
SHA256 before parsing or extracting it. It rejects missing, duplicate, unexpected and symlink entries,
and checks every file against the canonical inventory before creating scratch.
The child excludes checkout, user-site and `PYTHONPATH` imports, binds the owned
package to extracted source and drops inherited credentials. SHA verification
establishes which reviewed code runs; this is not a sandbox for untrusted code.

The receipt reports process exit status and keeps `serving_identity_verified` and
`comparison_complete` false. The existing scorer preserves protocol and transport
failures, validates the frozen execution protocol, and writes its own detailed
reports. A successful contract preflight or zero process exit is not a model-quality claim.

## Prepare models with the measured backend

Use the pinned public Halo Hopper image for the existing stock streaming adapter
merge, and the exact digest-pinned public vLLM0.32 image for serving. Follow the
[reproduction guide](ledgerpay-reproduction.md) for the demonstrated merge and
serving flags, substituting the selected candidate's reviewed public revision and
hashes. Keep the pinned base model/tokenizer revision, bf16, context8192,
nonthinking production template, temperature0, output cap768 and the frozen
request limits. Stop the base server before starting the trained one on the same
H200. Direct vLLM LoRA and a different generation backend would change the recipe.

The selected adapter is `dylowisp/ledgerpe-gemma4-halo-mixed-500` at evaluated
weight revision `87f70b1d7b8b278d377b18db93fc224a63fdb2b5`. The later
`773e9bdb7b6a1dbd7e173ef294774086672a600f` revision updates its README only;
it does not replace the evaluated weight pin. Training data is
`dylowisp/ledgerpe-halo-mixed-incidents@5623d3f14915b07bd37808e5ea6fe9fefa0bce79`.
The selected model, mixed training data and evaluation package are public; their
pinned files have passed anonymous identity checks. Historical mixed100 remains private.

The CPU merge and server startup are explicit preparation steps. The portable
scorer uses no Modal SDK, account, private Volume or private merge receipt. Keep
large weights on the execution node's local scratch disk. Preparation of this
bootstrap requires no Cloud copy of merged weights.

## Rule basis and remaining checks

[AGENTS87–96](https://github.com/whitecircle/halo/blob/70cd62be9e925056afac9b8fa005bb72573079f8/AGENTS.md#L85)
requires clean base/submission execution, public assets, no installation and
outputs outside the repository. The official
[external scratch wrapper](https://github.com/whitecircle/halo/blob/70cd62be9e925056afac9b8fa005bb72573079f8/README.md#L187)
shows how code absent from a checkout can run beside it. This specific precedent
supports the design; it does not explicitly grant every entrant harness an
exception to the generic wording about existing base scripts.

The [FT template](https://github.com/whitecircle/halo/blob/70cd62be9e925056afac9b8fa005bb72573079f8/competition/submission.yaml#L104)
asks for one command scoring base and trained models at three seeds. Its
[time-budget comment](https://github.com/whitecircle/halo/blob/70cd62be9e925056afac9b8fa005bb72573079f8/competition/submission.yaml#L47)
excepts retraining and evaluating models. Official docs recommend the
[separate release vLLM image for scoring](https://github.com/whitecircle/halo/blob/70cd62be9e925056afac9b8fa005bb72573079f8/human-docs/modal.md#L309)
and demonstrate an [evaluation command against an already served model](https://github.com/whitecircle/halo/blob/70cd62be9e925056afac9b8fa005bb72573079f8/agent-docs/training-methods/async-grpo/evaluation.md#L24).

The [recorded live clean-checkout run](../competition/artifacts/ledgerpay-clean-reproduction-mixed500-r1/independent-review.json)
exercised the staged bootstrap and archive against actual served base and mixed500 models.
The base checkout was `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`; the submission checkout was
`5ecb3c4b22845e8d4e8a2281eb2dd547ed6d3a67`. Both complete checkout inventories remained unchanged.
Bootstrap SHA256 is `048e8cd421bb36b4c967d7634d63871ebd198d6d5ea4dcf60ca6d3ed9674672c`;
archive SHA256 is `3345a417913d5c6d579ffba6defc44ab9e84b8e7e602fcac0d5c98d657e0d639`.

The additional verification counts match the separately retained primary result, including its
financial and certainty regressions. They neither replace the primary points nor authorize candidate
reselection. Outer wrapper identity/file receipts support the serving bindings; the public one-model
score interface itself keeps its identity flag false. Matching aggregate counts are not a numerical
forward-equivalence proof.

The [anonymous release verification](../competition/artifacts/ledgerpe-public-release/anonymous-three-assets/receipt.json)
passed all 100 immutable file records across the three public repositories, including Git/LFS identity
checks. It fetched the exact bootstrap and archive without authorization headers and ran their
`--check-only` preflight from clean base `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and submission
`e82062266973d66f2ab1c298939d536148572986`. Their inventories remained unchanged at 3,260 and
4,275 files. Each preflight verified the same 72-case pool at three seeds plus the 24-question canary.

Those public-download checks made no model calls or GPU jobs. They establish anonymous asset access
and contract preflight, not another scored comparison, serving-weight identity or numerical equivalence.
The required X post awaits the participant; final submission review is still incomplete.
