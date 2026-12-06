# Run the shared LedgerPay evaluator

The same SHA-pinned evaluation harness can run from scratch beside a clean base
checkout or a clean submission checkout. It uses the existing
`competition.ledgerpay.serve_evaluate score` interface: three passes over the same
72 frozen cases and three passes over the 24-question anatomy canary. It installs
nothing and changes neither checkout. Model, dataset and publication bindings are
pending; this page does not establish a completed judge reproduction.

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

## Proposed anonymous one-command bootstrap

The following template fetches the standalone script, verifies its bytes before
execution, then asks it to fetch and verify the archive. Replace every
`TO_BE_FILLED` value with the reviewed immutable public binding before putting the
command in the manifest. The script and archive live at the same dataset revision.
No public assets have been created by this template.

Set `MODEL_ALIAS` to the explicit model served in this phase and use fresh scratch
and result directories for each phase. The Python command below is the proposed
single command; its two environment assignments identify that phase.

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

dataset = "TO_BE_FILLED_NAMESPACE/TO_BE_FILLED_DATASET"
revision = "TO_BE_FILLED_40_LOWERCASE_HEX"
script_sha256 = "TO_BE_FILLED_64_LOWERCASE_HEX"
archive_sha256 = "TO_BE_FILLED_64_LOWERCASE_HEX"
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

Before calling the packet complete, verify the actual staged runtime on both
clean checkouts, then run matched GPU scoring with serving identities and measured
durations. After publication is authorized, verify anonymous downloads against
all final pins. Offline synthetic tests, private staging and this guide establish
none of those real hardware or public-access results.
