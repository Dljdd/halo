# LedgerPay training preparation

The Gemma recipes remain research experiments. Recorded SFT runs completed training, resume,
merged H200 serving and matched scoring. The
[primary mixed500 comparison](../competition/artifacts/ledgerpay-compositional-mixed500-r1/independent-review.json)
has task-count gains with financial and certainty regressions, reproduced by the separate
[live clean-checkout verification](../competition/artifacts/ledgerpay-clean-reproduction-mixed500-r1/independent-review.json).
A two-step offline GRPO/resume smoke also completed on an H200 with positive finite gradients.
Training completion alone does not establish model quality or reliable payment decisions.
The [LedgerPay guide](ledgerpay.md) owns the simulator and data
export commands.
For Modal compute, follow the [bounded Modal runner](ledgerpay-modal.md). It adds input review and
credit checks to the smoke job described here. Hugging Face Jobs is an alternative compute backend.

## Choose the machine

Use one H200 for the first attention-LoRA smoke run. This is a planning choice, with no measured
minimum for this recipe. The [public model metadata](https://huggingface.co/api/models/google/gemma-4-26B-A4B-it)
lists 25,805,936,206 BF16 parameters, about 48.07 GiB of weights by arithmetic. Activations, attention,
logits for the 262k vocabulary, optimizer state, and loading buffers need additional memory. An 80 GB
H100 is a possible lower-cost experiment, with fit unmeasured. A 24 GB or 48 GB card cannot hold these
unquantized weights alone. The recipe does not enable quantization or CPU offload.

The [Gemma reference](../agent-docs/models/gemma4.md) describes Halo's measured multi-GPU recipes.
Their full fine-tuning memory figures do not measure this LoRA recipe. You should keep batch size one,
gradient checkpointing, SDPA, and expert parallel size one for the first run. Do not add TP, CP, or PP;
Halo refuses those modes for Gemma 4.

The preparation helper requires 72 GiB of free GPU memory, 96 GiB of available host RAM, and 180 GiB
of free scratch as conservative planning floors. Passing them does not establish that training fits.
You need a verified large volume for the image, model cache, merged copy, checkpoints, and logs.
The `/outputs` examples below mean local scratch. If a private bucket is mounted there, choose a
local disk for training and sync durable artifacts to the bucket afterward. Check `findmnt` and `df`
on the GPU machine; free-space statistics alone do not establish object-storage write semantics.
This Cloud's CPU machine cannot meet those checks, and unpacking the full Halo image here is unsafe
within its disk budget.

The [HF Jobs hardware API](https://huggingface.co/api/jobs/hardware) lists an H200 with 141 GB of GPU
memory, 256 GB RAM, and 3 TB disk. Its published rate is $0.083333 per minute, about $5 per hour; check
[current pricing](https://huggingface.co/docs/hub/jobs-pricing). A single attempt with
a 30-minute timeout budgets about $2.50 of compute, or a two-hour timeout about $10. Storage and
other services are separate. These are cost estimates, not charges or a prediction of run duration.
No Hugging Face Job has been submitted. Use a positive prepaid balance and a token with Jobs permission, and keep
artifact uploads private until you authorize final publication.

## Check access and inputs

Both recipes pin `google/gemma-4-26B-A4B-it` to
`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The public Hub API reports `gated: false`, and that
revision's config is readable without authentication. Its model card declares Apache 2.0 and links
the [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license). You currently need no model
license acceptance or token to read this revision. Uploads and private inputs still need `HF_TOKEN`.
Keep the value in the compute provider's secret settings, never in a command or committed file.

Use the Hopper 1.3.0 image pinned to
`public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`.
Inside it on your GPU machine, export data, then run:

```bash
python -m competition.ledgerpay.training_preflight machine \
  --data /tmp/ledgerpay-halo/data/train.jsonl --scratch /outputs \
  --check-model-access
```

The helper probes CUDA with the current interpreter, checks the installed Halo version and free
memory, validates dataset structure, and makes one public config request without credentials.
Its available RAM check includes the container's memory limit and current usage. Inspect `nvidia-smi`
for GPU health and other processes before launch; a memory check alone cannot establish exclusive use.
Missing model access, CUDA, or capacity produces exit status 1. It downloads no weights.
It checks neither token lengths nor loss masks. A Cloud proxy may require your provider's trusted
CA bundle through `SSL_CERT_FILE`; do not disable TLS verification.

Point each YAML's `dataset` list at the file on that machine. Container fields stay in YAML;
scalar CLI overrides do not replace this list. Keep training data, held-out evaluation cases, and
their references separate. Pin their hashes and the source commit beside your run logs.

The SFT recipe names attention targets as a YAML list. A comma-separated YAML string is a PEFT regex
and does not select these modules. The recipe trains every assistant action with
`train_on_completions_only: true` and `assistant_message_template: "<|turn>model\n"`.
The pinned Hub template emits this marker for assistant messages and supports the exported system,
user, and assistant roles. Before training, render your actual exported rows with that
tokenizer and inspect Halo's completion-only collator labels. Confirm that lookup and final actions
have labels and system/user observations have none. String-marker inspection alone does not verify
the final loss mask. Rows over `max_length` are dropped by SFT, so record retained train and validation
counts and reject an empty or unexpectedly reduced split.

## Train and resume

Run these commands inside the Halo image from the checkout root. Set `OUT` to a directory on the
verified scratch volume; these examples use `/outputs/ledgerpay`. The dataset path must already match
the YAML. Start with two steps and keep the full log:

```bash
OUT=/outputs/ledgerpay
mkdir -p "$OUT"
halo launch sft competition/ledgerpay/gemma-sft.yaml -n 1 \
  --output_dir="$OUT/smoke" --max_steps=2 --save_steps=1 --eval_steps=1 \
  --report_to=none > "$OUT/smoke.log" 2>&1
python -m competition.ledgerpay.training_preflight resume \
  --checkpoint "$OUT/smoke/checkpoint-1"
halo launch sft competition/ledgerpay/gemma-sft.yaml -n 1 \
  --output_dir="$OUT/smoke" --max_steps=2 --save_steps=1 --eval_steps=1 \
  --resume_from_checkpoint="$OUT/smoke/checkpoint-1" \
  --report_to=none > "$OUT/resume.log" 2>&1
```

The second launch replays step two from step one, preserving the original schedule and topology.
The helper checks adapter headers and the presence of trainer, optimizer, scheduler, and RNG state.
It deliberately does not unpickle state or load weights. You must inspect the actual resume log and
completed next step to establish that Halo restored them. For automatic recovery, use
`--resume_from_checkpoint=true` with the same output directory. Halo skips incomplete saves and
requires the topology to match for exact resume; see [Checkpoints](checkpoints.md).

Only after a finite loss, retained dataset counts, GPU peak memory, saved adapter, and successful
resume are recorded should you run the candidate 20-step experiment in a fresh output directory:

```bash
halo launch sft competition/ledgerpay/gemma-sft.yaml -n 1 \
  --output_dir="$OUT/sft" --report_to=none > "$OUT/sft.log" 2>&1
```

Twenty steps is a smoke experiment, not a tuned training budget. Choose further training using the
training-family validation split. Freeze the recipe and protocol before scoring held-out families.

## Bounded job entrypoint

You can stage `competition/ledgerpay/run_smoke.py`, `training_preflight.py`,
`model_reference.py`, and `__init__.py` in a private input
bundle with `train.jsonl` and `gemma-smoke.yaml` at its root. Serialize the reviewed SFT recipe as
JSON in that `.yaml` file using a YAML parser during staging. JSON is valid YAML 1.2, so stock Halo
reads it while the runner's dry run needs only the standard library. Include the required Python
package files, and exclude core Halo, hidden files, credentials, caches, and symlinks. Root
`.gitattributes` and `README.md` are allowed Hub metadata. The runner hashes every allowed file;
take the reviewed hash from the final pinned Dataset snapshot, which includes Hub metadata.

Inside an offline CPU container, you can inspect the exact plan without starting a subprocess,
contacting an API, creating an output directory, or downloading a model:

```bash
PYTHONPATH=/inputs:/workspace python -m competition.ledgerpay.run_smoke \
  --bundle /inputs --scratch /tmp --dry-run
```

Set `PYTHONPATH=/inputs:/workspace` in the HF Job environment so the mounted package and stock Halo
both resolve. Its command is `python -m competition.ledgerpay.run_smoke`, with the same flags.
The real job omits `--dry-run` and requires
`--expected-bundle-sha256` with that reviewed hash. Add `--private-output-bucket` only with an existing,
verified private `owner/bucket` destination. The runner creates no repositories or buckets. It
checks local filesystem type and available capacity, then keeps caches and checkpoints on local
scratch.

By default it runs two SFT steps, moves the initial step-two save aside, and resumes from step one,
requiring a fresh complete step-two checkpoint. You can select `--steps 20` for the bounded candidate
experiment. That mode saves every step, keeps the latest two, evaluates every ten steps, and resumes
from step nineteen to require a fresh checkpoint twenty. The final artifact contains only the selected
last checkpoint. Its subprocess budget remains 20 minutes total; timeout
cleanup terminates the whole process group. Keep the outer HF Job capped at one attempt and 30
minutes, including image pulls and mounts.

Only after both phases finish does the runner copy the final checkpoint, normalized recipe, logs,
and source-hash metadata into `complete-artifacts`. Optional sync verifies the bucket is private
and uploads that directory alone. The model cache stays local. A timeout or failed preflight does
not upload incomplete checkpoints. The runner records failure types without printing exception
payloads or credentials. GPU training and resume were exercised by the recorded SFT and offline RL
runs; optional private-bucket sync remains untested. A completed smoke run establishes neither model quality
nor merge/serving compatibility.

## Explicit aligned SFT experiment

The separate `--method sft-aligned` mode requires the reviewed
[alignment contract](ledgerpay-training-alignment.md). It accepts 2, 20, 100, or 500 steps;
the legacy SFT and offline GRPO modes still accept only 2 or 20. A 100-step run
saves steps 99 and 100, moves the initial final checkpoint aside, and replays step
100 from checkpoint 99 before retaining the fresh final checkpoint.

Its input bundle contains `source-trajectories.jsonl`, `gemma-aligned.jinja`,
`alignment-manifest.json`, the JSON-serialized aligned recipe as `gemma-smoke.yaml`,
and the actual `aligned-dataset/{train,test}` DatasetDict files. Include only
`__init__.py`, `run_smoke.py`, `training_preflight.py`, `model_reference.py`, `training_alignment.py`,
`domain.py`, and `protocol.py` under `competition/ledgerpay`. Each shard and other
file must be at most 10 MB; use an 8 MB shard target. The entire bundle must be at
most 100 MB. Extra receipts, fixture answers, credentials, caches, symlinks, and
Halo overrides are rejected.

Unlike the legacy standard-library dry run, aligned planning requires the pinned
optional `datasets==5.0.1` SDK. It reconstructs every decision row from unique full
source trajectories, verifies the whole-case train/test split and manifest hashes,
and compares actual loaded Arrow rows and their order against that reconstruction.
`test_size: null` preserves these explicit splits. The reviewed recipe forces the
derived chat template and trains only the last assistant action in each row.

Before weights or training, execution downloads and hashes only the pinned public
tokenizer assets and runs the stock loader/collator proof on every row. That proof
must establish exact production-prefix equality and native supervision of the final
assistant marker/prefill, JSON, and terminator, with all prior history and padding
masked. A supplied receipt cannot replace execution. The proof and manifest are
retained beside completed artifacts. The preflight, proof, training, and resume
share a 1,200-second budget for aligned2, aligned20, and aligned100, with a
1,500-second subprocess deadline and a 1,800-second Modal function cap. The explicit
`--method sft-aligned --steps 500` choice raises those three limits to 4,800,
5,100, and 5,400 seconds, respectively; startup remains capped at 600 seconds.
Aligned500 evaluates every 100 steps; other runs retain evaluation every ten
steps, or every step for a two-step smoke run.
It saves steps 499 and 500, moves the initial checkpoint500 aside, and requires a
fresh checkpoint500 from replay of checkpoint499. The shared strict step policy is
in `training_preflight.py`; legacy SFT and offline GRPO remain limited to 2 or 20
steps. No larger step count is accepted. The recorded
[mixed100](../competition/artifacts/ledgerpay-mixed-100/summary.json) and
[mixed500](../competition/artifacts/ledgerpay-mixed-500/summary.json) runs completed these execution
and replay paths. Their training receipts are separate from the measured task-quality results.

For aligned100 and aligned500, a failed final-step replay retains the already
verified initial final checkpoint in separate `recovery-artifacts`, together with
its unchanged preceding checkpoint when it fits. Each checkpoint is checked and hashed before replay and again before
recovery copying. Recovery has explicit `resume_failed`, `training_verified: false`,
and `resume_verified: false` metadata; it is never a completed training release or an
export-ready candidate. Invalid, changed, symlinked, or oversized saves are rejected.
This preserves reusable private state for a separately reviewed recovery attempt.

## Merge and evaluate

Use the base's `merge-peft-adapters` tool to produce a standalone model. Its streaming mode avoids
holding the whole base in host RAM and still needs space for a second full weight copy:

```bash
halo run merge-peft-adapters --adapter_dir "$OUT/sft/checkpoint-20" \
  --output_dir "$OUT/merged" --streaming \
  --base_revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52
```

`export-engine-adapter` is not the Gemma path in this base: its vLLM adapter-sync gate admits only
explicitly validated families and Gemma is absent. You can instead serve the merged model with
Halo's vLLM 0.32.0 image, on the GPU after stopping training:

```bash
vllm serve /outputs/ledgerpay/merged --served-model-name ledgerpay-trained \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 --moe-backend triton
```

For the base comparison, stop the trained server and serve the pinned Hub revision:

```bash
vllm serve google/gemma-4-26B-A4B-it \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --host 127.0.0.1 --port 8000 --max-model-len 8192 --moe-backend triton
```

Use the same engine, dtype, template, context window, and generation settings, with separate
sequential server runs so both receive the same GPU memory budget. The JSON action protocol uses
plain assistant text, so you need no native tool parser. Run the same evaluation command for each
model and each of at least three seeds:

```bash
python -m competition.ledgerpay evaluate --policy model --split eval --seed 101 \
  --count 24 --base-url http://127.0.0.1:8000/v1 --model ledgerpay-trained \
  --request-limit 72 --output /outputs/ledgerpay/trained-101.json
```

Repeat for seeds 202 and 303 and for the pinned base. Keep all failures in the denominator. The initial
OpenRouter pilot is not this comparison; its hosted weights and inference configuration are not
proven identical to the checkpoint you train. Record the served revision, merge log, engine identity,
and every generation setting with the results. Also run a general regression check beyond the
fictional payment fixtures, as the competition requires.

## Optional offline reinforcement learning

The candidate `competition/ledgerpay/gemma-offline-grpo.yaml` follows Halo's shipped Gemma
[offline GRPO](training-methods/offline-grpo.md) recipe. The [collection command](ledgerpay.md#collect-offline-rewards)
generates a separate rewards dataset; the recipe has no GPU validation.
You can launch it with `halo launch grpo/offline` and resume it through the same script.
It starts another adapter on the pinned base; it does not continue an SFT adapter automatically.

For the bounded runner, serialize that recipe as `gemma-smoke.yaml` and include
`offline-grpo.jsonl` instead of `train.jsonl`. Select `--method offline-grpo` on the runner or
Modal CLI. The default method is SFT. Both methods support the same two-step or 20-step budgets,
preceding-checkpoint resume, fresh final checkpoint requirement, and fixed time limits. Offline
GRPO calls stock `scripts/training/grpo/offline.py`, reads rewards from the bundled file, and
makes no White Circle scoring requests during training. The reviewed Modal hash covers method,
steps, dataset bytes, and recipe bytes. Keep reward and trajectory provenance in the original
collection reports. The [two-step GPU evidence](../competition/artifacts/ledgerpay-modal-rl-smoke-01/summary.json)
records successful training and resume. The longer 20-step RL recipe and any RL quality gain remain unverified.
It is an additional experiment and does not change the primary SFT candidate selected before
held-out evaluation.

Each informative row needs one identical visible decision history in `prompt`, at least two action
candidates in `completions`, and finite corresponding `rewards` with variation. Put one assistant message in each
completion. A full alternating transcript would train the environment's user observations too,
because Halo offline GRPO optimizes every completion token. Score candidate actions through their
audited continuations and preserve the trajectory, policy version, verdict, failure handling, and
reward calculation outside the training row. Collect groups from training families only. Keep an
entire case's groups in one split; Halo's random row split otherwise leaks the same case history
across training and validation. Both length caps truncate, so measure token lengths first.

The stock White Circle scoring tool supports offline groups, but its event routing must match your
policies. A custom metadata-scoped scorer needs its own audited export; do not assume the stock
command supplies that metadata. Check the grouped file with `machine --method offline-grpo`. It
counts flat and singleton groups as degenerate, matching `drop_degenerate_groups: true`, and needs
at least ten informative groups after that drop. Keep degenerate groups in the provenance report.
You cannot claim White Circle's agent-optimization track from SFT plus an audit alone. That claim
needs a real Halo RL run whose rewards come from White Circle trajectory scores and a measured
evaluation afterward.

## Inspect release artifacts

You can check local files and reference syntax before preparing publication:

```bash
python -m competition.ledgerpay.training_preflight release \
  --checkpoint "$OUT/sft/checkpoint-20" \
  --baseline "$OUT/base-101.json" "$OUT/base-202.json" "$OUT/base-303.json" \
  --trained "$OUT/trained-101.json" "$OUT/trained-202.json" "$OUT/trained-303.json" \
  --base-model google/gemma-4-26B-A4B-it --trained-model ledgerpay-trained
```

This command fails until you also supply actual `--model-repo`, `--dataset-repo`, and `--writeup-url`
references. It rejects missing saves, placeholder tensor files, inconsistent denominators, changed
cases, scorer/data contract hashes, sampling settings, and fewer than three matching seeds. A passing result checks local
structure and reference syntax only. It does not authenticate provenance, deserialize optimizer
state, verify serving, inspect public cards, or confirm public accessibility. Its output always keeps
`submission_ready: false` and `training_or_serving_verified: false`.

You still need the public model and complete datasets with competition cards, a public writeup,
the required X post, a complete manifest with measured results, reproducible logs, general regression results,
and a final repository review. Follow [AGENTS.md](../AGENTS.md#before-the-final-submission) for those
checks. Nothing in these commands publishes artifacts or marks final review complete.
