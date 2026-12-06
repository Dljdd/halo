# Reproduce LedgerPay scoring

You can score either served model with the existing LedgerPay CLI. It needs no
Modal account, White Circle key or private export provenance. The commands below
use the recorded SFT checkpoint 20 candidate; they do not select a final model.
They reproduce three distinct 24-case batches, not three repeats of the same fixed dataset.
For the selected mixed500 model, use the [portable harness guide](ledgerpay-public-reproduction.md),
which records the actual live clean-checkout verification and preserves it separately from the primary
comparison. The commands on this page remain the historical SFT20 recipe. Its candidate and dataset
remain private until publication is approved; anonymous access to those historical URLs is unverified.

## Download and merge

Use a clean submission checkout and the pinned Halo Hopper image from the
[training guide](ledgerpay-training.md#check-access-and-inputs). Run these
commands inside that image from the checkout root. Set `LEDGERPAY_SCRATCH` to an
empty directory outside the checkout on verified local disk, with at least
180 GiB free and 96 GiB available host RAM. Preserve this directory between the
Halo and serving containers. You need one available H200 for serving.

```bash
export LEDGERPAY_SCRATCH=/absolute/path/on/verified/local/disk/ledgerpay-reproduction
export HF_HOME="$LEDGERPAY_SCRATCH/hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$LEDGERPAY_SCRATCH"
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download
from competition.ledgerpay.serve_evaluate import verify_frozen_evaluation
from competition.ledgerpay.training_preflight import MODEL, REVISION

root = Path(os.environ["LEDGERPAY_SCRATCH"])
adapter = root / "adapter"
snapshot_download(
    "dylowisp/ledgerpay-gemma4-halo",
    revision="6f8f43ba85e9a566a2c102bb64b9492deaae1c80",
    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
    local_dir=adapter, token=False,
)
expected = {
    "adapter_config.json": "1f2f925a2e61ec93f79be174e81ba9b43f3748adaf82a97360c6a1a010396ff9",
    "adapter_model.safetensors": "6393c3b058ac126fc9c308a55f632e537913476608b3abaf43991f5f42ddfd68",
}
for name, digest in expected.items():
    if hashlib.sha256((adapter / name).read_bytes()).hexdigest() != digest:
        raise ValueError("Downloaded candidate differs from its recorded digest")
config = json.loads((adapter / "adapter_config.json").read_text())
if (config.get("base_model_name_or_path"), config.get("revision")) != (MODEL, REVISION):
    raise ValueError("Adapter names a different base model or revision")
snapshot_download(
    "dylowisp/ledgerpay-halo-incidents", repo_type="dataset",
    revision="90afbef169f8d8665c27ef5c2199167fffa60baa",
    allow_patterns=["frozen_eval_manifest.json", "frozen_eval_cases.jsonl", "frozen_eval_fixtures.jsonl"],
    local_dir=root / "frozen", token=False,
)
verify_frozen_evaluation(root / "frozen/frozen_eval_manifest.json")
PY
halo run merge-peft-adapters \
  --adapter_dir "$LEDGERPAY_SCRATCH/adapter" \
  --output_dir "$LEDGERPAY_SCRATCH/merged" \
  --streaming \
  --base_revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --no-trust_remote_code > "$LEDGERPAY_SCRATCH/merge.log" 2>&1
```

The frozen manifest checks all 72 payment fixtures and the scorer/protocol source
hashes against the checkout. Evaluation regenerates those same fixtures; it does
not send gold references to the model. If anonymous download fails, stop: a
private artifact is not judge-accessible. The CPU merger downloads only public
base weights and uploads nothing. Use this stock merge before serving the trained
model because direct vLLM LoRA loading does not preserve this candidate's K-to-V
weight behavior; the [export guide](ledgerpay-export.md) explains the constraint.

## Serve one model

Use the digest-pinned vLLM image from the [evaluation guide](ledgerpay-evaluation.md),
with the same scratch directory mounted at the same absolute path. Preserve its
`PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat` prefixes and set
`VLLM_SERVER_DEV_MODE=1` for the private server-info identity checks. Keep this
development server on loopback within the evaluation job. Carry `LEDGERPAY_SCRATCH`, `HF_HOME` and the two
`HF_HUB_DISABLE_*` settings into both containers. The Halo image and serving image contain different
dependencies; install nothing in either. In the serving container, set the model
and alias for one phase:

```bash
MODEL_ROOT=google/gemma-4-26B-A4B-it
MODEL_ALIAS=google/gemma-4-26B-A4B-it
MODEL_REVISION=(--revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52)
# For the trained phase, replace the three assignments above with:
# MODEL_ROOT="$LEDGERPAY_SCRATCH/merged"
# MODEL_ALIAS=ledgerpay-trained
# MODEL_REVISION=()
python3 -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_ROOT" \
  --tokenizer google/gemma-4-26B-A4B-it \
  --tokenizer-revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --served-model-name "$MODEL_ALIAS" --host 127.0.0.1 --port 19001 \
  --dtype bfloat16 --max-model-len 8192 --max-num-seqs 1 \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.9 \
  --moe-backend triton --seed 0 --generation-config vllm \
  --default-chat-template-kwargs '{"enable_thinking":false}' --no-enable-log-requests \
  "${MODEL_REVISION[@]}"
```

You must let the server become healthy before scoring. Run the Halo scoring
container in the same network namespace as the serving container so loopback
port 19001 is reachable. Stop the whole base server process group before starting
the trained phase; do not serve both models on the H200 together. Keep the server
logs and exact image digest beside your reports.

## Score and compare

In the Halo image, set `MODEL_ALIAS` to the phase you are serving and `PHASE` to
`base` or `trained`. This is the one-model scoring command, shown for seed 101:

```bash
python -m competition.ledgerpay evaluate --policy model --split eval \
  --base-url http://127.0.0.1:19001/v1 --model "$MODEL_ALIAS" \
  --count 24 --seed 101 --request-limit 72 --max-output-tokens 768 \
  --output "$LEDGERPAY_SCRATCH/$PHASE-seed101.json"
```

Run it again with both seed and filename changed to 202, then 303. Repeat all
three commands for the other model using identical flags. The scorer uses
temperature zero, at most three requests per case, and no retries. Protocol,
transport and request-limit failures stay in the 24-case denominator. Inspect
`aggregate.task_success_rate`, completion failures, numeric settlement accuracy,
raw traces and usage for every report; retain every result.

After both phases, check the six reports inside the Halo image:

```bash
python - <<'PY'
import json
import os
from pathlib import Path
from competition.ledgerpay.training_preflight import MODEL, check_comparison

root = Path(os.environ["LEDGERPAY_SCRATCH"])
result = check_comparison(
    [root / f"base-seed{seed}.json" for seed in (101, 202, 303)],
    [root / f"trained-seed{seed}.json" for seed in (101, 202, 303)],
    MODEL, "ledgerpay-trained",
)
(root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
```

This check matches seeds, ordered cases, scorer hashes and generation settings.
It does not verify server weight identity; you must retain serving identity and
model digests separately. The [bounded matched runtime](ledgerpay-evaluation.md)
performs those additional checks and the optional general regression canary.
This guide covers payment scoring only. It adds no new evaluator, training run,
model selection or measured result.
