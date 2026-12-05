# LedgerPay payment incidents

You can replay fictional payment incidents, inspect evidence, score an investigation, and export
demonstrations for Halo supervised fine-tuning. The payment-failure simulator also replays seeded defects
against a correct implementation. Neither component connects to LedgerPay or moves funds.

## Run the CPU foundation

Use Python 3.12 from the repository root. These commands need no keys, GPU, or Halo imports:

```bash
python -m competition.ledgerpay doctor
python -m competition.ledgerpay investigate --split eval --seed 0
python -m competition.ledgerpay evaluate --split eval --count 24 --seed 0
python -m competition.ledgerpay chaos
python -m unittest discover -s competition/ledgerpay/tests -v
```

You can run the same commands in a Python 3.12 container with the checkout mounted at its working
directory. Halo training requires its own image and a supported GPU machine.

An investigation has an order summary, disclosed record identifiers, and a budget of two evidence
lookups. Provider records, chain receipts, internal events, and wallet records are simulated. The
session returns only records observed by the case cutoff and belonging to its transaction legs.

The evaluator checks disposition, structured next action, citations, required evidence, trace
provenance, and lookup accounting. A correct answer with unseen evidence fails. Free-text explanations
are not graded for correctness or unsafe wording yet.

The rules baseline can solve the initial families. These cases validate the environment and evaluator;
their results do not establish a need for model training. The CLI and dataset export reserve
contradictory provider history and unmatched deposits entirely for evaluation. The other families
provide training demonstrations. Realistic incident coverage and model generalization remain untested.

## Export demonstrations

```bash
python -m competition.ledgerpay export --output /tmp/ledgerpay-halo/data --count 120 --seed 0
```

You receive `train.jsonl`, `eval_cases.jsonl`, `eval_references.jsonl`, and a manifest of file hashes.
The training rows contain observable conversations produced by the rules baseline. Reference answers
are separate from evaluation case inputs. Keep `eval_references.jsonl` outside model prompts.
The same arguments produce the same files. These demonstrations have not been used to train a model.

## Evaluate a served model

Point the CLI at a chat-completions endpoint serving the base model or a trained checkpoint:

```bash
python -m competition.ledgerpay evaluate --policy model \
  --base-url http://127.0.0.1:19001/v1 --model model-name --count 24 --seed 0 \
  --request-limit 72 --output /tmp/ledgerpay-halo/model-evaluation.json
```

The server must return the JSON action protocol in `competition/ledgerpay/policy.py`. Protocol errors,
transport failures, and exhausted request budgets count as failed cases in the headline score.
The report preserves visible conversation traces and provider usage. Missing cost information stays
unknown. The request limit bounds API attempts, including failures; the client does not retry.
For an authenticated endpoint, pass a secret variable name with `--api-key-env`.
The CLI reads its value from the environment.
Remote endpoints require HTTPS, redirects are refused, and named OpenRouter/OpenAI credentials are
restricted to their provider host.

For a small OpenRouter development run, use the training-family split:

```bash
python -m competition.ledgerpay evaluate --policy model --split train \
  --base-url https://openrouter.ai/api/v1 --model google/gemma-4-26b-a4b-it \
  --api-key-env OPENROUTER_API_KEY --count 4 --seed 0 --request-limit 12 \
  --output /tmp/ledgerpay-halo/gemma-development.json
```

Freeze the prompt before running the held-out evaluation families. Hosted inference checks the
investigation protocol; a competition result still requires a Halo-trained checkpoint and a matched
base-model comparison.
You can inspect the [initial hosted baseline](../competition/artifacts/ledgerpay-hosted/summary.json)
and its recorded traces before planning training. Protocol and lookup-budget failures dominate this
pilot, so it does not isolate payment-reasoning ability.

## Prepare training

The candidate `competition/ledgerpay/gemma-sft.yaml` recipe uses
`google/gemma-4-26B-A4B-it` and attention LoRA. Its configuration is derived from Halo's Gemma recipe.
It has not been loaded by Halo or tested on GPUs, and its memory requirements have not been measured.

On a suitable GPU machine, follow the [Gemma cookbook](cookbooks/halo-gemma4-moe-cookbook.md) and
[installation guide](installation.md), then export data and launch inside the Halo image:

```bash
halo launch sft competition/ledgerpay/gemma-sft.yaml -n 1 \
  --output_dir=/your-verified-scratch/ledgerpay-checkpoints --report_to=none
```

Set a different dataset path in the YAML; its list field is not a scalar CLI override.
For resume, pass `--resume_from_checkpoint=true` with the same output directory and topology.
Serve or merge the resulting adapter as described in [Checkpoints](checkpoints.md), then compare it
with the base model using identical evaluation cases and multiple seeds. A multi-turn reinforcement
learning environment, White Circle reward integration, and a trained failure-testing policy remain
future work.

## Add credentials

Add secret values in the Cloud environment's secret settings. Use the existing
[environment template](../.env.example) only if you need a local, git-ignored `.env` file.
The CPU foundation needs none of these values.

| Variable | Purpose |
| --- | --- |
| `HF_TOKEN` | Read the selected model and later upload competition artifacts |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Authenticate to Modal if it supplies training compute |
| `WHITECIRCLE_API_KEY` | Check read-only API access; trajectory scoring is pending |
| `OPENROUTER_API_KEY` | Optional hosted generation or judging |

You also need a Hugging Face namespace, claimed compute limits, and a White Circle environment ID for
its scoring integration. These settings are not secrets. `doctor` reports variable presence only.
To check White Circle authentication and active condition references without scoring an event, run:

```bash
python -m competition.ledgerpay doctor --check-whitecircle
```

Set `WHITECIRCLE_ENVIRONMENT_ID` or pass `--whitecircle-environment-id` to check whether active
conditions reference your chosen environment and any policies. Set `WHITECIRCLE_REGION` to `eu` or
`us` to match the workspace hosting region, regardless of your country. A local `.env` file is not
loaded automatically; pass it to Docker with `--env-file .env`. Keep the API key in Cloud secret settings.
The check returns counts, without listing account configuration. It cannot discover empty
environments or verify that a policy judges an assistant response. Follow the
[White Circle cookbook](cookbooks/halo-whitecircle-cookbook.md) to configure scoring.

No payment-provider credentials, wallet
signing keys, production database connection, or GitHub token belongs in these fixtures.
