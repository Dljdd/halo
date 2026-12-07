# LedgerPe payment incidents

You can replay fictional LedgerPe on-ramp, off-ramp and swap investigations, inspect evidence,
score a diagnosis, and export demonstrations for Halo training. For example, you can compare an
internally pending payout with provider settlement evidence before recommending status reconciliation.
Evidence sources are simulated; the package has no live payment-provider connection and moves no funds.
The payment-failure simulator also replays seeded defects against a correct implementation.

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
provenance, lookup accounting and supported per-leg balances. It deducts stated fees, counts unique
transfers and rejects contradictory or non-canonical evidence. A correct answer with unseen evidence
fails. White Circle can separately audit free-text explanations and unsafe recommendations.

The rules baseline can solve the initial families. These cases validate the environment and evaluator;
their results do not establish a need for model training. The initial CLI benchmark and dataset export reserve
contradictory provider history, unmatched deposits, chain reorgs and fee-adjusted settlement entirely
for evaluation. Six other families provide training demonstrations, including partial settlement and
reordered webhooks. That reservation applies to the initial export. The primitive and mixed training
curricula cover broader causes and actions, with case-grouped validation and separate overlap checks
against the frozen compositional final pool. Production generalization remains untested.

## Export demonstrations

```bash
python -m competition.ledgerpay export --output /tmp/ledgerpay-halo/data --count 120 --seed 0
```

You receive `train.jsonl`, `eval_cases.jsonl`, `eval_references.jsonl`, and a manifest of file hashes.
The training rows contain observable conversations produced by the rules baseline. Reference answers
are separate from evaluation case inputs. Keep `eval_references.jsonl` outside model prompts.
The same arguments produce the same files. The 600-case export was used for completed Halo SFT runs.
The [mixed training dataset](../competition/artifacts/ledgerpay-mixed-private-hf/README.md) combines
those unchanged trajectories with the filtered primitive curriculum under a separate data identity.

## Evaluate a served model

Point the CLI at a chat-completions endpoint serving the base model or a trained checkpoint:

```bash
python -m competition.ledgerpay evaluate --policy model \
  --base-url http://127.0.0.1:19001/v1 --model model-name --count 24 --seed 0 \
  --request-limit 72 --output /tmp/ledgerpay-halo/model-evaluation.json
```

The server must return the JSON action protocol in `competition/ledgerpay/protocol.py`. Protocol errors,
transport failures, and exhausted request budgets count as failed cases in the headline score.
The report preserves visible conversation traces and provider usage. Missing cost information stays
unknown. The request limit bounds API attempts, including failures; the client does not retry.
For an authenticated endpoint, pass a secret variable name with `--api-key-env`.
The CLI reads its value from the environment.
Remote endpoints require HTTPS, redirects are refused, and named OpenRouter/OpenAI credentials are
restricted to their provider host.

The protocol shows the remaining lookup budget after every observation. One outer JSON code fence
is accepted; values and diagnoses are never repaired. Inference and supervised export use the same
conversation builder. Portable JSON keeps those conversations usable with different chat servers;
native tool-call formats would require server-specific training templates and parsers.

Reports hash the scenario contract and grading source. Matched base/trained comparisons must use
identical contracts and generation settings. Numeric cases that fail to finish remain in the numeric
accuracy denominator.

For a small OpenRouter development run, use the training-family split:

```bash
python -m competition.ledgerpay evaluate --policy model --split train \
  --base-url https://openrouter.ai/api/v1 --model google/gemma-4-26b-a4b-it \
  --api-key-env OPENROUTER_API_KEY --count 4 --seed 0 --request-limit 12 \
  --output /tmp/ledgerpay-halo/gemma-development.json
```

Freeze the prompt and generation settings before scoring an unseen evaluation pool. Hosted inference
checks the investigation protocol; matched Halo-trained comparisons also bind the served weights
and evaluation contract.
You can inspect the [initial hosted baseline](../competition/artifacts/ledgerpay-hosted/summary.json)
and its recorded traces as a protocol pilot. Protocol and lookup-budget failures dominate this
pilot, so it does not isolate payment-reasoning ability. Later protocol versions use different cases
and grading contracts; those runs are not a training comparison with this historical pilot.

## Configure trajectory scoring

Set the White Circle region, environment ID and secret as described below. Create separate,
content-versioned policies and calibrate them before collecting rewards:

```bash
python -m competition.ledgerpay whitecircle configure --request-limit 8
python -m competition.ledgerpay whitecircle calibrate --request-limit 12 --count 8 \
  --output /tmp/ledgerpay-halo/calibration.json
```

Configuration reuses exact matching resources and refuses conflicting definitions. It never updates
or deletes existing account defaults. A metadata marker restricts the policies to these investigations.
Request limits include configuration reads and scoring calls. Missing or failed verdicts stay unscored;
event submissions are paced and are not automatically retried. Calibration exits nonzero on a mismatch.

## Collect offline rewards

```bash
python -m competition.ledgerpay rollouts --count 36 --samples-per-case 3 --seed 29 \
  --temperature 0.7 --base-url https://openrouter.ai/api/v1 --model google/gemma-4-26b-a4b-it \
  --api-key-env OPENROUTER_API_KEY --request-limit 108 --whitecircle \
  --whitecircle-request-limit 220 --output /tmp/ledgerpay-halo/rl-data
```

You receive `offline-grpo.jsonl` and a report of every requested group, candidate, reward and failure.
Each group has one visible decision-history prompt and several single-assistant completions.
Canonical task success contributes the main reward; the White Circle score contributes up to 0.25.
An unscored audit or transport failure omits the whole group and records why. Flat reward groups stay
in the export and report. The training preflight counts usable groups after dropping those flat groups.
The collector accepts training families only.

Stock Halo's offline trainer learns every token of a completion. Keeping environment observations in
the prompt prevents training the model to produce those observations. The stock online White Circle
reward adapter is not wired to this custom metadata scope.

## Prepare training

The candidate SFT and offline GRPO recipes use pinned `google/gemma-4-26B-A4B-it` attention LoRA.
Halo SFT training, checkpoint resume, export and matched H200 serving have completed.
The [original SFT20 held-out comparison](../competition/artifacts/ledgerpay-evaluation20-r4/independent-review.json)
records a regression. The [original aligned100 development run](../competition/artifacts/ledgerpay-development-aligned100-original-r3/README.md)
improved task success on known training families while reducing required settlement coverage.
That development result does not establish unseen-composition generalization.

The selected mixed500
[primary comparison](../competition/artifacts/ledgerpay-compositional-mixed500-r1/independent-review.json)
increases task success but regresses on required supported-settlement checks and unsupported certainty.
The [live clean-checkout verification](../competition/artifacts/ledgerpay-clean-reproduction-mixed500-r1/independent-review.json)
reproduces those counts as separate additional points, with both checkout inventories unchanged.
The model remains a research prototype unsuitable for live payment decisions.
Follow the [LedgerPe training guide](ledgerpay-training.md)
for machine checks, the bounded smoke/resume job, adapter export and serving, and matched evaluation.
For credit-funded compute, use the [Modal runner guide](ledgerpay-modal.md) to review the job and
verify billing limits before submission.

The [writeup](../competition/WRITEUP.md) and
[submission manifest](../competition/submission.yaml) link the public selected model and datasets.
The [offline investigation playground](../competition/demo/README.md) replays three fictional training
cases with the rules teacher. It demonstrates evidence lookup, per-leg balances and citations without
running the trained model or connecting to a payment system.

## Add credentials

Add secret values in the Cloud environment's secret settings. Use the existing
[environment template](../.env.example) only if you need a local, git-ignored `.env` file.
The CPU foundation needs none of these values.

| Variable | Purpose |
| --- | --- |
| `HF_TOKEN` | Run Hugging Face Jobs, read private inputs and upload competition artifacts |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | Authenticate to Modal if it supplies training compute |
| `MODAL_CREDIT_CODE` | Redeem a billing promotion; it does not authenticate jobs |
| `WHITECIRCLE_API_KEY` | Configure separate policies and score fictional trajectories |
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
