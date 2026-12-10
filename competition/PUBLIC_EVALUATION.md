# Portable Ledgerpe evaluation draft

> Current private release amendment: the original42-file snapshot is preserved in
> `historical-public42.zip` (closed inventory: `historical-public42.inventory.json`). The current server is exact measured confirmation
> SHA256`dd03ff86ccbd88acd74c999979aa7d3d36357948c9bc24626a871a4ac1c71609`:
> only `_wire_value` changed to verify actual transport bytes and JSON equality.
> Both native validators/all other server ASTs remain exact;33/34 original files
> are unchanged. Actual R8 CPU proof passed in an ECR-based Modal Sandbox with
> ENTRYPOINT[] override, not a bare image. Private exact96/full48 payloads are
> staged externally; no public release or clean GPU command is claimed.
> The official wrapper scores ONE selected model per invocation via
> `release.py eval --model base|candidate`; optional `compare` runs both.
> See root LEDGERPE.md and PUBLIC_SOURCE_AMENDMENT.json for current scope.


This source-only draft scores one public merged checkpoint at three inference seeds. Run the same command for the base and trained model, changing only `--model`, `--model-revision` and fresh output/scratch directories. It does not train, publish, upload, install packages or require a Modal account. This current public wrapper has not been run with a model; actual R8 native CPU
proof is retained separately with its narrow Sandbox scope.

The caller must provide a **released public fixture copy**. This draft contains no actual evaluation fixtures, native envelopes, tokenizer assets, checkpoints or canary questions. Do not point it at an original private study directory. `--public-fixture-dir` is an explicit declaration by the caller that this separate local copy is public; it is not a private-study access grant.

## Inside the inference image

Use the immutable public inference image:

```
public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db
```

Mount this directory as `/workspace`. Provide a writable empty `/inputs/native-tokenizer` directory (or a directory already holding exactly the matching four BASE assets). Scratch and outputs must be canonical absolute paths outside this checkout, fresh, empty and disjoint. Provide enough host disk and RAM for the full public model download and enough free GPU memory before running.

With the released dataset and its manifest hash substituted, the one-model command is:

```bash
env PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat:/workspace \
  VLLM_SERVER_DEV_MODE=1 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true \
  python3 -m competition.ledgerpe_public.evaluate \
  --model google/gemma-4-26B-A4B-it \
  --model-revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 \
  --data PUBLIC_OWNER/PUBLIC_EVAL_DATASET --data-revision FORTY_LOWERCASE_HEX \
  --manifest public-eval.json --manifest-sha256 SIXTY_FOUR_LOWERCASE_HEX \
  --seeds 501001 501002 501003 \
  --scratch /scratch/base-runtime --output /scratch/base-result
```

`--model` accepts a complete merged model, not a LoRA adapter. Hub downloads use `token=False` and pinned revisions. There is no API key argument. Replace the two `--data` arguments with `--public-fixture-dir /public-data` for an explicitly public local copy; the manifest pin remains required. `--seconds` bounds the complete download/server/evaluation lifecycle and defaults to 5000. A timeout or failed server cleanup exits with an error and retains partial reports.

Every published merged model must contain the original public `processor_config.json`: 1,689 bytes, SHA256 `32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c`, from base revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The evaluator rejects a missing or changed file before server launch and records its identity. A matching copy is staged under `competition/public-assets/` for release preparation; the evaluator requires the file in the downloaded model itself. This supplements the immutable candidate's original five-file export when preparing a public full model; it does not modify that historical artifact.

**Remaining native compatibility boundary:** the actual original J envelope includes `modal==1.7.0` in `installed_versions`. Frozen inference construction adds that SDK with `python3 -m pip install --no-cache-dir 'modal==1.7.0'` and asserts its version. This does not prove the bare public ECR image contains it; platform injection is also unproven here. Default execution retains the original envelope and will fail if any declared package, including Modal, is absent or different. The selected envelope's installed-package/source check runs before the large checkpoint download and again inside the unchanged server lifecycle. Nothing fakes SDK presence or edits the original proof.

If that public image lacks the unused deployment SDK, Root must first execute a separate, honestly scoped native proof on the actual public image. The optional arguments are:

```
--public-native-envelope /public-data/actual-public-native-envelope.json
--public-native-envelope-sha256 SIXTY_FOUR_LOWERCASE_HEX
--public-native-image-id ACTUAL_IMAGE_ID_RECORDED_IN_THAT_PROOF
```

All three are required together. This path verifies both original and new envelopes with the unchanged full native validator, uses the new envelope for all actual installed-package/source/server checks, and requires identical scientific package versions/source files, renderer assets, frontend sources and tokenization parameters across proofs. Only `modal` is excluded from the cross-envelope equivalence comparison as an unused deployment SDK; **no package asserted by the selected new envelope is excluded from runtime verification**. The new proof must contain its own real native executions. Copying old execution claims, projecting a smaller dictionary from the original proof or relabeling its image ID is not a valid replacement. Summary metadata explicitly records use of this separately executed public proof.

## Optional host Docker command

This command is for the host; the evaluator itself never calls Docker. Set `PUBLIC_*` variables to immutable released identities. Create dedicated scratch and renderer directories on a verified large disk first, then run from this source directory:

```bash
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  --entrypoint python3 \
  -e PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat:/workspace \
  -e VLLM_SERVER_DEV_MODE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e WANDB_DISABLED=true \
  -v "$PWD:/workspace:ro" -v "$PUBLIC_SCRATCH:/scratch" \
  -v "$PUBLIC_RENDERER:/inputs/native-tokenizer" -w /workspace \
  public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db \
  -m competition.ledgerpe_public.evaluate \
  --model "$PUBLIC_MODEL" --model-revision "$PUBLIC_MODEL_REVISION" \
  --data "$PUBLIC_DATA" --data-revision "$PUBLIC_DATA_REVISION" \
  --manifest-sha256 "$PUBLIC_MANIFEST_SHA256" \
  --scratch /scratch/model-runtime --output /scratch/model-result
```

## Public manifest

`public-eval.json` is a small JSON object with exactly these fields. It is a new public release index, not a synthetic private plan or seal.

| Field | Value |
|---|---|
| `schema` | `1` |
| `benchmark` | `"ledgerpe-executor-topology-v1"` |
| `image` | The immutable ECR address above |
| `public` | `true`, declared by the releasing owner |
| `case_count` | Full number of released ordered fixtures |
| `fixtures` | Descriptor of the complete canonical scenario JSONL |
| `evaluation_contract` | Exact `scenario_contract` of that ordered typed case tuple |
| `native_attestation` | Descriptor of the **existing actual schema-2 native envelope**, unchanged |
| `native_image_id` | Original image ID recorded in that envelope; historical provenance, not evidence of the current container's identity |
| `tokenizer_files` | Map with keys `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`; values are descriptors of unchanged BASE assets |
| `canary` | Descriptor of the complete 48-question canonical canary JSONL, or explicit `null` for payment-only scope |

A descriptor is `{"name":"relative/path","bytes":123,"sha256":"<64 lowercase hex>"}`. Names must be distinct, contained and free of symlinks. Fixtures use the unchanged `decode_scenario` format (`family`, `case`, `evidence_store`, `expected`); no cases are regenerated, filtered, reordered or corrected. Canary rows have exactly `id`, `question`, four `choices`, and integer `answer` in `0..3`. A release intended to reproduce the complete J test result must contain the original full ordered 96-case fixture copy and all 48 canary questions, with the original three inference seeds. A payment-only invocation cannot establish the original general-regression result.

The release owner must construct this index from the authorized release process, retain original dataset/training lineage separately, and supply its immutable HF revision and manifest SHA256. This implementation does not open original private payloads to construct it.

## Scientific mapping and admission boundary

The historical34 source files remain byte-identical in the preserved snapshot.
The current draft retains33 original sources plus the exact measured server wire
helper amendment; `competition/frozen-source.json` records their hashes and is checked before evaluation. They include some unused private wrapper definitions because unchanged serving modules import them; the portable entrypoint never invokes private split loaders, TestAccess factories, DEV seals, model-origin readers, billing or provider APIs.

| Private J execution | Public execution |
|---|---|
| Private G split custody and DEV/TEST gate | Explicitly public release manifest, exact file hashes and canonical typed scenario contract |
| Private model Volume and training-origin admission | Anonymous immutable HF checkpoint revision, downloaded complete model and configuration compatibility; no independent claim that this checkpoint came from the submitted recipe |
| J payment policy and grader | Same `ExecutorChatPolicy`, `hosted.evaluate_model`, `InvestigationSession`, JSON parser and canonical evaluation functions |
| J native envelope and running server | Same `verify_decoder_attestation`, installed package/source checks, fixed BASE assets, `running_server` and unchanged server command |
| J capacity and actual served prefixes | Same prefix factory, capacity/output checks and live `/tokenize` verification for every payment/canary prefix |
| J request decoder | Same per-case dynamic schema and xgrammar configuration; same template, no thinking, 8192 context, 768 payment tokens, one attempt, no repair or retry |
| J canary | Same `score_canary`: two ordered 24-question chunks per seed, same exact-letter grader and failure denominator, unconstrained plain requests |

The new payment report wrapper calls the same policy and canonical grading leaves as J's `score_payment`. It adds public scope labels and keeps actor/request traces. It does not alter grades, including parse-valid unsafe answers or failures. It omits J's additional `_JournalPolicy` per-case progress journal; interrupted runs retain actor/request traces and are not reported as completed scores.

The launcher requires the pinned ECR image. Native-envelope image IDs remain historical provenance. Runtime installed-version/source checks and live server/renderer checks are retained; this program does not cryptographically attest the current container digest. It performs no new native proof construction.

## Image compatibility and validation status

The current official [competition README](https://github.com/whitecircle/halo/blob/competition/README.md) says an unmerged base before Halo 1.3.1 retains the 1.3.0 training image; moving the base to 1.3.1 requires a new measurement. The local competition base remains `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` on the 1.3.0 side. The official [rollout-server guide](https://github.com/whitecircle/halo/blob/competition/agent-docs/infrastructure/rollout-servers.md) and CLAUDE.md separate inference containers from the ABI-incompatible training stack. This evaluator uses the public digest already selected by the frozen J inference source; it does not import Halo trainers or require the training image's Transformers/Torch versions to match the inference image.

Validation performed here: eight standard-library tests on invented fixtures/arguments, canonical parser/grader behavior and exact public processor admission, run in the existing client image with network disabled; copied-source hash verification against R9; static syntax checks. These unit tests are not model scores. No original TEST/canary payload access, public download, native execution, server or GPU execution was performed. Ruff is absent from the available client image and was not installed. Full public-model, asset and server compatibility remains unverified. Root must validate the released inputs and actual candidate under the authorized DEV/result gates before calling this a complete reproduction command or using it in a final manifest.

Run the pure checks with:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
```

Source attribution: LedgerPe competition source from the participant's frozen R9 bundle. Separable evaluator code follows the competition Terms' Apache-2.0 requirement; original third-party licenses remain applicable. This directory is outside Git and is not a published or final submission.
