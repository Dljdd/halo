"""K native single-H200 text LoRA; original model math with current K custody/value labels."""

import hashlib
import inspect
from pathlib import Path

import torch
from huggingface_hub import constants as hub_constants
from kdata import DecisionValueCollator, training_mask_proofs, verify_loaded_rows
from kdata import runtime_identity as current_runtime_identity
from transformers import TrainerCallback
from trl import SFTConfig
from weights import (
    MODEL,
    REVISION,
    build_audit_callback,
    require,
    restore_weights_only,
    save_record,
    training_template,
)

from halo.checkpoint.parallel.adapters import restore_adapters
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.collators.factory import select_data_collator
from halo.data.pipeline.coordinated_map import datasets_cache_dir
from halo.data.sources.loading import load_datasets_auto
from halo.data.turn_markers import resolve_eos_token_ids
from halo.entrypoints.data_setup import (
    disable_trl_dataset_prep,
    load_script_datasets,
    prepare_chat_text_split,
    reject_trl_dataset_prep_args,
    resolve_vlm_run,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    plan_row_attention,
)
from halo.entrypoints.run_setup import install_log_tee
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    run_trainer,
    with_distributed_teardown,
)
from halo.log import configure_training_logging
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.runtime.filesystem import verify_input_filesystem_sharing
from halo.runtime.process_group import init_distributed
from halo.trainers.sft import DistributedSFTTrainer


def source_descriptor(call):
    path = Path(inspect.getsourcefile(call)).resolve()
    require(path.is_file() and path.stat().st_size <= 64 * 1024 * 1024, "Actual API source must be bounded")
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def runtime_identity():
    return current_runtime_identity()


def run_training(recipe, plan):
    require(
        runtime_identity() == plan["native_data_bindings"]["runtime"], "Actual native runtime differs from preflight"
    )
    require(
        not recipe.get("full_determinism") and "ddp_timeout" not in recipe,
        "Unsupported deterministic/timeout overrides",
    )
    require(not Path(recipe["output_dir"]).exists(), "Fresh native output directory required")
    configure_training_logging()
    init_distributed()
    verify_input_filesystem_sharing(
        {"HF_HUB_CACHE": hub_constants.HF_HUB_CACHE, "HF_DATASETS_CACHE": datasets_cache_dir()}
    )
    script, training, model, dist = HaloArgumentParser(
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
    ).parse_dict(recipe)
    require(
        model.model_name_or_path == MODEL
        and model.model_revision == REVISION
        and model.trust_remote_code is False
        and model.use_peft is True
        and model.lora_r == 16
        and model.lora_alpha == 32
        and set(model.lora_target_modules) == {"q_proj", "k_proj", "v_proj", "o_proj"},
        "Pinned E-compatible base and LoRA construction required",
    )
    require(
        not model.load_in_4bit and not model.load_in_8bit and model.attn_implementation == "sdpa",
        "Quantization or non-SDPA paths are unsupported",
    )
    require(
        training.bf16 is True
        and training.max_length == 8192
        and training.packing is False
        and training.padding_free is False
        and not getattr(training, "resume_from_checkpoint", None)
        and not training.full_determinism
        and not training.torch_compile,
        "Raw padded8192 fresh-run recipe required",
    )
    require(
        script.test_size is None
        and script.dataset_ratio is None
        and script.conversation_field == "prompt"
        and script.train_on_completions_only
        and script.train_on_last_assistant_only
        and not script.tree_packing
        and script.token_sources is None
        and not script.generate_eval_examples
        and not script.gates_mtp_acceptance
        and script.moe_balancing == "none",
        "Only native final-decision raw text is supported",
    )
    require(
        training.per_device_train_batch_size == 1
        and training.per_device_eval_batch_size == 1
        and training.gradient_accumulation_steps == 8
        and training.max_steps == plan["expected_update_steps"]
        and training.max_steps > 0,
        "Prospectively fixed update count/batch geometry required",
    )
    require(
        training.push_to_hub is False and training.report_to in ([], ["none"], "none"),
        "Remote publishing and logging are disabled",
    )
    require(
        all(
            getattr(dist, field) == 1
            for field in (
                "expert_parallel_size",
                "context_parallel_size",
                "tensor_parallel_size",
                "expert_tensor_parallel_size",
                "pipeline_parallel_size",
            )
        )
        and not dist.init_from_scratch
        and not dist.frozen_quantized_experts
        and not dist.use_grouped_gemm
        and dist.lowp_precision == "bf16",
        "Distributed or random/quantized base paths are unsupported",
    )
    require(
        dist.bf16_optimizer is False and training.optim == "adamw_torch",
        "Only explicitly fresh stock AdamW supported by this draft",
    )
    require(
        script.force_chat_template is True
        and script.chat_template == plan["training_template_path"]
        and script.tokenizer_backend == "hf"
        and not script.text_only_model
        and not script.allow_optimizer_warm_restart
        and not script.overwrite_output_dir,
        "Explicit derivative/native model/fresh-run setup required",
    )
    require(
        script.mtp_head_request is None and not script.allow_cross_document_linear_attention,
        "MTP and cross-document modes are unsupported",
    )
    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(0),
        "One admitted H200 required",
    )
    require(
        not Path(training.output_dir).exists() and not Path(training.output_dir).is_symlink(),
        "Fresh native output directory required",
    )
    reject_trl_dataset_prep_args(
        "J native text SFT", training, render_remedy="native J conversations are prepared once"
    )
    install_log_tee(training.output_dir)
    checkpoint = probe_checkpoint(MODEL, revision=REVISION, trust_remote_code=False)
    context = init_training_script(
        script, training, model, dist, script_prefix="j-sft", trainer_cls=DistributedSFTTrainer
    )
    require(
        context.resume_checkpoint is None
        and context.model_source == MODEL
        and context.parallelism_config.world_size == 1,
        "Native context must remain a fresh base build",
    )
    (datasets, is_preprocessed), presharded = load_script_datasets(
        script, context.parallelism_config, loader=load_datasets_auto, conversation_field=script.conversation_field
    )
    require(
        is_preprocessed is False
        and set(datasets) == {"train", "test"}
        and len(datasets["train"]) == plan["counts"]["train"]
        and len(datasets["test"]) == plan["counts"]["internal_ce"],
        "Exact raw TRAIN/internal-CE rows required",
    )
    verify_loaded_rows(datasets, plan["native_data_bindings"])
    require(
        resolve_vlm_run(script, model, datasets, text_only_model=script.text_only_model, vlm_checkpoint=checkpoint[1])
        is False,
        "Image training rows are unsupported",
    )
    attention = plan_row_attention(
        model,
        training,
        sinks_policy=SinksPolicy.from_flags(reset_sinks=script.reset_sinks, train_sinks=script.train_sinks),
        checkpoint_config=checkpoint[0],
    )
    policy = load_policy_model(context, training, model, script, vlm_run=False, attn_default=attention.attn_default)
    tokenizer = apply_max_length(training, script, policy.model, policy.tokenizer)
    processing = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, False)
    require(
        hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == training_template["sha256"],
        "Native training tokenizer did not use the declared derivative",
    )
    require(
        {
            name: source_descriptor(call)
            for name, call in {
                "class": type(tokenizer),
                "encode": tokenizer.encode,
                "apply_chat_template": tokenizer.apply_chat_template,
            }.items()
        }
        == plan["native_data_tokenizer_sources"],
        "Actual tokenizer implementation differs from preflight",
    )
    peft = configure_adapter_training(script, policy.model, model, "CAUSAL_LM")
    train_rows, ce_rows = prepare_chat_text_split(
        datasets,
        tokenizer,
        script,
        training,
        policy.model.config,
        policy.model.generation_config,
        desc="Processing J TRAIN/internal CE",
    )
    require(
        len(train_rows) == plan["counts"]["train"] and len(ce_rows) == plan["counts"]["internal_ce"],
        "Native processing dropped a row",
    )
    verify_loaded_rows({"train": train_rows, "test": ce_rows}, plan["native_data_bindings"], tokenized=True)
    collator = select_data_collator(
        tokenizer=tokenizer,
        padding_free=False,
        packing=False,
        train_on_completions_only=True,
        assistant_message_template=script.assistant_message_template,
        pad_to_multiple_of=training.pad_to_multiple_of,
        use_context_parallel=False,
        train_on_last_assistant_only=True,
        model_config=policy.model.config,
        generation_config=policy.model.generation_config,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        keeps_packed_rows=False,
        allow_cross_document_linear_attention=False,
        emit_varlen_one_document=True,
    )
    # Only label scope changes: real native rows/collator and all model math above remain original.
    eos = resolve_eos_token_ids(tokenizer, policy.model.config, policy.model.generation_config)
    proofs = training_mask_proofs(plan, tokenizer, collator, train_rows, ce_rows, eos)
    collator = DecisionValueCollator(collator, proofs)
    callbacks = configure_balancing_and_build_callbacks(script, training, policy.model, context)
    disable_trl_dataset_prep(training)
    trainer = DistributedSFTTrainer(
        model=policy.model,
        args=training,
        train_dataset=train_rows,
        eval_dataset=ce_rows,
        processing_class=processing,
        peft_config=peft,
        data_collator=collator,
        callbacks=callbacks,
        **distributed_trainer_kwargs(script, context.parallelism_config, dataset_presharded=presharded),
    )
    parameters = restore_weights_only(
        trainer, Path(plan["adapter_directory"]), Path(plan["adapter_model_file"]), restore_adapters
    )
    audit = build_audit_callback(
        TrainerCallback, parameters, plan["fresh_state"], Path(training.output_dir) / "fresh-state.json"
    )
    trainer.add_callback(audit)
    save_record(
        Path(training.output_dir) / "training-serving-template-binding.json",
        {
            "schema": 1,
            "training_template": plan["native_data_bindings"]["training_template"],
            "serving_template": plan["native_data_bindings"]["native_template"],
            "original_serving_template_required_for_export": True,
            "training_template_must_not_define_inference_identity": True,
            "E_adapter_input_files": plan["adapter_files"],
            "K_actual_cpu_mask_receipt_sha256": plan["native_data_receipt_sha256"],
            "label_scope": "actual-token-offset-overlap-with-disposition-and-next_action-string-contents-only",
            "old_J_native_data_authority_claimed": False,
        },
    )
    run_trainer(trainer, context, method_name="SFT")
    require(
        audit.called
        and type(trainer.state.global_step) is int
        and trainer.state.global_step == plan["expected_update_steps"],
        "Native training did not finish the fixed update count",
    )


run_training = with_distributed_teardown(run_training)
