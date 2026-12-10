"""Unchanged original weights-only E500 restore and fresh AdamW/state callbacks.

Functions are copied byte-for-byte from original warmstart.py; no legacy J data
or historical native receipt is treated as K authority.
"""
import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
training_template = {"bytes": 18792, "sha256": "ea9d7aa8830a0664c1601037f4e8ebfa943ec1a8da3b8726e6f081e580d753a9"}


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save_record(path, value):
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def trainable(model):
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    require(
        parameters and all(".lora_A." in n or ".lora_B." in n for n in parameters),
        "Only declared attention LoRA parameters may train",
    )
    require(len({id(p) for p in parameters.values()}) == len(parameters), "Unexpected trainable parameter aliases")
    return parameters


def restore_weights_only(trainer, adapter_directory, expected_file, restore):
    require(
        trainer.optimizer is None
        and trainer.lr_scheduler is None
        and type(trainer.state.global_step) is int
        and trainer.state.global_step == 0,
        "Restore before fresh optimizer/scheduler initialization",
    )
    before = trainable(trainer.model)
    restored = restore(str(adapter_directory), trainer.model, is_cp_mode=False)
    require(
        restored is not None and Path(restored) == expected_file,
        "Native restore must consume the admitted E adapter exactly",
    )
    after = trainable(trainer.model)
    require(
        set(after) == set(before) and all(after[n] is before[n] for n in before),
        "Adapter restoration replaced trainable parameters",
    )
    require(
        trainer.optimizer is None
        and trainer.lr_scheduler is None
        and type(trainer.state.global_step) is int
        and trainer.state.global_step == 0,
        "Weights-only restore changed fresh training state",
    )
    return after


def checked_fresh_state(state, model, optimizer, scheduler, parameters, expected):
    require(
        type(state.global_step) is int
        and state.global_step == 0
        and (state.epoch is None or type(state.epoch) in (int, float) and state.epoch == 0),
        "Fresh Trainer state required",
    )
    current = trainable(model)
    require(
        set(current) == set(parameters) and all(current[n] is parameters[n] for n in parameters),
        "Callback model has different trainable parameters",
    )
    require(
        optimizer is not None and scheduler is not None, "Native optimizer and scheduler must exist at train begin"
    )
    raw_optimizer = optimizer
    if type(optimizer).__module__ == "accelerate.optimizer" and type(optimizer).__name__ == "AcceleratedOptimizer":
        raw_optimizer = optimizer.optimizer
        require(optimizer.state is raw_optimizer.state, "Unknown optimizer wrapper state")
    identity = type(raw_optimizer).__module__ + "." + type(raw_optimizer).__qualname__
    require(
        identity == expected["optimizer_class"]
        and isinstance(raw_optimizer.state, Mapping)
        and not raw_optimizer.state,
        "Unadmitted optimizer or nonempty moments",
    )
    optimizer_parameters = [p for group in raw_optimizer.param_groups for p in group["params"]]
    require(
        len(optimizer_parameters) == len(parameters)
        and {id(p) for p in optimizer_parameters} == {id(p) for p in parameters.values()},
        "Optimizer parameters differ from trainable adapters",
    )
    scheduler_state = scheduler.state_dict()
    for key in ("last_epoch", "_step_count"):
        require(
            type(expected[key]) is int
            and type(scheduler_state.get(key)) is int
            and scheduler_state[key] == expected[key],
            "Scheduler is not at the admitted fresh initialization",
        )
    lrs = scheduler_state.get("_last_lr")
    require(
        type(lrs) is list
        and len(lrs) == len(raw_optimizer.param_groups)
        and type(expected["initial_lr"]) in (int, float)
        and math.isfinite(expected["initial_lr"])
        and all(type(lr) in (int, float) and math.isfinite(lr) and lr == expected["initial_lr"] for lr in lrs),
        "Initial learning rates differ from the NEW schedule",
    )
    return {
        "global_step": 0,
        "optimizer_class": identity,
        "optimizer_state_entries": 0,
        "trainable_parameter_names_sha256": hashlib.sha256(canonical(sorted(parameters))).hexdigest(),
        "scheduler_state": scheduler_state,
    }


def build_audit_callback(callback_type, parameters, expected, output):
    """Use the real public TrainerCallback type at runtime; no vendor class is patched."""

    class FreshStateAudit(callback_type):
        def __init__(self):
            self.called = False

        def on_train_begin(self, args, state, control, **kwargs):
            require(not self.called, "A warm-start run may begin only once")
            self.called = True
            record = checked_fresh_state(
                state, kwargs["model"], kwargs.get("optimizer"), kwargs.get("lr_scheduler"), parameters, expected
            )
            save_record(output, {"schema": 1, "status": "FRESH_OPTIMIZER_SCHEDULER_STARTUP_VERIFIED", **record})
            return control

    return FreshStateAudit()
