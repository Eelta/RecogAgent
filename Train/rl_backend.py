"""Stage-two-only ART controls; the first-stage ART training path is unchanged.

Install after the Qwen3-VL bridge, then wrap ``await backend.train(...)`` in
``stage2_training_scope``.  Imports stay CUDA-free until the backend is used.
"""

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys


@dataclass(frozen=True)
class Stage2TrainingControls:
    reference_adapter_path: str
    kl_coefficient: float


_CONTROLS = ContextVar("recogagent_stage2_training", default=None)
_PACK_DIAGNOSTICS = ContextVar("recogagent_stage2_pack_diagnostics", default=None)


def _set_pack_phase(phase):
    diagnostics = _PACK_DIAGNOSTICS.get()
    if diagnostics is not None:
        diagnostics["phase"] = phase


def _note_failure(error, note):
    """Keep diagnostics on the original exception, even if stderr is closed."""
    error.add_note(note)
    try:
        print(note, file=sys.stderr, flush=True)
    except Exception:
        pass


def _capture_pack_diagnostics(packed, offset, device):
    """Capture only scalar metadata before a pack can poison its CUDA context."""
    import torch

    pixels = packed.get("pixel_values", [None] * (offset + 1))[offset]
    grids = packed.get("image_grid_thw", [None] * (offset + 1))[offset]
    diagnostics = {
        "pack_offset": int(offset),
        "sequence_length": int(packed["tokens"].shape[-1]),
        "image_patch_rows": 0 if pixels is None else int(pixels.shape[0]),
        "image_count": 0 if grids is None else int(grids.shape[0]),
        "phase": "prepare_inputs",
    }
    if getattr(device, "type", None) == "cuda":
        try:
            free, total = torch.cuda.mem_get_info(device)
            diagnostics["cuda_before_pack_gib"] = {
                name: round(value / 1024**3, 3)
                for name, value in {
                    "allocated": torch.cuda.memory_allocated(device),
                    "reserved": torch.cuda.memory_reserved(device),
                    "free": free,
                    "total": total,
                    "process_peak_allocated": torch.cuda.max_memory_allocated(device),
                }.items()
            }
        except Exception as error:
            diagnostics["cuda_snapshot_error"] = f"{type(error).__name__}: {error}"
    return diagnostics


@contextmanager
def stage2_training_scope(reference_adapter_path, kl_coefficient):
    """Select the Stage2 path for this async task, not unrelated ART calls."""
    path = Path(reference_adapter_path).resolve()
    if not (path / "adapter_config.json").is_file() or not (
        path / "adapter_model.safetensors"
    ).is_file():
        raise ValueError(f"Stage1 reference adapter is incomplete: {path}")
    coefficient = float(kl_coefficient)
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("Stage2 KL coefficient must be finite and non-negative")
    token = _CONTROLS.set(Stage2TrainingControls(str(path), coefficient))
    try:
        yield
    finally:
        _CONTROLS.reset(token)


def restore_raw_advantages(
    packed,
    tokenized_results,
    *,
    seq_len,
    truncate_long_results=False,
    advantage_balance=0.0,
    pack_results=False,
):
    """Undo ART 0.5.18's hidden normalization without changing its packing.

    LocalBackend uses one untruncated history per sequence.  The denominator
    is a single weighted mean across all assistant tokens, so it can be
    recovered before permutation without matching texts or random group IDs.
    Reject other packing modes instead of silently using the wrong scale.
    """
    import torch

    if pack_results or truncate_long_results:
        raise RuntimeError("Stage2 requires unpacked, untruncated ART histories")
    numerator = denominator = 0.0
    num_tokens = num_sequences = 0
    for result in tokenized_results:
        if len(result.token_ids) > seq_len:
            continue
        if not sum(result.assistant_mask[result.prompt_length :]):
            continue
        count = sum(result.assistant_mask)
        advantage = float(result.advantage)
        if advantage_balance > 0 and advantage <= 0:
            advantage *= 1 - advantage_balance
        elif advantage_balance < 0 and advantage >= 0:
            advantage *= 1 + advantage_balance
        weight = float(result.weight)
        if not math.isfinite(advantage) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Stage2 advantages and positive weights must be finite")
        numerator += abs(advantage) * weight * count
        denominator += weight * count
        num_tokens += count
        num_sequences += 1
    mask = packed["assistant_mask"].bool()
    if num_sequences != packed["tokens"].shape[0] or num_tokens != int(mask.sum()):
        raise RuntimeError("ART packing layout changed; cannot restore raw advantages")
    if denominator <= 0:
        raise ValueError("Stage2 batch has no trainable assistant tokens")
    scale = numerator / denominator
    if scale == 0:
        # ART divides zero advantages by zero; turn those NaNs back into zeros.
        packed["advantages"] = torch.zeros_like(packed["advantages"])
    else:
        normalized = packed["advantages"][mask]
        observed = (normalized.abs() * packed["weights"][mask]).mean()
        if not torch.isfinite(normalized).all() or not torch.isclose(
            observed, observed.new_tensor(1.0), rtol=2e-4, atol=2e-5
        ):
            raise RuntimeError("ART advantage normalization changed; refusing Stage2")
        packed["advantages"] = torch.where(
            mask, packed["advantages"] * scale, 0.0
        )
    return packed


@contextmanager
def reference_adapter(model, adapter_path):
    """Use a frozen Stage1 adapter and restore all mutable training flags.

    PEFT's set_adapter toggles requires_grad, including previously frozen
    adapters.  Capture flags before loading, then explicitly restore them.
    ART may delete inactive adapters on checkpoint save, so check each time.
    """
    import torch

    adapter_path = str(Path(adapter_path).resolve())
    name = "recogagent_stage1_" + hashlib.sha256(adapter_path.encode()).hexdigest()[:16]
    previous_adapter = model.active_adapter
    if isinstance(previous_adapter, list):
        previous_adapter = list(previous_adapter)
    grad_flags = {id(param): param.requires_grad for param in model.parameters()}
    mode_flags = {id(module): module.training for module in model.modules()}
    try:
        if name not in model.peft_config:
            model.load_adapter(adapter_path, adapter_name=name, is_trainable=False)
        model.set_adapter(name)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        with torch.no_grad():
            yield name
    finally:
        model.set_adapter(previous_adapter)
        for param in model.parameters():
            # Newly loaded reference parameters must remain frozen.
            param.requires_grad_(grad_flags.get(id(param), False))
        for module in model.modules():
            module.training = mode_flags.get(id(module), False)


def sampled_reference_kl(new_logprobs, ref_logprobs, assistant_mask, weights=None):
    """Independent differentiable k3 KL estimate on sampled assistant tokens.

    Reference probabilities are detached; the penalty is never folded into
    centered advantages (which can cancel under sequence-level importance).
    Mask before arithmetic so padding cannot contribute NaNs or gradients.
    """
    import torch

    mask = assistant_mask.bool()
    policy = new_logprobs[mask].float()
    reference = ref_logprobs.detach()[mask].float()
    log_ratio = reference - policy
    penalties = torch.expm1(log_ratio) - log_ratio
    if weights is not None:
        penalties = penalties * weights[mask].float()
    if not torch.isfinite(penalties).all():
        raise FloatingPointError("Non-finite Stage1 reference KL; update aborted")
    return penalties.sum() / (mask.sum() + 1e-6)


def accumulate_pack_gradients(
    packs, compute_loss, optimizer, *, max_grad_norm, parameters
):
    """Stream ``(payload, token_count)`` packs, then make exactly one update.

    ``compute_loss`` returns a per-token-mean scalar, optionally paired with
    numeric metrics.  Token-weighting reproduces one concatenated batch,
    while each pack's graph is released before the next forward pass.
    """
    import torch

    packs = list(packs)
    if not packs or any(count <= 0 for _, count in packs):
        raise ValueError("Each Stage2 pack must have trainable assistant tokens")
    total_tokens = sum(count for _, count in packs)
    parameters = list(parameters)
    metrics = defaultdict(float)
    failure = None
    try:
        optimizer.zero_grad(set_to_none=True)
        for payload, count in packs:
            result = compute_loss(payload)
            loss, details = result if isinstance(result, tuple) else (result, {})
            if loss.numel() != 1 or not bool(torch.isfinite(loss).all()):
                raise FloatingPointError("Non-finite Stage2 loss; update aborted")
            weight = count / total_tokens
            _set_pack_phase("backward")
            (loss * weight).backward()
            _set_pack_phase("collect_pack_metrics")
            metrics["loss/train"] += float(loss.detach()) * weight
            for key, value in details.items():
                metrics[key] += float(value) * weight
            del result, loss
        _set_pack_phase("clip_gradients")
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, max_grad_norm, error_if_nonfinite=True
        )
        _set_pack_phase("optimizer_step")
        optimizer.step()
        _set_pack_phase("collect_optimizer_metrics")
        metrics["loss/grad_norm"] = float(norm)
    except BaseException as error:
        failure = error
        diagnostics = _PACK_DIAGNOSTICS.get()
        if diagnostics is not None:
            # These are CPU scalars saved before the failure.  Do not query a
            # failed CUDA context here, including for memory statistics.
            _note_failure(error, "[Stage-2 pack failure] " + json.dumps(diagnostics))
        raise
    finally:
        try:
            optimizer.zero_grad(set_to_none=True)
        except BaseException as cleanup_error:
            if failure is None:
                _set_pack_phase("cleanup_gradients")
                diagnostics = _PACK_DIAGNOSTICS.get()
                if diagnostics is not None:
                    _note_failure(
                        cleanup_error, "[Stage-2 pack failure] " + json.dumps(diagnostics)
                    )
                raise
            _note_failure(
                failure,
                "[Stage-2 cleanup failure] optimizer.zero_grad: "
                f"{type(cleanup_error).__name__}: {cleanup_error}",
            )
    metrics["data/step_num_gradient_steps"] = 1.0
    metrics["data/stage2_microbatches"] = float(len(packs))
    metrics["data/step_trainer_tokens"] = float(total_tokens)
    return dict(metrics)


def _compute_stage2_loss(ctx, inputs, config, dev_config, controls, train_module):
    """ART policy objective plus fixed-reference KL, sharing its VLM bridge."""
    import torch
    from art.loss import loss_fn, shift_tensor

    trainer = ctx.trainer
    device = trainer.accelerator.device
    _set_pack_phase("copy_inputs_to_device")
    tensors = {}
    for key, value in inputs.items():
        if key in ("config", "_config", "return_new_logprobs"):
            continue
        if key in ("pixel_values", "image_grid_thw"):
            value = value[0] if value else None
        if value is not None:
            tensors[key] = value.to(device)
    dtype = train_module._get_dtype_for_autocasting(trainer.model)
    if dtype == torch.float16:
        raise ValueError("Stage2 requires BF16/FP32 logprobs; unscaled FP16 is unsafe")
    batch_size, seq_len = tensors["tokens"].shape
    chunk_size = dev_config.get("logprob_calculation_chunk_size", 1024)
    if seq_len % chunk_size:
        raise ValueError("ART sequence length must align with logprob chunk size")
    _set_pack_phase("prepare_attention")
    attn_bias = train_module.calculate_attn_bias(
        batch_size, seq_len, device, tensors["group_ids"], tensors["parent_ids"], dtype
    )
    forward_kwargs = {
        key: tensors[key]
        for key in ("pixel_values", "image_grid_thw")
        if key in tensors
    }
    next_tokens = shift_tensor(tensors["tokens"], 0)
    lm_head_t = trainer.model.get_output_embeddings().weight.t()
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"

    def logprobs(*, no_grad):
        return train_module.calculate_logprobs(
            dtype, trainer, tensors["tokens"], attn_bias, forward_kwargs,
            next_tokens, lm_head_t, chunk_size=chunk_size,
            inference_mode=False, no_grad=no_grad, reference_logprobs=False,
        )

    peft_model = trainer.accelerator.unwrap_model(
        trainer.model, keep_fp32_wrapper=False
    )
    # Reference first: no policy autograd graph exists while adapter flags
    # change.  Restore policy before building its graph/checkpointed forward.
    if controls.kl_coefficient > 0:
        _set_pack_phase("reference_forward")
        with reference_adapter(peft_model, controls.reference_adapter_path):
            ref_logprobs, _ = logprobs(no_grad=True)
    _set_pack_phase("policy_forward")
    new_logprobs, entropies = logprobs(no_grad=False)
    _set_pack_phase("compute_loss")
    policy = loss_fn(
        tensors, new_logprobs, None, entropies,
        {**dev_config, "kl_penalty_coef": 0.0},
    ).policy_loss
    if controls.kl_coefficient > 0:
        kl = sampled_reference_kl(
            new_logprobs, ref_logprobs, shift_tensor(tensors["assistant_mask"], False),
            shift_tensor(tensors["weights"], 0.0),
        )
    else:
        kl = policy.new_zeros(())
    penalty = controls.kl_coefficient * kl
    return policy + penalty, {
        "loss/policy": float(policy.detach()),
        "loss/kl_policy_ref": float(kl.detach()),
        "loss/stage1_kl_penalty": float(penalty.detach()),
        "loss/learning_rate": float(config.learning_rate),
        "train/stage1_kl_coefficient": controls.kl_coefficient,
    }


async def _run_stage2_training(ctx, disk_packed_tensors, config, dev_config, controls):
    from art.preprocessing.inputs import create_train_inputs
    from art.preprocessing.pack import packed_tensors_from_dir

    train_module = importlib.import_module("art.unsloth.train")
    trainer = ctx.trainer
    if config.kl_penalty_coef or dev_config.get("kl_penalty_coef", 0):
        raise ValueError("Use Stage2 independent KL, not ART's centered KL reward")
    if dev_config.get("scale_rewards", True):
        raise ValueError("Stage2 requires scale_rewards=False")
    if dev_config.get("precalculate_logprobs", False):
        raise ValueError("Stage2 uses the saved rollout logprobs")
    if dev_config.get("num_trajectories_learning_rate_multiplier_power", 0):
        raise ValueError("Stage2 requires a fixed configured learning rate")
    if getattr(trainer.args, "fp16", False) or getattr(
        trainer.accelerator, "mixed_precision", None
    ) == "fp16":
        raise ValueError("Stage2 streaming updates require BF16 or FP32, not FP16")
    if getattr(trainer.accelerator, "num_processes", 1) != 1:
        raise ValueError("Stage2 streaming updates require one training process")

    # The original trainer waits on a queue after each pack.  It cannot be
    # reused for a whole-batch accumulation window: no log is emitted until
    # all packs arrive.  Stop it and run this finite, sequential loop instead.
    await ctx.stop_background_training()
    if not ctx.inputs_queue.empty() or not ctx.results_queue.empty():
        raise RuntimeError("Unexpected pending ART queue data before Stage2")
    train_module._reset_optimizer_if_mode_changed(ctx, "rl")
    optimizer = train_module._get_trainer_optimizer(ctx)
    if getattr(optimizer, "scaler", None) is not None:
        raise ValueError("Stage2 does not support an FP16-scaled optimizer")
    # A previous Stage1 Trainer may leave an AcceleratedOptimizer wrapper.
    # Its step can be suppressed by stale sync_gradients state.  In this
    # explicitly single-process, unscaled loop, use its actual optimizer.
    optimizer = getattr(optimizer, "optimizer", optimizer)
    for group in optimizer.param_groups:
        group["lr"] = config.learning_rate
        group["weight_decay"] = 0.1  # Same optimizer regularization as ART.
    packed = packed_tensors_from_dir(**disk_packed_tensors)
    packs = [
        (offset, int(packed["assistant_mask"][offset, 1:].sum()))
        for offset in range(packed["tokens"].shape[0])
    ]
    # Trainer.train() normally invokes Unsloth's for_training hook.  This
    # finite loop bypasses Trainer.train, so invoke that setup explicitly.
    # The loader's prepare_model_for_training has already installed its
    # reentrant-checkpoint input-grad hook; do not install duplicates here.
    for_training = getattr(trainer.model, "for_training", None)
    if callable(for_training):
        for_training(use_gradient_checkpointing=trainer.args.gradient_checkpointing)
    else:
        trainer.model.train()
        if getattr(trainer.args, "gradient_checkpointing", False):
            trainer.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=getattr(
                    trainer.args, "gradient_checkpointing_kwargs", None
                )
            )
    for module in trainer.model.modules():
        model_config = getattr(module, "config", None)
        if model_config is not None and hasattr(model_config, "use_cache"):
            model_config.use_cache = False

    diagnostics = {"phase": "initialize_gradients"}

    def compute(offset):
        diagnostics.clear()
        diagnostics.update(_capture_pack_diagnostics(
            packed, offset, getattr(trainer.accelerator, "device", None)
        ))
        inputs = create_train_inputs(packed, offset, config, dev_config, False)
        return _compute_stage2_loss(ctx, inputs, config, dev_config, controls, train_module)

    # Parameters already owned by the optimizer exclude the subsequently
    # loaded reference adapter.  It remains frozen and is removed by ART save.
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    diagnostic_token = _PACK_DIAGNOSTICS.set(diagnostics)
    try:
        metrics = accumulate_pack_gradients(
            packs, compute, optimizer,
            max_grad_norm=trainer.args.max_grad_norm, parameters=parameters,
        )
    finally:
        _PACK_DIAGNOSTICS.reset(diagnostic_token)
    scheduler = getattr(trainer, "lr_scheduler", None)
    if scheduler is not None:
        scheduler.step()
    trainer.state.global_step += 1
    ctx.warmup_pending = False
    metrics["train/raw_advantages"] = 1.0
    metrics["train/stage1_reference_frozen"] = float(controls.kl_coefficient > 0)
    # ART looks for this exact key when reporting actual optimizer updates.
    from art.metrics_taxonomy import TRAIN_GRADIENT_STEPS_KEY
    metrics[TRAIN_GRADIENT_STEPS_KEY] = 1.0
    return metrics


def install_stage2_backend():
    """Install scoped in-process ART hooks; never modify installed packages."""
    backend_module = importlib.import_module("art.local.backend")
    train_module = importlib.import_module("art.unsloth.train")
    service_module = importlib.import_module("art.unsloth.service")
    pack_module = importlib.import_module("art.preprocessing.pack")
    original_run = train_module.run_unsloth_rl_training
    if getattr(original_run, "_recogagent_stage2_controls", False):
        return
    original_pack = backend_module.packed_tensors_from_tokenized_results
    pack_signature = inspect.signature(original_pack)

    @wraps(original_pack)
    def pack_with_raw_advantages(*args, **kwargs):
        if _CONTROLS.get() is None:
            return original_pack(*args, **kwargs)
        bound = pack_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        if values["pack_results"] or values["truncate_long_results"]:
            raise RuntimeError("Stage2 requires untruncated, unpacked histories")
        packed = original_pack(*args, **kwargs)
        return restore_raw_advantages(
            packed, values["tokenized_results"], seq_len=values["seq_len"],
            truncate_long_results=values["truncate_long_results"],
            advantage_balance=values["advantage_balance"],
            pack_results=values["pack_results"],
        )

    @wraps(original_run)
    async def run_with_stage2_controls(ctx, disk_packed_tensors, config, _config, verbose=False):
        controls = _CONTROLS.get()
        if controls is None:
            async for metrics in original_run(ctx, disk_packed_tensors, config, _config, verbose):
                yield metrics
        else:
            yield await _run_stage2_training(ctx, disk_packed_tensors, config, _config, controls)

    run_with_stage2_controls._recogagent_stage2_controls = True
    backend_module.packed_tensors_from_tokenized_results = pack_with_raw_advantages
    pack_module.packed_tensors_from_tokenized_results = pack_with_raw_advantages
    train_module.run_unsloth_rl_training = run_with_stage2_controls
    service_module.run_unsloth_rl_training = run_with_stage2_controls
