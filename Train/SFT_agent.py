#!/usr/bin/env python3
"""SFT warm-start training for the local Qwen3-VL-8B agent on teacher trajectories.

Consumes the trajectories approved by ``Train/SFT_filter.py``
(``Train/sft_data/trajectories_sup/*.json``) and fine-tunes the local
Qwen3-VL-8B-Instruct model with a LoRA adapter (Unsloth, 4-bit base). The
resulting adapter is the recommended starting point for stage-1 GRPO in
``Train/LangChain_Agent_RL.py``.

Pipeline
--------
The script converts approved trajectories into native Qwen multimodal-message
JSONL, then immediately trains with the hyper-parameters in
``Train/sft_config.json``. Tool schemas, calls, responses, and every trajectory
image are preserved in inference-time order.

Data protocol
-------------
* The first user turn carries native text + image content blocks in the same
  order used by rollout.
* Assistant tool calls stay structured ``tool_calls`` and tool results keep
  role ``tool``; Qwen's own chat template emits the XML protocol.
* ``InspectionAnswer`` is the final structured-output tool call and is not
  duplicated as a second plain JSON answer.
* A trajectory is usable only when it is schema-valid and its anomaly
  classification matches the pool label.

Environment
-----------
Run under the training environment created by ``Train/setup_agent_rl_env.sh``:

    source ~/.venv-agent-rl/bin/activate
    python Train/SFT_agent.py

Output
------
* ``Train/sft_data/prepared/sft_dataset.jsonl``  prepared rows
* ``Train/sft_output/<run>/adapter/``            LoRA adapter + tokenizer
* ``Train/sft_output/<run>/train_log.json``      trainer summary
* ``Train/sft_output/best_adapter/``             stable best adapter for RL/test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_PATH = Path(__file__).resolve()
TRAIN_DIR = SCRIPT_PATH.parent
PROJECT_ROOT = TRAIN_DIR.parent
DEFAULT_CONFIG = TRAIN_DIR / "sft_config.json"
DEFAULT_SFT_DATA_DIR = TRAIN_DIR / "sft_data"
DEFAULT_TRAJECTORIES_SUBDIR = "trajectories_sup"
DEFAULT_OUTPUT_DIR = TRAIN_DIR / "sft_output"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "hugging_face_cache" / "Qwen3-VL-8B-Instruct"

# Mirrors Utils/Langchain_Agent.SYSTEM_PROMPT so dataset conversion does not
# require importing the full agent stack. Training prefers the live symbol.
SYSTEM_PROMPT_LITERAL = (
    "You are an industrial visual inspection expert. Inspect all supplied "
    "images and return only the requested structured response. For a normal "
    "image, use is_anomaly=false, defect_type=null, and regions=[]. For a "
    "defective image, provide at least one region. Every region must contain "
    "bbox=[xmin,ymin,xmax,ymax] in normalized 0-1000 coordinates, and "
    "description must not be empty. "
)


def load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"config must be a JSON object: {path}")
    return payload


def list_trajectories(
    sft_dir: Path, trajectories_subdir: str = DEFAULT_TRAJECTORIES_SUBDIR
) -> list[dict[str, Any]]:
    trajectories_dir = sft_dir / trajectories_subdir
    if not trajectories_dir.is_dir():
        raise FileNotFoundError(
            f"no filtered trajectories found in {trajectories_dir}; "
            "run Train/SFT_filter.py first"
        )
    trajectories = []
    for path in sorted(trajectories_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            trajectories.append(payload)
    return trajectories


# ---------------------------------------------------------------------------
# Trajectory -> native Qwen multimodal messages (pure stdlib)
# ---------------------------------------------------------------------------


def _resolve_image(
    file_ref: str | None,
    sft_dir: Path,
    project_root: Path,
) -> str | None:
    if not file_ref:
        return None
    path = Path(file_ref)
    if path.is_absolute():
        if path.is_file():
            return file_ref
    else:
        candidate = sft_dir / path
        if candidate.is_file():
            return str(candidate)
        candidate = project_root / path
        if candidate.is_file():
            return str(candidate)
    return None


def render_message_blocks(
    blocks,
    sft_dir: Path,
    images_out: list[str],
) -> list[dict[str, str]]:
    """Convert portable blocks to native Qwen multimodal content blocks."""
    parts: list[dict[str, str]] = []
    for block in blocks or []:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text" and "text" in block:
            parts.append({"type": "text", "text": str(block["text"])})
        elif block_type == "image":
            resolved = _resolve_image(block.get("file"), sft_dir, PROJECT_ROOT)
            if resolved is None:
                parts.append({"type": "text", "text": "[tool image missing]"})
            else:
                parts.append({"type": "image", "image": resolved})
                images_out.append(resolved)
        else:
            parts.append(
                {"type": "text", "text": f"[unsupported block {block_type!r}]"}
            )
    return parts


def _content_text(blocks: list[dict[str, str]]) -> str:
    return "\n".join(
        str(block.get("text", "")) for block in blocks if block.get("type") == "text"
    )


def _messages_with_pixel_limits(
    messages: list[dict[str, Any]], min_pixels: int, max_pixels: int
) -> list[dict[str, Any]]:
    """Copy messages and attach the same Qwen pixel limits used by RL."""
    # JSON round-trip is deliberate: message payloads are JSON-native and the
    # training copy must not mutate prepared rows reused by preview/auditing.
    copied = json.loads(json.dumps(messages, ensure_ascii=False))
    for message in copied:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image":
                block["min_pixels"] = min_pixels
                block["max_pixels"] = max_pixels
    return copied


def _find_token_pattern(tokens: list[int], pattern: list[int], start: int) -> int:
    stop = len(tokens) - len(pattern) + 1
    for index in range(start, max(start, stop)):
        if tokens[index : index + len(pattern)] == pattern:
            return index
    return -1


def _mask_assistant_labels(
    batch: dict[str, Any], assistant_prefix: list[int], message_start: list[int]
) -> dict[str, Any]:
    """Preserve image/pad masks while supervising only assistant spans."""
    import torch  # noqa: PLC0415

    input_ids = batch["input_ids"]
    original_labels = batch["labels"]
    labels = torch.full_like(original_labels, -100)
    for row_index, tensor in enumerate(input_ids):
        tokens = tensor.tolist()
        cursor = 0
        while True:
            assistant = _find_token_pattern(tokens, assistant_prefix, cursor)
            if assistant < 0:
                break
            content_start = assistant + len(assistant_prefix)
            next_message = _find_token_pattern(tokens, message_start, content_start)
            content_end = len(tokens) if next_message < 0 else next_message
            labels[row_index, content_start:content_end] = original_labels[
                row_index, content_start:content_end
            ]
            cursor = content_end
    batch["labels"] = labels
    return batch


def make_assistant_only_vision_collator(
    collator_class: type, model: Any, processor: Any, **kwargs: Any
) -> Any:
    """Create a real Unsloth VLM-collator subtype with exact role masking.

    Unsloth detects vision collation with ``isinstance``. A wrapper is mistaken
    for a text collator and replaced internally, so masking must live in a
    subclass of the installed vision-collator class.
    """
    tokenizer = getattr(processor, "tokenizer", processor)
    assistant_prefix = tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False
    )
    message_start = tokenizer.encode("<|im_start|>", add_special_tokens=False)
    if not assistant_prefix or not message_start:
        raise ValueError("Qwen assistant/message markers could not be tokenized")

    class AssistantOnlyVisionDataCollator(collator_class):
        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            batch = super().__call__(features)
            return _mask_assistant_labels(batch, assistant_prefix, message_start)

    return AssistantOnlyVisionDataCollator(model, processor, **kwargs)


def _tool_system_prompt(system_prompt: str, tools: list[dict[str, Any]]) -> str:
    """Embed the Qwen tool preamble because the vision collator has no tools kwarg."""
    if not tools:
        return system_prompt
    schemas = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)
    return (
        f"{system_prompt}\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{schemas}\n</tools>\n\n"
        "For each function call, return a json object with function name and "
        "arguments within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )


def trajectory_to_sharegpt(
    trajectory: dict[str, Any],
    sft_dir: Path,
) -> dict[str, Any] | None:
    """Convert one trajectory into a sharegpt row (or None if unusable)."""
    schema_valid, label_match, usable = _trajectory_quality(trajectory)
    if not usable:
        return None
    messages = trajectory.get("messages") or []
    if not messages:
        return None
    prompt = str(trajectory.get("prompt") or "")
    # Input image is the first user-turn image block ("kind": "input").
    input_ref = None
    for message in messages:
        if message.get("role") != "user":
            continue
        for block in message.get("content") or []:
            if block.get("type") == "image" and block.get("kind") == "input":
                input_ref = block.get("file")
                break
        if input_ref:
            break
    if input_ref is None:
        return None
    input_image = _resolve_image(input_ref, sft_dir, PROJECT_ROOT)
    if input_image is None:
        print(
            f"  drop [input image missing]: {trajectory.get('sample_id', '?')}",
            flush=True,
        )
        return None

    tools = trajectory.get("tools") or []
    messages_out: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": _tool_system_prompt(_live_system_prompt(), tools),
        }
    ]
    images: list[str] = []
    has_final_answer = False
    added_input = False

    for message in messages:
        role = message.get("role")
        if role == "user":
            if added_input:
                continue
            rendered: list[dict[str, str]] = [
                {"type": "text", "text": prompt},
                {"type": "image", "image": input_image},
            ]
            images.append(input_image)
            messages_out.append({"role": "user", "content": rendered})
            added_input = True
        elif role == "assistant":
            message_type = message.get("type")
            if message_type == "tool_call":
                tool_calls = message.get("tool_calls") or []
                text = _content_text(
                    render_message_blocks(message.get("content"), sft_dir, images)
                )
                native_calls = [
                    {
                        "type": "function",
                        "function": {
                            "name": str(call.get("name", "")),
                            "arguments": call.get("arguments", {}),
                        },
                    }
                    for call in tool_calls
                ]
                messages_out.append(
                    {
                        "role": "assistant",
                        "content": text,
                        "tool_calls": native_calls,
                    }
                )
                if any(
                    call["function"]["name"] == "InspectionAnswer"
                    for call in native_calls
                ):
                    has_final_answer = True
                    break
            else:  # final answer
                has_final_answer = True
                text = _content_text(
                    render_message_blocks(message.get("content"), sft_dir, images)
                )
                if not text.strip():
                    answer = trajectory.get("answer")
                    text = (
                        json.dumps(answer, ensure_ascii=False)
                        if answer is not None
                        else "[no answer]"
                    )
                messages_out.append({"role": "assistant", "content": text})
        elif role == "tool":
            rendered = render_message_blocks(message.get("content"), sft_dir, images)
            if not rendered:
                rendered = [{"type": "text", "text": "[empty tool result]"}]
            messages_out.append({"role": "tool", "content": rendered})

    # Defensive fallback: if the recorded conversation never produced a final
    # answer turn (e.g. the structured output surfaced as one more tool call),
    # append the validated answer so every training row ends with the reply.
    if not has_final_answer and trajectory.get("answer") is not None:
        messages_out.append(
            {
                "role": "assistant",
                "content": json.dumps(trajectory["answer"], ensure_ascii=False),
            }
        )

    # The input placeholder must be the FIRST <image>; the collator maps
    # <image> occurrences to the images list in order.
    placeholder_count = sum(
        1
        for turn in messages_out
        for block in (
            turn.get("content") if isinstance(turn.get("content"), list) else []
        )
        if isinstance(block, dict) and block.get("type") == "image"
    )
    if placeholder_count != len(images):
        print(
            f"  drop [placeholder mismatch {placeholder_count} != {len(images)}]: "
            f"{trajectory.get('sample_id', '?')}",
            flush=True,
        )
        return None
    return {
        "messages": messages_out,
        "images": images,
        "meta": {
            "sample_id": trajectory.get("sample_id"),
            "category": trajectory.get("category"),
            "label": trajectory.get("label"),
            "defect_type": trajectory.get("defect_type"),
            "bucket": trajectory.get("bucket"),
            "teacher_model": trajectory.get("teacher_model"),
            "schema_valid": schema_valid,
            "label_match": label_match,
            "valid": usable,
        },
    }


def _trajectory_quality(trajectory: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Apply the current quality gate, including to older trajectory files."""
    answer = trajectory.get("answer")
    schema_valid = bool(
        trajectory.get("schema_valid", trajectory.get("valid", answer is not None))
    )
    predicted = answer.get("is_anomaly") if isinstance(answer, dict) else None
    label = trajectory.get("label")
    inferred_match = (
        isinstance(predicted, bool)
        and isinstance(label, int)
        and predicted == (label != 0)
    )
    label_match = bool(trajectory.get("label_match", inferred_match))
    return schema_valid, label_match, schema_valid and label_match


_system_prompt_cache: str | None = None


def _live_system_prompt() -> str:
    """Prefer the real Utils system prompt when the agent env is importable."""
    global _system_prompt_cache
    if _system_prompt_cache is not None:
        return _system_prompt_cache
    try:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from Utils.Langchain_Agent import SYSTEM_PROMPT  # noqa: PLC0415

        _system_prompt_cache = SYSTEM_PROMPT
        if SYSTEM_PROMPT != SYSTEM_PROMPT_LITERAL:
            print(
                "warning: Utils.SYSTEM_PROMPT differs from the bundled literal; "
                "using the live value",
                flush=True,
            )
    except Exception:  # noqa: BLE001 - prepare-only environments may lack deps
        _system_prompt_cache = SYSTEM_PROMPT_LITERAL
    return _system_prompt_cache


def prepare_dataset(
    sft_dir: Path,
    output_path: Path,
    trajectories_subdir: str = DEFAULT_TRAJECTORIES_SUBDIR,
) -> list[dict[str, Any]]:
    """Convert all trajectories into prepared sharegpt JSONL rows."""
    trajectories = list_trajectories(sft_dir, trajectories_subdir)
    print(f"trajectories found: {len(trajectories)}", flush=True)
    rows: list[dict[str, Any]] = []
    dropped = 0
    for trajectory in trajectories:
        row = trajectory_to_sharegpt(trajectory, sft_dir)
        if row is None:
            dropped += 1
            continue
        rows.append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    valid = sum(1 for t in trajectories if _trajectory_quality(t)[2])
    print(
        f"prepared rows: {len(rows)}  dropped: {dropped} "
        f"(total={len(trajectories)}, valid={valid})",
        flush=True,
    )
    return rows


def stratified_train_validation_split(
    rows: list[dict[str, Any]], validation_fraction: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically hold out approximately the same share of each bucket."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("sft.validation_fraction must be in (0, 1)")
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        meta = row.get("meta") or {}
        bucket = meta.get("bucket") or [meta.get("category"), meta.get("label")]
        buckets[json.dumps(bucket, ensure_ascii=False, sort_keys=True)].append(row)

    train_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    for _, bucket_rows in sorted(buckets.items()):
        ordered = sorted(
            bucket_rows,
            key=lambda row: hashlib.sha256(
                f"{seed}:{row.get('meta', {}).get('sample_id')}".encode("utf-8")
            ).digest(),
        )
        validation_count = (
            0
            if len(ordered) == 1
            else min(
                len(ordered) - 1,
                max(1, round(len(ordered) * validation_fraction)),
            )
        )
        validation_rows.extend(ordered[:validation_count])
        train_rows.extend(ordered[validation_count:])

    if not train_rows or not validation_rows:
        raise ValueError(
            "stratified SFT split produced an empty train or validation set"
        )
    return train_rows, validation_rows


def _publish_stable_adapter(source: Path, destination: Path) -> None:
    """Atomically publish the selected run adapter at a stable path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}-{uuid.uuid4().hex}.tmp"
    backup = destination.parent / f".{destination.name}-{uuid.uuid4().hex}.bak"
    shutil.copytree(source, temporary)
    try:
        if destination.exists():
            destination.replace(backup)
        temporary.replace(destination)
        if backup.exists():
            shutil.rmtree(backup)
    except BaseException:
        if not destination.exists() and backup.exists():
            backup.replace(destination)
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_fingerprint(trajectories_dir: Path) -> str:
    """Identify the exact local trajectory set used by a resumable run."""
    entries = [
        {"name": path.name, "sha256": _file_sha256(path)}
        for path in sorted(trajectories_dir.glob("*.json"))
    ]
    if not entries:
        raise FileNotFoundError(
            f"no trajectory files to fingerprint: {trajectories_dir}"
        )
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _model_fingerprint(model_dir: Path) -> str:
    """Fingerprint the base-model files that define resume compatibility."""
    entries = []
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "preprocessor_config.json",
    ):
        path = model_dir / name
        if path.is_file():
            entries.append({"name": name, "sha256": _file_sha256(path)})
    if not entries:
        raise FileNotFoundError(
            f"no fingerprintable model files under {model_dir}"
        )
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _resume_signature(
    trajectories_dir: Path, model_dir: Path, sft_section: dict[str, Any]
) -> str:
    """Hash all local inputs that must match before restoring training state.

    The payload stays at version 3 so checkpoints created by the existing
    local trainer remain resumable after the remote-only branches are removed.
    """
    relevant_keys = (
        "validation_fraction",
        "learning_rate",
        "embedding_learning_rate",
        "lora_rank",
        "lora_alpha",
        "lora_dropout",
        "load_in_4bit",
        "optimizer",
        "bf16",
        "fp16",
        "image_resize",
        "min_pixels",
        "max_pixels",
        "max_seq_length",
        "seed",
        "warmup_steps",
        "weight_decay",
        "lr_scheduler_type",
        "gradient_checkpointing",
        "activation_offloading",
        "per_device_eval_batch_size",
    )
    per_device = int(sft_section.get("per_device_train_batch_size", 1))
    grad_accum = int(sft_section.get("gradient_accumulation_steps", 2))
    payload = {
        "version": 3,
        "dataset_sha256": _dataset_fingerprint(trajectories_dir),
        "model": model_dir.name,
        "model_fingerprint": _model_fingerprint(model_dir),
        "system_prompt_sha256": _text_sha256(_live_system_prompt()),
        "training": {
            **{key: sft_section.get(key) for key in relevant_keys},
            "effective_train_batch_size": per_device * grad_accum,
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _manifest_signatures(payload: dict[str, Any]) -> set[str]:
    signature = payload.get("signature")
    return {signature} if isinstance(signature, str) else set()


def _checkpoint_global_step(path: Path) -> int | None:
    required = (
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "training_args.bin",
        "adapter_config.json",
    )
    if not all((path / name).is_file() for name in required):
        return None
    if not any(
        (path / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        return None
    try:
        state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
        step = int(state["global_step"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return step if step >= 0 else None


def _find_latest_resume_checkpoint(
    output_root: Path,
    signatures: set[str],
    prefer_epoch_boundary: bool = False,
    steps_per_epoch: int | None = None,
) -> Path | None:
    """Pick the highest-step compatible checkpoint.

    With ``prefer_epoch_boundary`` the candidate set is first restricted to
    checkpoints on an epoch boundary (global step % steps_per_epoch == 0).
    HF Trainer restores the RNG *before* rebuilding the dataloader at epoch
    boundaries, so resuming there keeps the sample order identical to an
    uninterrupted run; a mid-epoch resume instead reshuffles the remainder of
    the current epoch and drops the already-seen micro-batches. The default
    (False) preserves the historical "latest step wins" behavior.
    """
    candidates: list[tuple[int, float, Path]] = []
    for run_dir in output_root.glob("run_*"):
        manifest = run_dir / "resume_signature.json"
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not (_manifest_signatures(payload) & signatures):
            continue
        paths = list(run_dir.glob("checkpoint-*"))
        paths.extend((run_dir / "step_checkpoints").glob("checkpoint-*"))
        for path in paths:
            step = _checkpoint_global_step(path)
            if step is not None:
                candidates.append((step, path.stat().st_mtime, path))
    if not candidates:
        return None
    if prefer_epoch_boundary:
        if not steps_per_epoch or steps_per_epoch < 1:
            raise ValueError(
                "resume_prefer_epoch_boundary requires a positive "
                "steps_per_epoch"
            )
        bounded = [
            candidate
            for candidate in candidates
            if candidate[0] % steps_per_epoch == 0
        ]
        if bounded:
            return max(bounded)[2]
        print(
            "warning: no epoch-boundary checkpoint found; falling back to "
            "the latest step checkpoint",
            flush=True,
        )
    return max(candidates)[2]


def _prune_step_checkpoints(
    output_root: Path, signatures: set[str], keep: int
) -> None:
    """Keep the newest step checkpoints globally across resumed run folders."""
    candidates: list[tuple[int, float, Path]] = []
    for run_dir in output_root.glob("run_*"):
        manifest = run_dir / "resume_signature.json"
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not (_manifest_signatures(payload) & signatures):
            continue
        for path in (run_dir / "step_checkpoints").glob("checkpoint-*"):
            step = _checkpoint_global_step(path)
            if step is not None:
                candidates.append((step, path.stat().st_mtime, path))
    for _, _, path in sorted(candidates, reverse=True)[keep:]:
        shutil.rmtree(path)


def make_step_checkpoint_callback(
    callback_class: type,
    interval: int,
    keep: int,
    run_dir: Path,
    signatures: set[str],
) -> Any:
    """Save full resumable checkpoints independently of epoch evaluation."""
    if interval < 1 or keep < 1:
        raise ValueError("step checkpoint interval/retention must be positive")

    class StepCheckpointCallback(callback_class):
        trainer: Any = None

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any):
            if state.global_step <= 0 or state.global_step % interval:
                return control
            if self.trainer is None:
                raise RuntimeError("step checkpoint callback is not bound to Trainer")
            step_root = run_dir / "step_checkpoints"
            step_root.mkdir(parents=True, exist_ok=True)
            original_output = args.output_dir
            original_limit = args.save_total_limit
            try:
                args.output_dir = str(step_root)
                args.save_total_limit = keep
                self.trainer._save_checkpoint(
                    kwargs.get("model", self.trainer.model), trial=None
                )
            finally:
                args.output_dir = original_output
                args.save_total_limit = original_limit
            _prune_step_checkpoints(run_dir.parent, signatures, keep)
            print(
                f"saved resumable step checkpoint at global step {state.global_step}",
                flush=True,
            )
            return control

    return StepCheckpointCallback()


# ---------------------------------------------------------------------------
# Unsloth training (needs the agent-rl environment + GPU)
# ---------------------------------------------------------------------------


def _unsloth_symbols():
    sys.path.insert(0, str(PROJECT_ROOT))
    from unsloth import FastVisionModel  # noqa: PLC0415

    try:
        from unsloth import is_bf16_supported  # noqa: PLC0415
    except ImportError:  # some unsloth builds export the bfloat16 alias only
        from unsloth import is_bfloat16_supported as is_bf16_supported  # noqa: PLC0415
    from transformers import EarlyStoppingCallback, TrainerCallback  # noqa: PLC0415
    from unsloth.trainer import (  # noqa: PLC0415
        UnslothTrainer,
        UnslothTrainingArguments,
        UnslothVisionDataCollator,
    )

    return {
        "FastVisionModel": FastVisionModel,
        "is_bf16_supported": is_bf16_supported,
        "UnslothTrainer": UnslothTrainer,
        "UnslothTrainingArguments": UnslothTrainingArguments,
        "UnslothVisionDataCollator": UnslothVisionDataCollator,
        "EarlyStoppingCallback": EarlyStoppingCallback,
        "TrainerCallback": TrainerCallback,
    }


def train_sft(
    prepared_path: Path,
    sft_config: dict[str, Any],
    output_dir: Path,
    model_dir: Path,
) -> int:
    # Standalone SFT does not share ART's vLLM MemPool, so expandable segments
    # are safe here and reduce fragmentation from variable-size vision batches.
    os.environ.setdefault(
        "PYTORCH_ALLOC_CONF",
        "expandable_segments:True,garbage_collection_threshold:0.8",
    )
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    symbols = _unsloth_symbols()
    FastVisionModel = symbols["FastVisionModel"]
    from datasets import Dataset  # noqa: PLC0415

    sft_section = sft_config.get("sft") or {}
    rows = [
        json.loads(line)
        for line in prepared_path.read_text(encoding="utf-8").splitlines()
    ]
    if not rows:
        raise SystemExit("prepared dataset is empty; no usable trajectories found")
    seed = int(sft_section.get("seed", 3407))
    validation_fraction = float(sft_section.get("validation_fraction", 0.10))
    train_rows, validation_rows = stratified_train_validation_split(
        rows, validation_fraction, seed
    )

    # Arrow cannot represent the heterogeneous nested union in native VLM
    # messages (string/list content plus different tool argument schemas).
    # Keep it as JSON in the table and restore it inside the collator.  Images
    # remain embedded as paths in message content, where process_vision_info
    # opens them correctly.
    def make_dataset(selected_rows: list[dict[str, Any]]):
        return Dataset.from_dict(
            {
                "messages_json": [
                    json.dumps(
                        _messages_with_pixel_limits(
                            row["messages"],
                            int(sft_section.get("min_pixels", 4096)),
                            int(sft_section.get("max_pixels", 786432)),
                        ),
                        ensure_ascii=False,
                    )
                    for row in selected_rows
                ]
            }
        )

    dataset = make_dataset(train_rows)
    eval_dataset = make_dataset(validation_rows)
    print(
        f"stratified split: train={len(train_rows)} validation={len(validation_rows)} "
        f"({validation_fraction:.1%} target)",
        flush=True,
    )

    max_seq_length = int(sft_section.get("max_seq_length", 8192))
    load_in_4bit = bool(sft_section.get("load_in_4bit", True))
    lora_rank = int(sft_section.get("lora_rank", 8))
    lora_alpha = int(sft_section.get("lora_alpha", 16))
    lora_dropout = float(sft_section.get("lora_dropout", 0.0))
    learning_rate = float(sft_section.get("learning_rate", 5e-6))
    embedding_learning_rate = sft_section.get("embedding_learning_rate")

    print(f"loading base model: {model_dir} (4bit={load_in_4bit})", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        str(model_dir),
        load_in_4bit=load_in_4bit,
        max_seq_length=max_seq_length,
        device_map=str(sft_section.get("device_map", "sequential")),
        local_files_only=True,
    )
    model = FastVisionModel.get_peft_model(
        model,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=seed,
        finetune_vision_layers=False,  # keep the vision tower frozen (RL parity)
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
    )
    FastVisionModel.for_training(model)
    model.config.use_cache = False

    output_dir.mkdir(parents=True, exist_ok=True)

    auto_resume = bool(sft_section.get("auto_resume", True))
    checkpoint_steps = int(sft_section.get("checkpoint_steps", 100))
    step_checkpoint_keep = int(sft_section.get("step_checkpoint_keep", 2))
    per_device_batch = int(sft_section.get("per_device_train_batch_size", 1))
    grad_accum = int(sft_section.get("gradient_accumulation_steps", 2))
    weight_decay = float(sft_section.get("weight_decay", 0.01))
    lr_scheduler_type = str(sft_section.get("lr_scheduler_type", "cosine"))
    trajectories_dir = (
        prepared_path.parent.parent
        / str(
            sft_section.get("trajectories_subdir") or DEFAULT_TRAJECTORIES_SUBDIR
        )
    )
    signature = _resume_signature(trajectories_dir, model_dir, sft_section)
    signatures = {signature}
    steps_per_epoch = math.ceil(
        len(train_rows) / max(1, per_device_batch * grad_accum)
    )
    resume_checkpoint = (
        _find_latest_resume_checkpoint(
            output_dir.parent,
            signatures,
            prefer_epoch_boundary=bool(
                sft_section.get("resume_prefer_epoch_boundary", False)
            ),
            steps_per_epoch=steps_per_epoch,
        )
        if auto_resume
        else None
    )
    (output_dir / "resume_signature.json").write_text(
        json.dumps(
            {
                "signature": signature,
                "prepared_dataset": str(prepared_path),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    if resume_checkpoint is not None:
        print(f"resuming complete checkpoint: {resume_checkpoint}", flush=True)
    elif auto_resume:
        print("no compatible complete checkpoint found; starting fresh", flush=True)

    epochs = float(sft_section.get("epochs", 20))
    eval_batch = int(sft_section.get("per_device_eval_batch_size", 1))
    warmup_steps = int(sft_section.get("warmup_steps", 10))
    logging_steps = int(sft_section.get("logging_steps", 5))
    early_stopping_patience = int(sft_section.get("early_stopping_patience", 3))
    if early_stopping_patience < 1:
        raise ValueError("sft.early_stopping_patience must be positive")

    use_bf16 = bool(sft_section.get("bf16", symbols["is_bf16_supported"]()))
    use_fp16 = bool(sft_section.get("fp16", not use_bf16))
    if use_bf16 == use_fp16:
        raise ValueError("exactly one of sft.bf16/sft.fp16 must be true")
    gradient_checkpointing = bool(sft_section.get("gradient_checkpointing", True))
    training_kwargs = dict(
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=eval_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        lr_scheduler_type=lr_scheduler_type,
        optim=str(sft_section.get("optimizer", "paged_adamw_8bit")),
        weight_decay=weight_decay,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        activation_offloading=bool(
            # In this Unsloth/PyTorch combination saved-tensor hooks from TRL
            # activation offload are incompatible with Unsloth's chunked fused
            # CE (torch.func.grad_and_value). Keep fused CE, which avoids the
            # much larger full-vocabulary logits allocation.
            sft_section.get("activation_offloading", False)
        ),
        torch_empty_cache_steps=int(sft_section.get("torch_empty_cache_steps", 1)),
        logging_steps=logging_steps,
        save_total_limit=2,
        save_strategy="epoch",
        eval_strategy="epoch",
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=seed,
        output_dir=str(output_dir),
        remove_unused_columns=False,
        # Our response-only wrapper intentionally hides the concrete
        # UnslothVisionDataCollator type, so Unsloth cannot auto-enable this
        # VLM setting through isinstance(). It belongs to SFTConfig/Training
        # Arguments in current TRL, not to the Trainer constructor.
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=max_seq_length,
    )
    if embedding_learning_rate is not None:
        training_kwargs["embedding_learning_rate"] = float(embedding_learning_rate)
    training_kwargs["num_train_epochs"] = epochs
    args = symbols["UnslothTrainingArguments"](**training_kwargs)
    image_resize = sft_section.get("image_resize", "max")
    if isinstance(image_resize, str) and image_resize.isdigit():
        image_resize = int(image_resize)
    collator = make_assistant_only_vision_collator(
        symbols["UnslothVisionDataCollator"],
        model,
        tokenizer,
        max_seq_length=max_seq_length,
        formatting_func=lambda example: {
            "messages": json.loads(example["messages_json"])
        },
        train_on_responses_only=False,
        # ``max`` means no extra Unsloth edge resize. Qwen's smart resize uses
        # the per-image min/max pixel limits attached above, matching RL.
        resize=image_resize,
    )
    step_checkpoint_callback = make_step_checkpoint_callback(
        symbols["TrainerCallback"],
        checkpoint_steps,
        step_checkpoint_keep,
        output_dir,
        signatures,
    )
    trainer = symbols["UnslothTrainer"](
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        max_seq_length=max_seq_length,
        data_collator=collator,
        args=args,
        callbacks=[
            symbols["EarlyStoppingCallback"](
                early_stopping_patience=early_stopping_patience
            ),
            step_checkpoint_callback,
        ],
    )
    step_checkpoint_callback.trainer = trainer
    result = trainer.train(
        resume_from_checkpoint=(
            str(resume_checkpoint) if resume_checkpoint is not None else None
        )
    )

    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    stable_reference = sft_section.get("stable_adapter_dir")
    if stable_reference:
        stable_adapter_dir = Path(str(stable_reference))
        if not stable_adapter_dir.is_absolute():
            stable_adapter_dir = PROJECT_ROOT / stable_adapter_dir
    else:
        stable_adapter_dir = output_dir.parent / "best_adapter"
    _publish_stable_adapter(adapter_dir, stable_adapter_dir)
    eval_history = [
        entry for entry in trainer.state.log_history if "eval_loss" in entry
    ]
    best_evaluation = (
        min(eval_history, key=lambda entry: float(entry["eval_loss"]))
        if eval_history
        else {}
    )
    completed_epochs = trainer.state.epoch
    if completed_epochs is None:
        completed_epochs = result.metrics.get("epoch")
    summary = {
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": len(rows),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "max_epochs": epochs,
        "epochs_completed": completed_epochs,
        "stopped_early": (
            completed_epochs is not None and float(completed_epochs) < epochs
        ),
        "early_stopping_patience": early_stopping_patience,
        "resumed_from_checkpoint": (
            str(resume_checkpoint) if resume_checkpoint is not None else None
        ),
        "step_checkpoint_interval": checkpoint_steps,
        "step_checkpoint_keep": step_checkpoint_keep,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "best_epoch": best_evaluation.get("epoch"),
        "best_global_step": best_evaluation.get("step"),
        "train_metrics": {k: v for k, v in result.metrics.items()},
        "adapter_dir": str(adapter_dir),
        "stable_adapter_dir": str(stable_adapter_dir),
        "next_step": "use this adapter as the GRPO starting point in "
        f"{TRAIN_DIR.relative_to(PROJECT_ROOT).as_posix()}/LangChain_Agent_RL.py",
    }
    (output_dir / "train_log.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    return 0


def _sft_already_completed(
    output_dir: Path, sft_section: dict[str, Any]
) -> Path | None:
    """Return the newest finished run when SFT already completed.

    A run is "completed" when a complete stable adapter exists (best_adapter
    or the configured ``stable_adapter_dir``) AND at least one
    ``run_*/train_log.json`` is present. Re-running SFT_agent.py after
    completion would silently resume and re-train from that point with a fresh
    early-stopping window, so the CLI
    refuses unless the user passes ``--allow-rerun``.
    """
    stable_reference = sft_section.get("stable_adapter_dir")
    if stable_reference:
        adapter_dir = Path(str(stable_reference))
        if not adapter_dir.is_absolute():
            adapter_dir = PROJECT_ROOT / adapter_dir
    else:
        adapter_dir = output_dir / "best_adapter"
    if not adapter_dir.is_dir():
        return None
    for name, alternatives in (
        ("adapter_config.json", ()),
        ("adapter_model.safetensors", ("adapter_model.bin",)),
    ):
        if not (adapter_dir / name).is_file() and not any(
            (adapter_dir / alt).is_file() for alt in alternatives
        ):
            return None
    with_logs = [
        run_dir
        for run_dir in sorted(output_dir.glob("run_*"))
        if (run_dir / "train_log.json").is_file()
    ]
    if not with_logs:
        return None
    return max(with_logs, key=lambda run_dir: run_dir.stat().st_mtime)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SFT warm start on teacher trajectories (Unsloth LoRA).",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--trajectories-dir",
        default=None,
        help="Train/sft_data (or an alternative sft_data dir)",
    )
    parser.add_argument(
        "--source-subdir",
        default=None,
        help="trajectory folder under sft_data (default: trajectories_sup)",
    )
    parser.add_argument(
        "--model-dir", default=None, help="override the base model directory"
    )
    parser.add_argument(
        "--output", default=None, help="override the training output directory"
    )
    parser.add_argument(
        "--allow-rerun",
        action="store_true",
        help="continue training on top of an already-completed SFT run "
        "(default: refuse, because auto-resume would silently re-train)",
    )
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    collection = config.get("data_collection") or {}
    sft_section = config.get("sft") or {}
    trajectories_subdir = str(
        args.source_subdir
        or sft_section.get("trajectories_subdir")
        or DEFAULT_TRAJECTORIES_SUBDIR
    )
    sft_dir = Path(
        args.trajectories_dir or collection.get("sft_data_dir") or DEFAULT_SFT_DATA_DIR
    )
    if not sft_dir.is_absolute():
        sft_dir = PROJECT_ROOT / sft_dir
    prepared_path = sft_dir / "prepared" / "sft_dataset.jsonl"
    model_dir = Path(
        args.model_dir or sft_section.get("model_dir") or DEFAULT_MODEL_DIR
    )
    if not model_dir.is_absolute():
        model_dir = PROJECT_ROOT / model_dir
    output_dir = Path(
        args.output or sft_section.get("output_dir") or DEFAULT_OUTPUT_DIR
    )
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    completed_run = _sft_already_completed(output_dir, sft_section)
    if completed_run is not None and not args.allow_rerun:
        print(
            f"SFT already completed in {completed_run.name} (stable adapter "
            "exists). Re-running would resume and re-train from that point "
            "with a fresh early-stopping window, duplicating compute.\n"
            "If you really want to continue SFT on top of the completed run, "
            "pass --allow-rerun.",
            file=sys.stderr,
            flush=True,
        )
        return 2
    if completed_run is not None:
        print(
            f"--allow-rerun: continuing SFT on top of completed run "
            f"{completed_run.name}",
            flush=True,
        )

    # Always rebuild before training so resumed collection cannot leave a stale
    # canonical dataset that silently omits newly collected episodes.
    prepare_dataset(
        sft_dir,
        prepared_path,
        trajectories_subdir,
    )

    run_output_dir = output_dir / time.strftime("run_%Y%m%d_%H%M%S")
    return train_sft(prepared_path, config, run_output_dir, model_dir)


if __name__ == "__main__":
    raise SystemExit(main())
