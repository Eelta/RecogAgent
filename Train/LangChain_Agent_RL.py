#!/usr/bin/env python3
"""Two-stage Agent-RL for Qwen3-VL-8B-Instruct.

This file replaces both
``VLLM/start_qwen3_vllm.py`` and ``Tools/L_Agent.py``:

* ART ``LocalBackend`` owns the vLLM lifecycle; no second Docker/server process
  is started.
* vLLM keeps the non-FP8 Qwen3-VL base model resident and serves ART's latest
  step-qualified LoRA adapter.
* LangChain/LangGraph performs the same multimodal three-tool agent rollout.
* ART captures every model turn as a trajectory and Unsloth updates only LoRA.
* after a GRPO step ART saves the adapter and hot-loads it with vLLM's
  ``load_inplace=true`` path before the next rollout.
* Stage 1 maximizes classification, calibrated confidence, localization and
  defect-type quality, with auxiliary rewards gated when classification fails.
* Stage 2 charges each tool call and uses a fixed classification-error penalty.
  Full validations select lower-cost models above the accuracy floor. Changing
  only the validation schedule preserves the current training checkpoint.
* ``train.stage=\"auto\"`` resumes whichever stage is incomplete and crosses
  the Stage-1 -> Stage-2 boundary without a JSON edit.

Important environment constraint
--------------------------------
ART LocalBackend imports ART, Unsloth, torch and LangGraph from one training
interpreter.  It cannot combine packages by importing half from
``~/myenv`` and half from ``~/.venv-unsloth``.  Run this script
from a unified RL environment. ART installs its version-locked managed vLLM
child runtime separately on first use. ``preflight`` prints missing/incompatible
training packages without importing CUDA libraries.

IDE usage
---------
Edit ``Train/train.json`` and run this file without command-line arguments.
Set ``run.command`` to ``preflight``, ``rollout`` or ``train``. No CUDA work is
performed by ``preflight``; ``rollout`` and ``train`` require a CUDA runtime.
The JSON file is the only RL-training parameter source; agent-flow settings
(tool budgets, tcrop_a image window, decoding parameters) are read from the
merged ``Utils/config.json``. Its ``trainer`` section is passed to ART as a
plain mapping; no CLI or ``TrainerArgs(...)`` construction is used.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import importlib.metadata
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import uuid
import warnings
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from statistics import fmean
from typing import Any, TypeAlias

SCRIPT_PATH = Path(__file__).resolve()
TRAIN_DIR = SCRIPT_PATH.parent
PROJECT_ROOT = TRAIN_DIR.parent
# Load the sibling before exposing tool directories: TipsV2-ZALD contains a
# Train.py that shadows the Train namespace when this file is run directly.
if __package__:
    from . import rl_backend as stage2_backend
else:
    if str(TRAIN_DIR) not in sys.path:
        sys.path.insert(0, str(TRAIN_DIR))
    import rl_backend as stage2_backend

TOOLS_DIR = PROJECT_ROOT / "Tools"
TCROP_DIR = TOOLS_DIR / "Tcrop"
TIPS_DIR = TCROP_DIR / "TipsV2-ZALD"
TPRIOR_DIR = TOOLS_DIR / "Tprior"
for _path in (PROJECT_ROOT, TOOLS_DIR, TCROP_DIR, TIPS_DIR, TPRIOR_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Agent-flow settings (tool budgets, tcrop_a image window, decoding
# parameters) now live in the merged Utils/config.json, not in train.json.
from Utils.config import agent_settings, tool_settings

DEFAULT_MODEL_DIR = PROJECT_ROOT / "hugging_face_cache" / "Qwen3-VL-8B-Instruct"
DEFAULT_SFT_ADAPTER_DIR = TRAIN_DIR / "sft_output" / "best_adapter"
DEFAULT_TRAIN_JSON = PROJECT_ROOT / "industrial_jsons" / "train_pool.json"
DEFAULT_VAL_JSON = PROJECT_ROOT / "industrial_jsons" / "val_pool.json"
DEFAULT_ART_PATH = PROJECT_ROOT / "Train" / ".art"
ADAPTER_EXPORT_ROOT = PROJECT_ROOT / "exported_adapters" / "local"
DEFAULT_TRAIN_CONFIG = TRAIN_DIR / "train.json"
PROCESS_RESTART_ENV = "RECOGAGENT_TRAIN_PROCESS_RESTART"
ART_PROJECT = "recogagent-qwen3-vl"
ART_MODEL_NAME = "qwen3-vl-8b-agent-grpo"
DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# This bridge is intentionally tied to the inspected ART API.  Later ART
# versions should be audited before removing or widening this window.
MIN_ART_VERSION = "0.5.18"
MAX_ART_VERSION_EXCLUSIVE = "0.5.19"

MAX_TOOL_CALLS = 5
MAX_TCROP_EX_CALLS = 1
# Legacy fallback constants; the authoritative values live in Utils/config.json
# (agent.max_tcrop_ex_images, agent.timeout).
MAX_TCROP_EX_IMAGES = 3
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_SEQUENCE_LENGTH = 8192
DEFAULT_LOGPROB_CHUNK_SIZE = 8
ROLLOUT_INFRASTRUCTURE_MAX_RETRIES = 4
ROLLOUT_INFRASTRUCTURE_RETRY_BASE_SECONDS = 1.0
ROLLOUT_INFRASTRUCTURE_MAX_PROCESS_RESTARTS = 2
TRAINING_RUNTIME_MAX_PROCESS_RESTARTS = 2
STAGE1_SUMMARY_FILE = "stage1_summary.json"
STAGE1_STATE_FILE = "stage1_state.json"
STAGE2_STATE_FILE = "stage2_state.json"
STAGE2_STATE_VERSION = 12
STAGE2_VALIDATION_FRACTIONS = tuple(index / 10 for index in range(1, 11))
PARETO_HISTORY_FILE = "pareto_history.jsonl"
PARETO_FRONTIER_FILE = "pareto_frontier.json"
LAST_TRAINING_PACK_FILE = "last_training_pack.json"
SCALAR_METRICS_FILE = "training_metrics.jsonl"
OPTIMIZER_STATE_FILE = "optimizer.pt"
SCHEDULER_STATE_FILE = "scheduler.pt"

KNOWN_PYTHONS = (
    Path.home() / "myenv/bin/python",
    Path.home() / ".venv-unsloth/bin/python",
)
REQUIRED_PACKAGES = (
    "openpipe-art",
    "unsloth",
    "langchain",
    "langgraph",
    "langchain-openai",
    "torch",
    "transformers",
    "trl",
    "peft",
)

RewardResult: TypeAlias = (
    float | tuple[float, Mapping[str, float | int | bool]] | Mapping[str, Any]
)
RewardFunction: TypeAlias = Callable[
    [dict[str, Any], dict[str, Any] | None, dict[str, float | int | bool]],
    RewardResult,
]


_ACTIVE_TRAIN_CONFIG: dict[str, Any] = {}


def _stage2_setting(name: str, default: Any) -> Any:
    return (_ACTIVE_TRAIN_CONFIG.get("stage2") or {}).get(name, default)


def _validate_stage2_settings(config: Mapping[str, Any]) -> None:
    stage2 = config.get("stage2") or {}
    accuracy = float(stage2.get("min_accuracy", 0.75))
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise SystemExit("stage2.min_accuracy must be finite and within [0, 1]")
    if int(stage2.get("groups_per_step", 8)) < 1:
        raise SystemExit("stage2.groups_per_step must be positive")
    penalty = float(stage2.get("error_penalty", 5.0))
    if not math.isfinite(penalty) or penalty <= 0:
        raise SystemExit("stage2.error_penalty must be finite and positive")
    if stage2.get("scale_rewards", False) is not False:
        raise SystemExit("stage2.scale_rewards must be false to preserve raw reward differences")
    coefficient = float(stage2.get("kl_coefficient", 0.02))
    if not math.isfinite(coefficient) or coefficient < 0:
        raise SystemExit("stage2.kl_coefficient must be finite and nonnegative")


@dataclass(frozen=True)
class InspectionSample:
    """One labelled image and the metadata needed by the Part-2 reward."""

    image_path: str
    category: str
    label: int | None = None
    defect_type: tuple[str, ...] = ()
    bbox: tuple[dict[str, float], ...] = ()
    dataset: str | None = None
    group_id: str | None = None
    sample_id: str | None = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], index: int) -> InspectionSample:
        image_path = str(payload.get("image_path") or "")
        if not image_path:
            raise ValueError(f"sample {index} has no image_path")
        raw_defect_type = payload.get("defect_type") or []
        if isinstance(raw_defect_type, str):
            raw_defect_type = [raw_defect_type]
        raw_bbox = payload.get("bbox") or []
        return cls(
            image_path=image_path,
            category=str(payload.get("category") or "unknown"),
            label=(int(payload["label"]) if payload.get("label") is not None else None),
            defect_type=tuple(str(value) for value in raw_defect_type),
            bbox=tuple(dict(value) for value in raw_bbox),
            dataset=(str(payload["dataset"]) if payload.get("dataset") else None),
            group_id=(str(payload["group_id"]) if payload.get("group_id") else None),
            sample_id=str(
                payload.get("sample_id")
                or "sample-"
                + hashlib.sha256(image_path.encode("utf-8")).hexdigest()[:16]
            ),
        )

    def reward_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["defect_type"] = list(self.defect_type)
        payload["bbox"] = list(self.bbox)
        return payload


@dataclass(frozen=True)
class RuntimeConfig:
    model_dir: Path
    sft_adapter_dir: Path
    art_path: Path
    port: int
    timeout: float
    max_sequence_length: int
    packed_sequence_length: int | None
    adaptive_packing_alignment: int
    max_safe_packed_sequence_length: int | None
    cold_restart_vllm_vision_patch_threshold: int | None
    checkpoint_keep_last: int
    gpu_memory_utilization: float
    max_num_seqs: int
    lora_rank: int
    lora_alpha: int
    learning_rate: float
    logprob_chunk_size: int
    tool_call_limit: int
    tcrop_ex_call_limit: int
    max_tcrop_ex_images: int
    recent_tcrop_a_images: int
    load_in_4bit: bool
    load_in_8bit: bool
    load_in_16bit: bool
    lora_dropout: float
    lora_target_modules: tuple[str, ...]
    lora_random_state: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    num_generations: int
    generation_batch_size: int
    gradient_checkpointing: bool
    optimizer: str
    max_grad_norm: float
    bf16: bool
    fp16: bool
    vllm_quantization: str | None
    vllm_load_format: str
    kv_cache_dtype: str
    compute_dtype: str
    enforce_eager: bool
    enable_sleep_mode: bool
    enable_prefix_caching: bool
    min_pixels: int
    max_pixels: int
    rollout_temperature: float
    validation_temperature: float
    top_p: float
    top_k: int
    presence_penalty: float
    max_completion_tokens: int
    rollout_concurrency: int
    validation_max_attempts: int
    validation_max_invalid_rollout_rate: float
    importance_sampling_level: str
    ppo_epsilon: float
    ppo_epsilon_high: float
    scale_rewards: bool


class RemoteToolInfrastructureError(RuntimeError):
    """A rollout touched a remote tool while its host was unavailable."""


class TrainingRuntimeError(RuntimeError):
    """The managed inference runtime timed out before a training update."""


class _TrainingProcessRestart(Exception):
    """Unwind backend/event-loop cleanup before replacing the CUDA process."""

    def __init__(self, reason: str, remaining_batches: int | None):
        super().__init__(reason)
        self.remaining_batches = remaining_batches


def _restart_training_process(config_path: Path, remaining_batches: int | None) -> None:
    """Resume durable state in a fresh interpreter, without resetting run caps."""
    if remaining_batches is not None and remaining_batches < 1:
        raise ValueError("cannot restart with an exhausted training batch budget")
    environment = os.environ.copy()
    environment[PROCESS_RESTART_ENV] = json.dumps(
        {
            "config_path": str(config_path.resolve()),
            "remaining_batches": remaining_batches,
        }
    )
    sys.stdout.flush()
    sys.stderr.flush()
    # Do not resolve the executable symlink: that would drop the RL virtualenv.
    # exec releases the old CUDA context and pinned-host allocations completely.
    os.execve(sys.executable, [sys.executable, str(SCRIPT_PATH)], environment)


@dataclass(frozen=True)
class PerformanceRewardConfig:
    """Bounded Stage-1 reward weights; the correct-path weights sum to one."""

    classification_weight: float = 0.65
    calibration_weight: float = 0.15
    localization_weight: float = 0.18
    defect_type_weight: float = 0.02
    wrong_class_aux_gate: float = 0.10
    invalid_reward: float = -1.0

    def validate(self) -> None:
        weights = (
            self.classification_weight,
            self.calibration_weight,
            self.localization_weight,
            self.defect_type_weight,
        )
        if any(weight < 0 for weight in weights):
            raise ValueError("performance reward weights must be non-negative")
        if abs(sum(weights) - 1.0) > 1e-8:
            raise ValueError("performance reward weights must sum to 1")
        if not 0.0 <= self.wrong_class_aux_gate <= 1.0:
            raise ValueError("wrong_class_aux_gate must be in [0, 1]")
        if not -1.0 <= self.invalid_reward <= 0.0:
            raise ValueError("invalid_reward must be in [-1, 0]")


@dataclass(frozen=True)
class Stage1StabilityConfig:
    """Validation cadence and noise-resistant Stage-1 rollback policy."""

    validate_every_batches: int = 250
    degradation_patience: int = 3
    ewma_alpha: float = 0.5
    accuracy_drop_tolerance: float = 0.005
    reward_drop_tolerance: float = 0.01
    learning_rate_decay: float = 0.5
    min_learning_rate: float = 5e-7

    def validate(self) -> None:
        if self.validate_every_batches < 1:
            raise ValueError("validate_every_batches must be positive")
        if self.degradation_patience < 2:
            raise ValueError("degradation_patience must be at least 2")
        if not 0.0 < self.ewma_alpha <= 1.0:
            raise ValueError("ewma_alpha must be within (0, 1]")
        if not 0.0 <= self.accuracy_drop_tolerance <= 1.0:
            raise ValueError("accuracy_drop_tolerance must be within [0, 1]")
        if not 0.0 <= self.reward_drop_tolerance <= 2.0:
            raise ValueError("reward_drop_tolerance must be within [0, 2]")
        if not 0.0 < self.learning_rate_decay < 1.0:
            raise ValueError("learning_rate_decay must be within (0, 1)")
        if self.min_learning_rate <= 0:
            raise ValueError("min_learning_rate must be positive")


@dataclass(frozen=True)
class Stage2TrainingConfig:
    """Tool-cost optimization with a fixed error penalty and full checks."""

    learning_rate: float = 5e-7
    error_penalty: float = 5.0
    validation_fractions: tuple[float, ...] = STAGE2_VALIDATION_FRACTIONS

    def validate(self) -> None:
        for name in ("learning_rate", "error_penalty"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Stage-2 {name} must be finite and positive")
        fractions = self.validation_fractions
        if not fractions or any(not math.isfinite(v) or not 0 < v <= 1 for v in fractions):
            raise ValueError("Stage-2 validation_fractions must be finite and within (0, 1]")
        if any(right <= left for left, right in zip(fractions, fractions[1:])) or fractions[-1] != 1.0:
            raise ValueError("Stage-2 validation_fractions must increase and end at 1.0")

    def validation_markers(self, total_samples: int) -> tuple[int, ...]:
        if total_samples < 1:
            raise ValueError("Stage-2 total_samples must be positive")
        return tuple(sorted({math.ceil(total_samples * value) for value in self.validation_fractions}))


def _stage2_policy_allows_schedule_change(saved: Any, expected: Mapping[str, Any]) -> bool:
    """Only validation fractions may differ; all training/reference settings match."""
    def training_policy(policy: Any) -> dict[str, Any] | None:
        if not isinstance(policy, Mapping) or not isinstance(policy.get("training_config"), Mapping):
            return None
        result = dict(policy)
        training_config = dict(result["training_config"])
        training_config.pop("validation_fractions", None)
        result["training_config"] = training_config
        return result

    saved_training = training_policy(saved)
    return saved_training is not None and saved_training == training_policy(expected)


def _migrate_stage2_validation_schedule(
    state: dict[str, Any], expected_policy: Mapping[str, Any], *, total_samples: int,
) -> bool:
    """Change future checks after batch reconciliation; never rewind data or weights."""
    previous_policy = state.get("policy_config")
    if previous_policy == expected_policy:
        return False
    if not _stage2_policy_allows_schedule_change(previous_policy, expected_policy):
        raise SystemExit("Stage-2 policy settings differ beyond the validation schedule")
    if state.get("pending") is not None:
        raise RuntimeError("Reconcile the pending Stage-2 batch before changing validation schedule")
    config = Stage2TrainingConfig(**expected_policy["training_config"])
    config.validate()
    markers = config.validation_markers(total_samples)
    cursor = int(state["sample_cursor"])
    if not 0 <= cursor <= total_samples:
        raise RuntimeError("Stage-2 cursor is outside the dataset")
    pending_validation = state.get("validation_pending")
    if pending_validation is not None and (
        not isinstance(pending_validation, dict)
        or int(pending_validation["sample_cursor"]) != cursor
        or int(pending_validation["checkpoint_step"]) != int(state["last_checkpoint_step"])
    ):
        raise RuntimeError("Pending Stage-2 validation does not match the committed checkpoint")
    next_index = sum(marker <= cursor for marker in markers)
    # A pending validation remains mandatory even if its old fraction is no
    # longer scheduled. Its completion advances by cursor, not by the old index.
    history = list(state.get("validation_schedule_history", []))
    history.append({
        "changed_at": datetime.now(UTC).isoformat(),
        "sample_cursor": cursor,
        "from_fractions": list(previous_policy["training_config"]["validation_fractions"]),
        "to_fractions": list(config.validation_fractions),
        "next_validation_cursor": markers[next_index] if next_index < len(markers) else None,
    })
    state.update({
        "policy_config": json.loads(json.dumps(expected_policy)),
        "next_validation_index": next_index,
        "validation_schedule_history": history,
    })
    return True


def _stage2_safe_candidate_is_better(
    candidate: Mapping[str, Any],
    incumbent: Mapping[str, Any],
    *,
    baseline: Mapping[str, Any] | None = None,
    min_accuracy: float = 0.75,
) -> bool:
    """Minimize tool calls above an absolute full-validation accuracy floor."""
    baseline = incumbent if baseline is None else baseline
    required = (
        "sample_count",
        "classification_accuracy",
        "mean_performance_reward",
        "mean_tool_calls",
    )
    try:
        values = {key: float(candidate[key]) for key in required}
        reference = {key: float(baseline[key]) for key in required}
    except (KeyError, TypeError, ValueError):
        return False
    if not all(
        math.isfinite(value) for value in (*values.values(), *reference.values())
    ):
        return False
    if reference["sample_count"] <= 0 or not math.isclose(
        values["sample_count"], reference["sample_count"], rel_tol=0, abs_tol=1e-12
    ):
        return False
    if not math.isfinite(min_accuracy) or not 0 <= min_accuracy <= 1:
        return False
    if not min_accuracy - 1e-12 <= values["classification_accuracy"] <= 1:
        return False
    baseline_calls = reference["mean_tool_calls"]
    candidate_calls = values["mean_tool_calls"]
    if baseline_calls <= 0 or candidate_calls < 0 or candidate_calls >= baseline_calls:
        return False
    # Any strict savings against the fixed Stage-1 baseline can qualify.
    incumbent_calls = float(incumbent.get("mean_tool_calls", math.inf))
    if not math.isclose(candidate_calls, incumbent_calls, rel_tol=0, abs_tol=1e-12):
        return candidate_calls < incumbent_calls
    return (values["classification_accuracy"], values["mean_performance_reward"]) > (
        float(incumbent.get("classification_accuracy", -math.inf)),
        float(incumbent.get("mean_performance_reward", -math.inf)),
    )


def _distribution_versions(python: Path) -> dict[str, str]:
    """Read package versions in another venv without importing those packages."""
    code = (
        "import importlib.metadata as m,json;"
        f"ps={list(REQUIRED_PACKAGES)!r};"
        "print(json.dumps({p:(m.version(p) if any("
        "d.metadata.get('Name','').lower()==p.lower() for d in m.distributions()) "
        "else 'MISSING') for p in ps}))"
    )
    try:
        completed = subprocess.run(
            [str(python), "-c", code],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return dict(json.loads(completed.stdout))
    except Exception as error:
        return {"error": str(error)}


def _current_distribution_versions() -> dict[str, str]:
    installed = {
        str(dist.metadata.get("Name") or "").lower(): dist.version
        for dist in importlib.metadata.distributions()
    }
    return {
        package: installed.get(package.lower(), "MISSING")
        for package in REQUIRED_PACKAGES
    }


def _version_in_art_window(version: str) -> bool:
    try:
        from packaging.version import Version

        return (
            Version(MIN_ART_VERSION)
            <= Version(version)
            < Version(MAX_ART_VERSION_EXCLUSIVE)
        )
    except Exception:
        return False


def run_preflight(
    config: RuntimeConfig, train_config: Mapping[str, Any] | None = None
) -> int:
    """Check paths and Python packages without touching CUDA."""
    rows: list[tuple[str, dict[str, str]]] = [
        (str(Path(sys.executable)), _current_distribution_versions())
    ]
    seen = {Path(sys.executable).absolute()}
    for python in KNOWN_PYTHONS:
        if python.is_file() and python.absolute() not in seen:
            rows.append((str(python), _distribution_versions(python)))
            seen.add(python.absolute())

    print("Agent-RL environment matrix (metadata only; CUDA was not imported):")
    for executable, versions in rows:
        print(f"\n  {executable}")
        for package in REQUIRED_PACKAGES:
            print(f"    {package:<18} {versions.get(package, 'MISSING')}")

    current = rows[0][1]
    missing = [name for name in REQUIRED_PACKAGES if current.get(name) == "MISSING"]
    problems: list[str] = []
    if missing:
        problems.append(
            "the current interpreter is missing: " + ", ".join(sorted(missing))
        )
    art_version = current.get("openpipe-art", "MISSING")
    if art_version != "MISSING" and not _version_in_art_window(art_version):
        problems.append(
            f"openpipe-art {art_version} is outside the audited window "
            f">={MIN_ART_VERSION},<{MAX_ART_VERSION_EXCLUSIVE}"
        )
    if not config.model_dir.is_dir():
        problems.append(f"model directory does not exist: {config.model_dir}")
    if not config.sft_adapter_dir.is_dir():
        problems.append(
            f"SFT adapter directory does not exist: {config.sft_adapter_dir}; "
            "finish SFT before starting RL"
        )
    if "FP8" in config.model_dir.name.upper():
        problems.append(
            "the RL base checkpoint must be Qwen3-VL-8B-Instruct, not an FP8 checkpoint"
        )
    configured = train_config or {}
    for label, key, fallback in (
        ("training", "train_dataset", DEFAULT_TRAIN_JSON),
        ("validation", "validation_dataset", DEFAULT_VAL_JSON),
    ):
        dataset_path = _config_path_default(configured, "paths", key, fallback)
        if not dataset_path.is_file():
            problems.append(f"{label} dataset does not exist: {dataset_path}")
    # Do not resolve the venv's Python symlink: uv is installed beside the
    # symlink in ``<venv>/bin``, not beside the system interpreter target.
    sibling_uv = Path(sys.executable).parent / "uv"
    if shutil.which("uv") is None and not sibling_uv.is_file():
        problems.append(
            "uv executable is missing; ART needs uv to materialize its managed "
            "vLLM child runtime"
        )

    if problems:
        print("\nPreflight: BLOCKED")
        for problem in problems:
            print(f"  - {problem}")
        print(
            "\nART/Unsloth/LangGraph must run from one unified training "
            "interpreter. ART's version-locked vLLM server is a separately managed "
            "child runtime."
        )
        return 2

    print("\nPreflight: OK (GPU allocation was intentionally not tested).")
    return 0


def configure_runtime_environment() -> None:
    """Set the migrated vLLM/WSL switches before ART imports its backend."""
    # ART 0.5.18 invokes ``uv`` by name while materializing its child vLLM
    # runtime. Make absolute ``<venv>/bin/python`` launches work even when the
    # caller forgot to activate the environment first.
    executable_dir = str(Path(sys.executable).parent)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if executable_dir not in path_entries:
        os.environ["PATH"] = os.pathsep.join([executable_dir, *path_entries])
    # Codex/Windows-launched WSL shells can inherit a /mnt/c/... TEMP path.
    # vLLM binds ZeroMQ ``ipc://`` sockets in tempfile.gettempdir(), and Unix
    # IPC sockets are unsupported on that mounted filesystem.
    for temp_variable in ("TMPDIR", "TMP", "TEMP"):
        os.environ[temp_variable] = "/tmp"
    # ART controls its managed vLLM process over an HTTP loopback endpoint
    # (including /sleep and /wake_up).  httpx does not treat entries such as
    # ``127.*`` as a reliable bypass for ``127.0.0.1``; in proxy-enabled WSL
    # sessions that can route the control request through HTTP_PROXY instead
    # of the local vLLM server.  Keep both spellings synchronized because
    # urllib/httpx merge their case variants differently across platforms.
    no_proxy_entries: list[str] = []
    for variable in ("NO_PROXY", "no_proxy"):
        for entry in os.environ.get(variable, "").split(","):
            entry = entry.strip()
            if entry and entry not in no_proxy_entries:
                no_proxy_entries.append(entry)
    for loopback in ("127.0.0.1", "localhost", "::1"):
        if loopback not in no_proxy_entries:
            no_proxy_entries.append(loopback)
    no_proxy = ",".join(no_proxy_entries)
    os.environ["NO_PROXY"] = no_proxy
    os.environ["no_proxy"] = no_proxy
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_WSL2_ENABLE_PIN_MEMORY", "1")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")
    os.environ.setdefault("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    # ART sleep mode uses torch.cuda.MemPool, which is incompatible with this
    # allocator option.  ART also removes it on import; doing it here ensures
    # the constraint holds before any torch import.
    alloc = [
        value
        for value in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "").split(",")
        if value and value != "expandable_segments:True"
    ]
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(alloc)
    # ART's backend dependency set currently brings both nvidia-ml-py and its
    # deprecated compatibility distribution. The warning is not actionable for
    # this application and otherwise looks like a startup failure.
    warnings.filterwarnings(
        "ignore",
        message=r"The pynvml package is deprecated\..*",
        category=FutureWarning,
        module=r"torch\.cuda",
    )


def _assert_local_port_available(port: int) -> None:
    """Fail before model loading when ART's managed endpoint cannot bind."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            # Match the HTTP server's restart semantics: closed connections in
            # TIME_WAIT must not look like a live listener after rollback.
            # SO_REUSEADDR still rejects an actively listening TCP socket.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
    except OSError as error:
        raise SystemExit(
            f"cannot bind runtime.port {port} on 127.0.0.1: {error}. "
            "Check listeners and OS port reservations: Windows/WSL may reserve "
            "a port without a listener PID. Select another available runtime.port in "
            f"{DEFAULT_TRAIN_CONFIG}"
        ) from error


def _local_port_listener_pids(port: int) -> list[int]:
    """Return only processes listening on the exact configured TCP port."""
    result = subprocess.run(
        ["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"failed to inspect runtime.port {port} with lsof: "
            f"{result.stderr.strip() or f'exit code {result.returncode}'}"
        )
    return sorted(
        {
            int(value)
            for line in result.stdout.splitlines()
            if (value := line.strip()).isdigit()
        }
    )


def _port_is_available(port: int) -> bool:
    try:
        _assert_local_port_available(port)
    except SystemExit:
        return False
    return True


def _terminate_local_port_listeners(port: int) -> None:
    """Terminate exact-port listeners, escalating to SIGKILL when necessary."""
    listeners = _local_port_listener_pids(port)
    if not listeners:
        return
    current_pid = os.getpid()
    if current_pid in listeners:
        raise RuntimeError(
            f"refusing to terminate the current process {current_pid} on port {port}"
        )
    print(
        f"runtime.port {port} is occupied by listener PID(s) {listeners}; "
        "terminating them before ART starts vLLM"
    )
    for pid in listeners:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            raise RuntimeError(
                f"cannot terminate PID {pid} occupying runtime.port {port}"
            ) from error

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if _port_is_available(port):
            return
        time.sleep(0.1)

    remaining = _local_port_listener_pids(port)
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            raise RuntimeError(
                f"cannot force-kill PID {pid} occupying runtime.port {port}"
            ) from error

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if _port_is_available(port):
            return
        time.sleep(0.1)
    _assert_local_port_available(port)


def _require_runtime_dependencies() -> None:
    versions = _current_distribution_versions()
    missing = [name for name, version in versions.items() if version == "MISSING"]
    if missing:
        raise SystemExit(
            "Current Python environment cannot run LocalBackend; missing: "
            + ", ".join(sorted(missing))
            + ". Run the preflight subcommand for the two-environment matrix."
        )
    if not _version_in_art_window(versions["openpipe-art"]):
        raise SystemExit(
            f"Unsupported openpipe-art {versions['openpipe-art']}; this Qwen3-VL "
            f"bridge is audited for >={MIN_ART_VERSION},"
            f"<{MAX_ART_VERSION_EXCLUSIVE}."
        )


def _image_url_to_rgb(url: str):
    from PIL import Image

    if url.startswith("data:image/") and ";base64," in url:
        source: Any = io.BytesIO(base64.b64decode(url.split(",", 1)[1]))
    else:
        source = Path(url.removeprefix("file://"))
        if not source.is_file():
            raise ValueError(
                "training images must be embedded data URLs or readable local files: "
                f"{url[:120]}"
            )
    with Image.open(source) as opened:
        return opened.convert("RGB")


def _content_image_urls(value: Any) -> Iterable[str]:
    """Yield OpenAI/LangChain image URLs from one message content value."""
    if not isinstance(value, list):
        return
    for block in value:
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type == "image_url":
            image_url = block.get("image_url")
            if isinstance(image_url, Mapping):
                url = image_url.get("url")
            else:
                url = image_url
        elif block_type in {"image", "input_image"}:
            url = block.get("url") or block.get("image_url") or block.get("image")
            if isinstance(url, Mapping):
                url = url.get("url")
        else:
            continue
        if isinstance(url, str):
            yield url


# The tcrop_a image-window middleware moved to Utils/Langchain_Agent.py
# (RecentTcropAImagesMiddleware) so Test_agent and Train share
# one implementation.


def _history_image_urls(history: Any) -> list[str]:
    """Recover images from exactly one ART history in model-visible order.

    ART can split a sequential LangGraph rollout into multiple histories when a
    middleware changes the system prompt or available tools between model calls.
    Each history is tokenized independently, so its image tensors must be built
    from that same history rather than from the parent trajectory as a whole.
    """
    urls: list[str] = []
    for item in getattr(history, "messages_and_choices", []):
        if hasattr(item, "message"):
            item = item.message
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        if isinstance(item, Mapping):
            urls.extend(_content_image_urls(item.get("content")))
    return urls


def _recompute_prompt_metadata(results: list[Any]) -> None:
    """Repair ART prompt metadata after expanding Qwen image placeholder IDs."""
    groups: dict[int, list[Any]] = {}
    for result in results:
        groups.setdefault(int(result.prompt_id), []).append(result)
    for group in groups.values():
        shared_prefix = 0
        if group:
            for tokens in zip(*(result.token_ids for result in group)):
                if len(set(tokens)) != 1:
                    break
                shared_prefix += 1
        first_non_nan = min(
            (
                next(
                    (
                        index
                        for index, logprob in enumerate(result.logprobs)
                        if logprob == logprob
                    ),
                    len(result.logprobs),
                )
                for result in group
            ),
            default=0,
        )
        prompt_length = max(min(shared_prefix, first_non_nan) - 1, 0)
        for result in group:
            result.prompt_length = prompt_length


def _attach_qwen3_vl_inputs(
    result: Any,
    tokenizer: Any,
    image_processor: Any,
    history: Any,
    *,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
) -> None:
    """Attach tensors and expand one image placeholder per visible image."""
    urls = _history_image_urls(history)
    if not urls:
        raise RuntimeError("multimodal trajectory lost all image blocks")
    if image_processor is None:
        raise RuntimeError("ART could not create AutoImageProcessor for Qwen3-VL")

    images = [_image_url_to_rgb(url) for url in urls]
    processor_kwargs: dict[str, Any] = {"return_tensors": "pt"}
    if min_pixels is not None:
        processor_kwargs["min_pixels"] = min_pixels
    if max_pixels is not None:
        processor_kwargs["max_pixels"] = max_pixels
    try:
        encoded = image_processor(images=images, **processor_kwargs)
    finally:
        for image in images:
            image.close()
    pixel_values = encoded.get("pixel_values")
    image_grid_thw = encoded.get("image_grid_thw")
    if pixel_values is None or image_grid_thw is None:
        raise RuntimeError(
            "Qwen3-VL image processor did not return pixel_values and image_grid_thw"
        )

    image_token_id = int(
        getattr(image_processor, "image_token_id", None)
        or tokenizer.convert_tokens_to_ids(
            getattr(image_processor, "image_token", "<|image_pad|>")
        )
    )
    merge_size = int(getattr(image_processor, "merge_size", 1))
    offset = 0
    for grid in image_grid_thw:
        num_image_tokens = int(grid.prod().item()) // (merge_size**2)
        try:
            start = result.token_ids.index(image_token_id, offset)
        except ValueError as error:
            raise RuntimeError(
                "Qwen3-VL chat template/image tensor mismatch: fewer "
                "<|image_pad|> placeholders than visible images"
            ) from error
        end = start + 1
        delta = num_image_tokens - 1
        result.token_ids[start:end] = [image_token_id] * num_image_tokens
        result.logprobs[start:end] = [float("nan")] * num_image_tokens
        result.assistant_mask[start:end] = [0] * num_image_tokens
        for values in result.extra_logprobs.values():
            values[start:end] = [float("nan")] * num_image_tokens
        if delta:
            result.choice_offsets = [
                choice_offset + delta if choice_offset > start else choice_offset
                for choice_offset in result.choice_offsets
            ]
        offset = start + num_image_tokens

    if image_token_id in result.token_ids[offset:]:
        raise RuntimeError(
            "Qwen3-VL chat template/image tensor mismatch: more "
            "<|image_pad|> placeholders than recovered images"
        )
    result.input_pos = list(range(len(result.token_ids)))
    result.pixel_values = pixel_values
    result.image_grid_thw = image_grid_thw


def _build_multimodal_trajectory_tokenizer(
    original_tokenize_trajectory: Callable[..., Any],
    config: RuntimeConfig,
) -> Callable[..., Any]:
    """Wrap ART's single-history tokenizer without losing history identity."""

    def tokenize_multimodal_trajectory(
        tokenizer,
        image_processor,
        history,
        advantage,
        allow_training_without_logprobs,
        trajectory,
        chat_template_kwargs=None,
        chat_template_tool_schema_format="default",
    ):
        result = original_tokenize_trajectory(
            tokenizer,
            None,
            history,
            advantage,
            allow_training_without_logprobs,
            trajectory,
            chat_template_kwargs=chat_template_kwargs,
            chat_template_tool_schema_format=chat_template_tool_schema_format,
        )
        if result is not None:
            _attach_qwen3_vl_inputs(
                result,
                tokenizer,
                image_processor,
                history,
                min_pixels=config.min_pixels,
                max_pixels=config.max_pixels,
            )
        return result

    return tokenize_multimodal_trajectory


def _install_art_0518_optional_megatron_shim() -> None:
    """Avoid ART 0.5.18 importing the optional Megatron stack for Unsloth.

    ``art.dev.get_model_config`` imports Megatron's model registry at module
    import time even when LocalBackend will select ``UnslothService``.  The
    backend extra does not install Megatron, and this model already provides an
    explicit dense LoRA target list.  Supplying only the registry function used
    by get_model_config keeps the optional backend optional.
    """
    module_name = "art.megatron.model_support"
    if importlib.util.find_spec("megatron") is not None:
        return

    from types import ModuleType

    module = ModuleType(module_name)

    def default_target_modules_for_model(
        _base_model: str,
        *,
        allow_unvalidated_arch: bool = False,
    ) -> list[str]:
        del allow_unvalidated_arch
        return list(DEFAULT_LORA_TARGET_MODULES)

    module.default_target_modules_for_model = default_target_modules_for_model
    module.__all__ = ["default_target_modules_for_model"]
    sys.modules[module_name] = module


def install_art_qwen3_vl_bridge(config: RuntimeConfig) -> None:
    """Patch the VLM gaps in the exact PyPI ``openpipe-art==0.5.18`` API.

    ART carries ``pixel_values`` and ``image_grid_thw`` through packing and
    training, but 0.5.18 only opens filesystem images from user messages.  The
    agent uses embedded data URLs and can return images from tool messages, so
    the built-in path fails before training.  This bridge tokenizes text first,
    then processes every model-visible image and expands Qwen's image tokens.
    It also selects Unsloth ``FastModel`` for Qwen3-VL.  These are internal
    extension points, hence the exact ART version window above.
    """
    _install_art_0518_optional_megatron_shim()

    from art.langgraph import llm_wrapper as langgraph_llm_wrapper
    from art.local import backend as local_backend_module
    from art.preprocessing import tokenize as tokenize_module
    from art.unsloth import service as unsloth_service_module
    from art.unsloth import train as unsloth_train_module
    from art.utils import trajectory_logging as trajectory_logging_module

    if getattr(local_backend_module, "_recogagent_qwen3_vl_bridge", False):
        return

    # LangChain 1.x passes tool_choice/strict/etc. through bind_tools().  ART
    # 0.5.18's LoggingLLM predates those keyword arguments, although its inner
    # ChatOpenAI already supports them.
    def bind_tools_compat(self, tools, **kwargs):
        return langgraph_llm_wrapper.LoggingLLM(
            self.llm.bind_tools(tools, **kwargs),
            self.logger,
            tools=tools,
        )

    langgraph_llm_wrapper.LoggingLLM.bind_tools = bind_tools_compat

    # ART 0.5.18's Parquet logger declares message content as pa.string(), but
    # OpenAI multimodal messages use a list of text/image parts. Encode only
    # non-string content with a private marker and restore it on read.
    multimodal_json_prefix = "__RECOGAGENT_MM_JSON__:"
    original_flatten_message = trajectory_logging_module._flatten_message
    original_unflatten_message = trajectory_logging_module._unflatten_message

    def flatten_multimodal_message(message):
        flattened = original_flatten_message(message)
        content = flattened.get("content")
        if content is not None and not isinstance(content, str):
            flattened["content"] = multimodal_json_prefix + json.dumps(
                content, ensure_ascii=False, separators=(",", ":")
            )
        return flattened

    def unflatten_multimodal_message(message):
        restored = original_unflatten_message(message)
        content = restored.get("content")
        if isinstance(content, str) and content.startswith(multimodal_json_prefix):
            restored["content"] = json.loads(content[len(multimodal_json_prefix) :])
        return restored

    trajectory_logging_module._flatten_message = flatten_multimodal_message
    trajectory_logging_module._unflatten_message = unflatten_multimodal_message

    original_create_context = unsloth_train_module.create_unsloth_train_context

    def create_vision_context(*, init_args, peft_args, trainer_args, **kwargs):
        kwargs.pop("use_fast_model", None)
        # Ask for SDPA at load time first.  Some Unsloth releases conservatively
        # reject SDPA for the composite Qwen3-VL architecture because of its
        # vision tower and replace this with eager attention.  The language
        # tower does support Transformers' attention interface, though, and is
        # the tower for which eager attention exceeds 16 GB on long RL packs.
        init_args = {**init_args, "attn_implementation": "sdpa"}
        # vLLM's runtime LoRA applies to the language stack.  Keeping the
        # vision tower frozen is also essential to the 16 GB memory budget.
        peft_args = {
            **peft_args,
            "finetune_vision_layers": False,
            "finetune_language_layers": True,
            "finetune_attention_modules": True,
            "finetune_mlp_modules": True,
        }
        context = original_create_context(
            init_args=init_args,
            peft_args=peft_args,
            trainer_args=trainer_args,
            use_fast_model=True,
            **kwargs,
        )
        # Transformers 5 can select attention independently for a composite
        # model's sub-configs.  Restore SDPA after Unsloth's loader-wide
        # fallback, but retain eager attention for the frozen vision tower.
        # This must happen before the first trainer forward pass.
        set_attention = getattr(context.model, "set_attn_implementation", None)
        if not callable(set_attention):
            raise RuntimeError(
                "Qwen3-VL training requires a Transformers version with "
                "dynamic per-submodel attention selection"
            )
        set_attention(
            {
                "": "sdpa",
                "text_config": "sdpa",
                "vision_config": "eager",
            }
        )
        model_config = context.model.config
        text_config = getattr(model_config, "text_config", None)
        vision_config = getattr(model_config, "vision_config", None)
        attention_implementations = {
            "model": getattr(model_config, "_attn_implementation", None),
            "text": getattr(text_config, "_attn_implementation", None),
        }
        unexpected = {
            name: implementation
            for name, implementation in attention_implementations.items()
            if implementation != "sdpa"
        }
        if unexpected:
            raise RuntimeError(
                "Qwen3-VL training requires memory-efficient SDPA on this "
                f"16 GB GPU; resolved attention implementations: {unexpected}"
            )
        print(
            "Qwen3-VL training attention: model=sdpa, text=sdpa, "
            f"vision={getattr(vision_config, '_attn_implementation', None)} "
            "(frozen)"
        )
        return context

    # service.py imported this function by value, so patch both symbols.
    unsloth_train_module.create_unsloth_train_context = create_vision_context
    unsloth_service_module.create_unsloth_train_context = create_vision_context

    # Shared-GPU ART normally puts vLLM to sleep while Unsloth trains.  Keep a
    # guarded cold-restart path for explicit opt-in, but prefer sleep/wake on
    # WSL: repeatedly recreating the CUDA vLLM process can pass startup health
    # checks and then fail its first inference with cudaErrorUnknown.
    original_start_openai_server = (
        unsloth_service_module.UnslothService.start_openai_server
    )

    async def remember_openai_server_config(self, config):
        self._recogagent_openai_server_config = config
        return await original_start_openai_server(self, config)

    async def release_idle_training_cuda_state(state, *, phase: str):
        """Drop the persistent Trainer frames before an offload/reload boundary.

        ART normally keeps ``trainer.train()`` blocked on its input queue
        between backend.train() calls.  For large VLM batches those suspended
        frames can retain the previous CUDA inputs/autograd graph even after
        parameters and optimizer state were offloaded.  A subsequent reload
        then allocates the model on top of that stale graph and can exceed the
        physical GPU capacity before the next forward pass starts.
        """
        await state.stop_background_training()
        state.peft_model.zero_grad(set_to_none=True)
        optimizer = getattr(state.trainer, "optimizer", None)
        if optimizer is not None:
            try:
                optimizer.zero_grad(set_to_none=True)
            except TypeError:
                optimizer.zero_grad()
        unsloth_train_module.gc_and_empty_cuda_cache()
        if unsloth_service_module.torch.cuda.is_available():
            unsloth_service_module.torch.cuda.ipc_collect()
            allocated = unsloth_service_module.torch.cuda.memory_allocated() / (2**30)
            reserved = unsloth_service_module.torch.cuda.memory_reserved() / (2**30)
            print(
                f"training CUDA cleanup ({phase}): "
                f"allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB"
            )

    async def train_shared_with_selective_cold_restart(
        self,
        disk_packed_tensors,
        train_config,
        internal_config,
        verbose=False,
    ):
        cold_restart = bool(getattr(self, "_recogagent_cold_restart_next_train", False))
        self._recogagent_cold_restart_next_train = False
        if not cold_restart:
            await _sleep_training_runtime(self)
            await release_idle_training_cuda_state(
                self._state, phase="before shared reload"
            )
            self._state.reload_to_gpu()
            async for result in unsloth_train_module.run_unsloth_rl_training(
                self._state,
                disk_packed_tensors=disk_packed_tensors,
                config=train_config,
                _config=internal_config,
                verbose=verbose,
            ):
                yield result

            # ART's stock shared path leaves trainer.train() suspended while
            # waking vLLM.  Release its final VLM graph before the inference
            # process reacquires GPU memory.
            await release_idle_training_cuda_state(
                self._state, phase="before shared wake"
            )
            checkpoint_dir = unsloth_service_module.save_checkpoint(
                trainer=self._state.trainer,
                output_dir=self.output_dir,
                verbose=verbose,
            )
            self._state.offload_to_cpu()
            unsloth_train_module.gc_and_empty_cuda_cache()
            await asyncio.sleep(0.5)
            await self._wake_runtime()

            new_step = unsloth_service_module.get_step_from_dir(self.output_dir)
            await self._reload_adapter(checkpoint_dir, new_step)
            self._latest_step = new_step
            if verbose:
                print("UnslothService.train complete")
            return

        if self.is_dedicated:
            raise RuntimeError(
                "selective vLLM cold restart is only valid in shared-GPU mode"
            )

        print(
            "oversized visual training pack: stopping the managed vLLM runtime "
            "instead of using sleep mode"
        )
        port = int(self._vllm_port)
        server_config = getattr(self, "_recogagent_openai_server_config", None)

        # Mark the child exit as expected before termination, then install a
        # fresh supervisor for the restarted runtime.
        self._child_processes.close()
        process = self._vllm_process
        if process is not None:
            await asyncio.to_thread(
                unsloth_service_module.terminate_popen_process_group, process
            )
        self._vllm_process = None
        if self._vllm_log_file is not None:
            self._vllm_log_file.close()
            self._vllm_log_file = None
        self._weight_transfer_group = None
        self._loaded_adapter_steps.clear()
        self._is_sleeping = False
        self._child_processes = unsloth_service_module.ChildProcessSupervisor(
            self._on_child_process_exit
        )
        await release_idle_training_cuda_state(self._state, phase="before cold reload")
        await asyncio.sleep(0.5)

        self._state.reload_to_gpu()
        async for result in unsloth_train_module.run_unsloth_rl_training(
            self._state,
            disk_packed_tensors=disk_packed_tensors,
            config=train_config,
            _config=internal_config,
            verbose=verbose,
        ):
            yield result

        await release_idle_training_cuda_state(self._state, phase="after cold training")
        checkpoint_dir = unsloth_service_module.save_checkpoint(
            trainer=self._state.trainer,
            output_dir=self.output_dir,
            verbose=verbose,
        )
        new_step = unsloth_service_module.get_step_from_dir(self.output_dir)
        self._state.offload_to_cpu()
        unsloth_train_module.gc_and_empty_cuda_cache()
        await asyncio.sleep(0.5)

        self._latest_step = new_step
        await self._start_vllm_subprocess(
            checkpoint_dir,
            port,
            config=server_config,
        )
        if self.rollout_weights_mode == "lora":
            self._loaded_adapter_steps.add(new_step)
        print(
            f"managed vLLM runtime restarted on port {port} with checkpoint "
            f"step {new_step}"
        )

    unsloth_service_module.UnslothService.start_openai_server = (
        remember_openai_server_config
    )
    unsloth_service_module.UnslothService._train_shared = (
        train_shared_with_selective_cold_restart
    )

    # ART 0.5.18 asks Unsloth models to expose the final 4096-wide hidden
    # states through ``outputs.logits`` by setting
    # UNSLOTH_RETURN_HIDDEN_STATES=1.  Unsloth 2026.3.3 implements that hook
    # for Qwen3-VL-MoE, but not for the dense Qwen3-VL used here.  Consequently
    # the dense model materializes 151936-wide vocabulary logits and ART tries
    # to apply lm_head a second time (151936 @ 4096), which fails.  Intercept
    # only the output embedding used inside ART's logprob calculation, return
    # its input hidden states, and restore the original method immediately.
    #
    # ART's fallback vocabulary projection is sequence-chunked, but autograd
    # retains each chunk's logits until policy-loss backward.  Image-heavy
    # sequences can therefore consume all 16 GB even with chunk_size=8.  Cut
    # Cross Entropy computes the same per-token log probabilities without
    # materializing or retaining the full vocabulary logits.  Full-vocabulary
    # entropy was diagnostic-only in ART's loss, so omit it on this memory-
    # constrained path; it does not contribute to the policy objective.
    original_calculate_logprobs = unsloth_train_module.calculate_logprobs

    try:
        from cut_cross_entropy import linear_cross_entropy
    except ImportError as error:
        raise RuntimeError(
            "Qwen3-VL RL on a 16 GB GPU requires cut-cross-entropy, which "
            "should be installed with Unsloth"
        ) from error

    def calculate_qwen3_vl_token_logprobs(
        lm_head_t,
        hidden_states,
        next_input_ids,
        chunk_size,
    ):
        del chunk_size
        batch_size, sequence_length, hidden_size = hidden_states.shape
        # Dense Qwen3-VL can return FP32 hidden states even under BF16
        # autocast.  CCE accepts FP32 in its forward kernel but its CUDA
        # backward supports only BF16/FP16 embeddings.  Use the output
        # embedding's training dtype for both operands; autograd propagates
        # the result back through this cast to the FP32 hidden-state graph.
        import torch

        cce_dtype = lm_head_t.dtype
        if cce_dtype not in (torch.bfloat16, torch.float16):
            cce_dtype = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
        cce_hidden_states = hidden_states.to(cce_dtype)
        lm_weight = lm_head_t.t().to(cce_dtype)
        negative_logprobs = linear_cross_entropy(
            cce_hidden_states.reshape(-1, hidden_size),
            lm_weight,
            targets=next_input_ids.reshape(-1),
            reduction="none",
            shift=False,
            # Keep RL log probabilities exact; filtering only affects CCE's
            # backward approximation, not its memory advantage.
            filter_eps=None,
        )
        logprobs = -negative_logprobs.view(batch_size, sequence_length)
        return logprobs, None

    unsloth_train_module._calculate_logprobs = calculate_qwen3_vl_token_logprobs

    def calculate_qwen3_vl_logprobs(
        dtype_for_autocast,
        trainer,
        input_ids,
        causal_mask,
        forward_kwargs,
        next_input_ids,
        lm_head_t,
        chunk_size,
        inference_mode,
        no_grad,
        reference_logprobs,
        reference_adapter_name=None,
    ):
        output_embeddings = trainer.model.get_output_embeddings()
        original_output_forward = output_embeddings.forward

        def return_hidden_states(hidden_states, *args, **kwargs):
            del args, kwargs
            return hidden_states

        output_embeddings.forward = return_hidden_states
        try:
            return original_calculate_logprobs(
                dtype_for_autocast,
                trainer,
                input_ids,
                causal_mask,
                forward_kwargs,
                next_input_ids,
                lm_head_t,
                chunk_size,
                inference_mode,
                no_grad,
                reference_logprobs,
                reference_adapter_name,
            )
        finally:
            output_embeddings.forward = original_output_forward

    unsloth_train_module.calculate_logprobs = calculate_qwen3_vl_logprobs
    print(
        "Qwen3-VL training logprobs: cut-cross-entropy "
        "(full-vocabulary entropy metric disabled)"
    )

    original_tokenize_groups = local_backend_module.tokenize_trajectory_groups
    original_tokenize_trajectory = tokenize_module.tokenize_trajectory

    # ART's group tokenizer calls this module global once for the primary
    # history and once for every additional history. Patching at that boundary
    # preserves the exact result-to-history association even after ART shuffles
    # the completed results inside a GRPO group.
    tokenize_module.tokenize_trajectory = _build_multimodal_trajectory_tokenizer(
        original_tokenize_trajectory, config
    )

    def tokenize_multimodal_groups(
        tokenizer,
        trajectory_groups,
        allow_training_without_logprobs,
        scale_rewards,
        *,
        image_processor=None,
        **kwargs,
    ):
        # The patched per-history tokenizer consumes this processor before ART's
        # original implementation can call Image.open on a data URL or overlook
        # images returned by tool messages.
        results = list(
            original_tokenize_groups(
                tokenizer,
                trajectory_groups,
                allow_training_without_logprobs,
                scale_rewards,
                image_processor=image_processor,
                **kwargs,
            )
        )
        _recompute_prompt_metadata(results)
        yield from results

    # LocalBackend imported the tokenizer by value.  Keep the module symbol in
    # sync as well so diagnostics/tests see the same behavior.
    local_backend_module.tokenize_trajectory_groups = tokenize_multimodal_groups
    tokenize_module.tokenize_trajectory_groups = tokenize_multimodal_groups
    local_backend_module._recogagent_qwen3_vl_bridge = True

    stage2_backend.install_stage2_backend()


@cache
def _load_project_agent_symbols() -> dict[str, Any]:
    """Import project tools only after runtime validation."""
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from PIL import Image
    from Tcrop import build_tcrop_a_tool
    from Tcrop_ex import build_tcrop_ex_tool
    from Tprior import build_tprior_tool
    from Utils.Langchain_Agent import (
        SYSTEM_PROMPT,
        USER_PROMPT,
        FinalizeInspectionOnToolBudget,
        InspectionAnswer,
        RecentTcropAImagesMiddleware,
        agent_llm_kwargs,
        agent_recursion_limit,
        image_to_data_url,
    )

    return {
        "create_agent": create_agent,
        "AgentMiddleware": AgentMiddleware,
        "FinalizeInspectionOnToolBudget": FinalizeInspectionOnToolBudget,
        "RecentTcropAImagesMiddleware": RecentTcropAImagesMiddleware,
        "agent_llm_kwargs": agent_llm_kwargs,
        "agent_recursion_limit": agent_recursion_limit,
        "Image": Image,
        "build_tcrop_a_tool": build_tcrop_a_tool,
        "build_tcrop_ex_tool": build_tcrop_ex_tool,
        "build_tprior_tool": build_tprior_tool,
        "InspectionAnswer": InspectionAnswer,
        "SYSTEM_PROMPT": SYSTEM_PROMPT,
        "USER_PROMPT": USER_PROMPT,
        "image_to_data_url": image_to_data_url,
    }


def _load_samples(path: Path) -> list[InspectionSample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"dataset must be a JSON list: {path}")
    samples = [
        InspectionSample.from_dict(item, index) for index, item in enumerate(payload)
    ]
    seen: set[str] = set()
    duplicates: set[str] = set()
    for sample in samples:
        sample_id = sample.sample_id or sample.image_path
        if sample_id in seen:
            duplicates.add(sample_id)
        seen.add(sample_id)
    if duplicates:
        raise ValueError(
            f"dataset contains duplicate sample_id values ({path}): "
            + ", ".join(str(value) for value in sorted(duplicates)[:5])
        )
    return samples


def _explicit_sample(image: Path, product: str | None) -> InspectionSample:
    return InspectionSample(
        image_path=str(image.resolve()),
        category=product or "unknown",
        sample_id=f"manual-{image.stem}",
    )


def _load_reward_plugin(spec: str | None) -> RewardFunction | None:
    if spec is None:
        return None
    if ":" not in spec:
        raise SystemExit("rollout.reward_plugin must use module:function syntax")
    module_name, function_name = spec.split(":", 1)
    function = getattr(importlib.import_module(module_name), function_name, None)
    if not callable(function):
        raise SystemExit(f"reward plugin is not callable: {spec}")
    return function


def _normalize_reward_result(
    value: RewardResult,
) -> tuple[float, dict[str, float | int | bool]]:
    if isinstance(value, Mapping):
        if "reward" not in value:
            raise ValueError("reward mapping must contain a 'reward' key")
        reward = float(value["reward"])
        metrics = dict(value.get("metrics") or {})
    elif isinstance(value, tuple):
        reward, raw_metrics = value
        reward = float(reward)
        metrics = dict(raw_metrics)
    else:
        reward = float(value)
        metrics = {}
    return reward, {
        str(key): metric
        for key, metric in metrics.items()
        if isinstance(metric, (float, int, bool))
    }


_DEFECT_TYPE_ALIASES = {
    "foreign object": "foreign objects",
    "foreign objects": "foreign objects",
    "missing part": "missing parts",
    "missing parts": "missing parts",
}


def _normalize_defect_type(value: Any) -> str:
    normalized = re.sub(r"[_-]+", " ", str(value or "").strip().lower())
    normalized = re.sub(r"\s+", " ", normalized)
    return _DEFECT_TYPE_ALIASES.get(normalized, normalized)


def _coerce_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if isinstance(value, Mapping):
        coordinates = [
            value.get("xmin"),
            value.get("ymin"),
            value.get("xmax"),
            value.get("ymax"),
        ]
    elif isinstance(value, (list, tuple)) and len(value) == 4:
        coordinates = list(value)
    else:
        return None
    try:
        xmin, ymin, xmax, ymax = (float(item) for item in coordinates)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= xmin < xmax <= 1000.0 and 0.0 <= ymin < ymax <= 1000.0):
        return None
    return xmin, ymin, xmax, ymax


def _bbox_iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    inter_width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    inter_height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = inter_width * inter_height
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _localization_score(ground_truth: Any, predicted_regions: Any) -> float:
    """Greedy one-to-one IoU, normalized to penalize missing and extra boxes."""
    gt_boxes = [box for raw in ground_truth or [] if (box := _coerce_bbox(raw))]
    pred_boxes = [
        box
        for region in predicted_regions or []
        if isinstance(region, Mapping) and (box := _coerce_bbox(region.get("bbox")))
    ]
    if not gt_boxes and not pred_boxes:
        return 1.0
    if not gt_boxes or not pred_boxes:
        return 0.0
    candidates = sorted(
        (
            (_bbox_iou(gt_box, pred_box), gt_index, pred_index)
            for gt_index, gt_box in enumerate(gt_boxes)
            for pred_index, pred_box in enumerate(pred_boxes)
        ),
        reverse=True,
    )
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matched_iou = 0.0
    for iou, gt_index, pred_index in candidates:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matched_iou += iou
    return matched_iou / max(len(gt_boxes), len(pred_boxes))


def _defect_type_score(ground_truth: Any, prediction: Any) -> float:
    gt_types = {
        normalized
        for raw in ground_truth or []
        if (normalized := _normalize_defect_type(raw))
    }
    predicted = _normalize_defect_type(prediction)
    if not gt_types:
        return float(not predicted)
    return float(predicted in gt_types)


def performance_reward(
    sample: dict[str, Any],
    prediction: dict[str, Any] | None,
    rollout_metrics: dict[str, float | int | bool],
    *,
    config: PerformanceRewardConfig | None = None,
) -> dict[str, Any]:
    """Stage-1 reward with a proper calibration score and auxiliary gating."""
    reward_config = config or PerformanceRewardConfig()
    reward_config.validate()
    if sample.get("label") is None:
        return {"reward": 0.0, "metrics": {"unlabelled_sample": 1}}
    label = int(sample["label"])
    if label not in (0, 1):
        raise ValueError(f"expected binary label 0/1, got {label}")
    if prediction is None or rollout_metrics.get("invalid_rollout"):
        return {
            "reward": reward_config.invalid_reward,
            "metrics": {
                "classification_correct": 0,
                "classification_score": -1.0,
                "brier_score": 1.0,
                "calibration_reward": -1.0,
                "localization_iou": 0.0,
                "defect_type_score": 0.0,
                "auxiliary_gate": 0.0,
                "performance_reward": reward_config.invalid_reward,
            },
        }

    predicted_label = int(bool(prediction.get("is_anomaly")))
    classification_correct = int(predicted_label == label)
    classification_score = 1.0 if classification_correct else -1.0
    confidence = min(1.0, max(0.0, float(prediction.get("confidence", 0.0))))
    anomaly_probability = confidence if predicted_label else 1.0 - confidence
    brier_score = (anomaly_probability - label) ** 2
    calibration_reward = 1.0 - 2.0 * brier_score
    localization_iou = _localization_score(
        sample.get("bbox"), prediction.get("regions")
    )
    defect_score = _defect_type_score(
        sample.get("defect_type"), prediction.get("defect_type")
    )
    auxiliary_gate = (
        1.0 if classification_correct else reward_config.wrong_class_aux_gate
    )
    reward = (
        reward_config.classification_weight * classification_score
        + reward_config.calibration_weight * calibration_reward
        + auxiliary_gate
        * (
            reward_config.localization_weight * localization_iou
            + reward_config.defect_type_weight * defect_score
        )
    )
    return {
        "reward": reward,
        "metrics": {
            "classification_correct": classification_correct,
            "classification_score": classification_score,
            "predicted_anomaly_probability": anomaly_probability,
            "brier_score": brier_score,
            "calibration_reward": calibration_reward,
            "localization_iou": localization_iou,
            "defect_type_score": defect_score,
            "auxiliary_gate": auxiliary_gate,
            "performance_reward": reward,
        },
    }


def stage2_reward(
    sample: dict[str, Any],
    prediction: dict[str, Any] | None,
    rollout_metrics: dict[str, float | int | bool],
    *,
    performance_config: PerformanceRewardConfig,
    error_penalty: float,
    hard_limit: int = MAX_TOOL_CALLS,
) -> dict[str, Any]:
    """Each tool call costs one; classification errors pay the fixed penalty."""
    if not math.isfinite(error_penalty) or error_penalty < 0:
        raise ValueError("error_penalty must be finite and nonnegative")
    if hard_limit < 1:
        raise ValueError("hard_limit must be positive")
    base = performance_reward(sample, prediction, rollout_metrics, config=performance_config)
    metrics = dict(base["metrics"])
    calls = max(0, int(rollout_metrics.get("tool_calls", 0)))
    invalid = prediction is None or bool(rollout_metrics.get("invalid_rollout")) or calls > hard_limit
    correct = int(not invalid and metrics.get("classification_correct") == 1)
    # Failed/empty output cannot masquerade as a free zero-tool diagnosis.
    invalid_penalty = max(0, hard_limit - calls) if invalid else 0
    error_cost = error_penalty * (1 - correct)
    reward = 0.0 if metrics.get("unlabelled_sample") else -float(calls) - error_cost - invalid_penalty
    metrics.update({
        "classification_correct": correct,
        "error_penalty": error_penalty,
        "classification_error_penalty": error_cost,
        "tool_cost_penalty": float(calls),
        "invalid_output_penalty": float(invalid_penalty),
        "stage2_reward": reward,
    })
    return {"reward": reward, "metrics": metrics}


def _apply_reward_to_trajectory(
    trajectory: Any,
    sample: InspectionSample,
    prediction: dict[str, Any] | None,
    reward_function: RewardFunction | None,
) -> None:
    if reward_function is None:
        trajectory.metrics["unscored_rollout"] = 1
        return
    rollout_metrics = {
        key: value
        for key, value in trajectory.metrics.items()
        if isinstance(value, (float, int, bool))
    }
    try:
        reward, reward_metrics = _normalize_reward_result(
            reward_function(sample.reward_payload(), prediction, rollout_metrics)
        )
        trajectory.reward = reward
        trajectory.metrics.update(reward_metrics)
    except Exception as error:
        trajectory.metadata["reward_error"] = f"{type(error).__name__}: {error}"
        trajectory.metrics["invalid_reward"] = 1
        trajectory.reward = -1.0


def _build_tools(
    sample: InspectionSample,
    symbols: Mapping[str, Any],
    runtime: RuntimeConfig,
):
    tcrop_a_stats = {"call_count": 0, "image_count": 0}
    tcrop_ex_stats = {
        "call_count": 0,
        "image_count": 0,
        "candidate_count": 0,
        "infrastructure_failure_count": 0,
    }
    tprior_stats = {"call_count": 0, "infrastructure_failure_count": 0}
    tools = [
        symbols["build_tcrop_a_tool"](
            sample.image_path,
            stats=tcrop_a_stats,
            max_calls=runtime.tool_call_limit,
        ),
        symbols["build_tcrop_ex_tool"](
            sample.image_path,
            stats=tcrop_ex_stats,
            max_calls=runtime.tcrop_ex_call_limit,
        ),
        symbols["build_tprior_tool"](tprior_stats),
    ]
    return tools, {
        "tcrop_a": tcrop_a_stats,
        "tcrop_ex": tcrop_ex_stats,
        "tprior": tprior_stats,
    }


async def inspection_rollout(
    model: Any,
    sample: InspectionSample,
    runtime: RuntimeConfig,
    reward_function: RewardFunction | None,
    temperature: float | None = None,
):
    """Run one independent multimodal LangGraph episode."""
    import art
    from art.langgraph import init_chat_model

    symbols = _load_project_agent_symbols()
    trajectory = art.Trajectory(
        reward=0.0,
        # ART 0.5.18 MetadataValue is scalar-only. Keep structured diagnostic
        # payloads as JSON strings so model.log()/Parquet serialization remains
        # valid while preserving all information needed for inspection.
        metadata={
            "sample": json.dumps(
                sample.reward_payload(), ensure_ascii=False, separators=(",", ":")
            )
        },
    )
    image_path = Path(sample.image_path)
    if not image_path.is_file():
        trajectory.metadata["error"] = f"image not found: {image_path}"
        trajectory.metrics["invalid_rollout"] = 1
        trajectory.metrics["tool_calls"] = 0
        _apply_reward_to_trajectory(
            trajectory, sample, prediction=None, reward_function=reward_function
        )
        return trajectory.finish()

    tools, tool_stats = _build_tools(sample, symbols, runtime)
    middleware = [
        symbols["RecentTcropAImagesMiddleware"](runtime.recent_tcrop_a_images),
        symbols["FinalizeInspectionOnToolBudget"](
            tool_names=tool_stats.keys(),
            total_limit=runtime.tool_call_limit,
            per_tool_limits={"tcrop_ex": runtime.tcrop_ex_call_limit},
        ),
    ]
    # In ART 0.5.18 init_chat_model() injects the managed endpoint but silently
    # ignores all supplied kwargs. Replace its inner ChatOpenAI configuration so
    # GRPO gets token logprobs and validation truly uses temperature zero.
    chat_model = init_chat_model()
    sampling_temperature = (
        runtime.rollout_temperature if temperature is None else temperature
    )
    # Decoding parameters (top_p/top_k/presence_penalty/max_tokens/...)
    # come from Utils/config.json via the shared Utils helper; only the
    # GRPO-specific temperature/logprobs/retries are overridden here.
    chat_model.llm = chat_model.llm.model_copy(
        update={
            **symbols["agent_llm_kwargs"](
                {
                    "temperature": sampling_temperature,
                    "logprobs": True,
                    "max_retries": 0,
                }
            ),
            "request_timeout": runtime.timeout,
        }
    )
    agent = symbols["create_agent"](
        model=chat_model,
        tools=tools,
        system_prompt=symbols["SYSTEM_PROMPT"],
        response_format=symbols["InspectionAnswer"],
        middleware=middleware,
    )

    raw_image = None
    prediction: dict[str, Any] | None = None
    try:
        with symbols["Image"].open(image_path) as opened:
            raw_image = opened.convert("RGB")
        prompt = symbols["USER_PROMPT"]
        if "{product_name}" in prompt:
            prompt = prompt.replace("{product_name}", sample.category)
        content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": symbols["image_to_data_url"](raw_image)},
            },
        ]
        state = await agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            config={
                "configurable": {"thread_id": str(uuid.uuid4())},
                "recursion_limit": symbols["agent_recursion_limit"](),
            },
        )
        answer = state.get("structured_response")
        if answer is None:
            raise ValueError("LangGraph did not return structured_response")
        validated = symbols["InspectionAnswer"].model_validate(answer)
        prediction = validated.model_dump(mode="json")
        trajectory.metadata["prediction"] = json.dumps(
            prediction, ensure_ascii=False, separators=(",", ":")
        )
        trajectory.metrics["valid_structured_output"] = 1
    except Exception as error:
        trajectory.metadata["error"] = f"{type(error).__name__}: {error}"
        trajectory.metrics["invalid_rollout"] = 1
    finally:
        if raw_image is not None:
            raw_image.close()

    per_tool_calls = {
        name: int(stats.get("call_count", 0)) for name, stats in tool_stats.items()
    }
    total_tool_calls = sum(per_tool_calls.values())
    remote_tool_failures = sum(
        int(tool_stats[name].get("infrastructure_failure_count", 0))
        for name in ("tcrop_ex", "tprior")
    )
    trajectory.metadata["tool_calls"] = json.dumps(
        per_tool_calls, ensure_ascii=False, separators=(",", ":")
    )
    trajectory.metrics.update(
        {
            "tool_calls": total_tool_calls,
            "tcrop_a_calls": per_tool_calls["tcrop_a"],
            "tcrop_ex_calls": per_tool_calls["tcrop_ex"],
            "tprior_calls": per_tool_calls["tprior"],
            "remote_tool_failures": remote_tool_failures,
        }
    )
    if total_tool_calls > runtime.tool_call_limit:
        trajectory.metadata["error"] = (
            f"tool call invariant violated: {total_tool_calls} > "
            f"{runtime.tool_call_limit}"
        )
        trajectory.metrics["invalid_rollout"] = 1

    _apply_reward_to_trajectory(trajectory, sample, prediction, reward_function)
    return trajectory.finish()


def _make_art_model(art: Any, config: RuntimeConfig):
    internal_config = art.dev.InternalModelConfig(
        init_args=art.dev.InitArgs(
            model_name=str(config.model_dir),
            max_seq_length=config.max_sequence_length,
            load_in_4bit=config.load_in_4bit,
            load_in_8bit=config.load_in_8bit,
            load_in_16bit=config.load_in_16bit,
            trust_remote_code=True,
            use_gradient_checkpointing="unsloth",
            device_map="sequential",
        ),
        peft_args=art.dev.PeftArgs(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            target_modules=list(config.lora_target_modules),
            use_gradient_checkpointing="unsloth",
            use_rslora=False,
            random_state=config.lora_random_state,
        ),
        engine_args=art.dev.EngineArgs(
            model=str(config.model_dir),
            trust_remote_code=True,
            max_model_len=config.max_sequence_length,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_num_seqs=config.max_num_seqs,
            max_num_batched_tokens=config.max_sequence_length,
            kv_cache_dtype=config.kv_cache_dtype,
            dtype=config.compute_dtype,
            enforce_eager=config.enforce_eager,
            enable_sleep_mode=config.enable_sleep_mode,
            enable_prefix_caching=config.enable_prefix_caching,
            quantization=config.vllm_quantization,
            load_format=config.vllm_load_format,
            limit_mm_per_prompt={
                "image": 1 + config.recent_tcrop_a_images + config.max_tcrop_ex_images,
                "video": 0,
            },
            mm_processor_kwargs={
                "min_pixels": config.min_pixels,
                "max_pixels": config.max_pixels,
            },
            disable_log_stats=False,
        ),
        trainer_args={
            "per_device_train_batch_size": config.per_device_train_batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            # TRL 0.20 validates this even though ART supplies pre-generated
            # packed trajectories. Keep the optimizer micro-batch at one for
            # 16 GB VRAM while making the generation group divisible by two.
            "num_generations": config.num_generations,
            "generation_batch_size": config.generation_batch_size,
            "gradient_checkpointing": config.gradient_checkpointing,
            "optim": config.optimizer,
            "learning_rate": config.learning_rate,
            "bf16": config.bf16,
            "fp16": config.fp16,
            "max_grad_norm": config.max_grad_norm,
            "logging_steps": 1,
            "report_to": "none",
            "save_strategy": "no",
        },
        rollout_weights_mode="lora",
        chat_template_tool_schema_format="vllm_openai",
        allow_unvalidated_arch=True,
    )
    return art.TrainableModel(
        name=ART_MODEL_NAME,
        project=ART_PROJECT,
        base_model=str(config.model_dir),
        base_path=str(config.art_path),
        _internal_config=internal_config,
    )


def _vision_pack_requires_cold_vllm_restart(
    vision_patch_rows_per_sequence: Iterable[int], threshold: int | None
) -> bool:
    """Return whether one packed sequence needs the shared-GPU cold path."""
    return threshold is not None and any(
        int(rows) > threshold for rows in vision_patch_rows_per_sequence
    )


def _ensure_art_vllm_bitsandbytes() -> None:
    """Install the 4-bit loader omitted from ART 0.5.18's managed runtime."""
    from art.vllm_runtime import ensure_vllm_runtime
    from packaging.version import Version

    runtime_server = ensure_vllm_runtime()
    runtime_python = runtime_server.parent / "python"
    probe = subprocess.run(
        [
            str(runtime_python),
            "-c",
            "import importlib.metadata as m; print(m.version('bitsandbytes'))",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        try:
            if Version(probe.stdout.strip()) >= Version("0.48.1"):
                return
        except Exception:
            pass

    uv_executable = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
    print(
        "ART managed vLLM runtime is missing bitsandbytes>=0.48.1; "
        "installing the pinned 0.50.1 wheel once..."
    )
    try:
        subprocess.run(
            [
                uv_executable,
                "pip",
                "install",
                "--no-deps",
                "--python",
                str(runtime_python),
                "bitsandbytes==0.50.1",
            ],
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "ART's vLLM runtime needs bitsandbytes==0.50.1 for 4-bit Qwen3-VL. "
            f"Failed to install it into {runtime_python}."
        ) from error


async def _register_model(config: RuntimeConfig):
    # Unsloth must patch torch/transformers before ART imports their training
    # stack. This command is reached only after configure_runtime_environment()
    # and never by the CUDA-free preflight path.
    if "unsloth" not in sys.modules and "transformers" in sys.modules:
        raise RuntimeError(
            "transformers was imported before Unsloth; restart this Python process "
            "and enter training through LangChain_Agent_RL.py"
        )
    # This is intentionally an explicit side-effect call instead of an unused
    # ``import unsloth`` statement: IDE import optimizers must not delete it.
    importlib.import_module("unsloth")

    import art
    from art.local.backend import LocalBackend

    install_art_qwen3_vl_bridge(config)
    if "bitsandbytes" in {config.vllm_quantization, config.vllm_load_format}:
        _ensure_art_vllm_bitsandbytes()
    backend = LocalBackend(in_process=True, path=str(config.art_path))
    original_get_packed_tensors = backend._get_packed_tensors

    def get_packed_tensors_with_safety_limit(*args, **kwargs):
        packed = original_get_packed_tensors(*args, **kwargs)
        safe_limit = config.max_safe_packed_sequence_length
        if packed is not None:
            valid_sequence_lengths = [
                int(length)
                for length in packed["parent_ids"].ne(-1).sum(dim=1).tolist()
            ]
            art_sequence_length = int(packed["tokens"].shape[1])
            if config.packed_sequence_length is None:
                alignment = config.adaptive_packing_alignment
                max_valid_length = max(valid_sequence_lengths)
                compacted_length = min(
                    art_sequence_length,
                    ((max_valid_length + alignment - 1) // alignment) * alignment,
                )
                if compacted_length < art_sequence_length:
                    for key in (
                        "tokens",
                        "group_ids",
                        "parent_ids",
                        "input_pos",
                        "assistant_mask",
                        "logprobs",
                        "advantages",
                        "weights",
                    ):
                        packed[key] = packed[key][:, :compacted_length].contiguous()
            pixel_rows = [
                int(values.shape[0]) if values is not None else 0
                for values in packed.get("pixel_values", [])
            ]
            image_counts = [
                int(values.shape[0]) if values is not None else 0
                for values in packed.get("image_grid_thw", [])
            ]
            pack_diagnostic = {
                "packed_at": datetime.now(UTC).isoformat(),
                "sequences": int(packed["tokens"].shape[0]),
                "sequence_length": int(packed["tokens"].shape[1]),
                "art_sequence_length_before_compaction": art_sequence_length,
                "unpadded_sequence_lengths": valid_sequence_lengths,
                "adaptive_packing_alignment": config.adaptive_packing_alignment,
                "images": sum(image_counts),
                "images_per_sequence": image_counts,
                "vision_patch_rows": sum(pixel_rows),
                "vision_patch_rows_per_sequence": pixel_rows,
                "min_pixels": config.min_pixels,
                "max_pixels": config.max_pixels,
            }
            cold_restart = _vision_pack_requires_cold_vllm_restart(
                pixel_rows,
                config.cold_restart_vllm_vision_patch_threshold,
            )
            pack_diagnostic["cold_restart_vllm"] = cold_restart
            pack_diagnostic["cold_restart_vllm_vision_patch_threshold"] = (
                config.cold_restart_vllm_vision_patch_threshold
            )
            # LocalBackend creates its Unsloth service before packing. The
            # service consumes and clears this one-shot flag in _train_shared.
            for service in backend._services.values():
                service._recogagent_cold_restart_next_train = cold_restart
            _write_json_atomic(
                _model_art_dir(config) / LAST_TRAINING_PACK_FILE,
                pack_diagnostic,
            )
            print(
                "multimodal training pack: "
                f"sequences={pack_diagnostic['sequences']}, "
                f"sequence_length={pack_diagnostic['sequence_length']}, "
                f"art_length_before_compaction={art_sequence_length}, "
                f"unpadded_lengths={valid_sequence_lengths}, "
                f"images={pack_diagnostic['images']} "
                f"(per_sequence={image_counts}), "
                f"vision_patch_rows={pack_diagnostic['vision_patch_rows']} "
                f"(per_sequence={pixel_rows}), "
                f"cold_restart_vllm={cold_restart}, "
                f"pixel_limits={config.min_pixels}..{config.max_pixels}"
            )
        if packed is not None and safe_limit is not None:
            actual_length = int(packed["tokens"].shape[1])
            if actual_length > safe_limit:
                raise RuntimeError(
                    "Adaptive ART packing selected "
                    f"{actual_length} tokens, above the tested safe training "
                    f"limit {safe_limit} for this 16 GB GPU. No trajectory was "
                    "truncated or trained. Reduce multimodal token usage (for "
                    "example image pixels/tool images), then resume the pending "
                    "batch; do not lower runtime.max_sequence_length, which is "
                    "the vLLM rollout context."
                )
        return packed

    backend._get_packed_tensors = get_packed_tensors_with_safety_limit
    model = _make_art_model(art, config)
    _seed_sft_adapter_checkpoint(config)
    openai_config = art.dev.OpenAIServerConfig(
        server_args=art.dev.ServerArgs(
            host="127.0.0.1",
            port=config.port,
            enable_auto_tool_choice=True,
            tool_call_parser="hermes",
            return_tokens_as_token_ids=True,
        )
    )
    try:
        await model.register(backend, _openai_client_config=openai_config)
        await _restore_training_state(backend, model, config)
    except BaseException:
        # The caller's try/finally starts only after registration returns.
        # Startup failures must not leave a managed runtime alive.
        try:
            await backend.close()
        except Exception as cleanup_error:
            warnings.warn(f"backend cleanup after registration failed: {cleanup_error}")
        raise
    return art, backend, model


def _remote_tool_retry_seconds() -> float:
    return max(
        1.0,
        float(tool_settings().get("REMOTE_TOOL_RETRY_SECONDS", 15.0)),
    )


def _remote_tool_health_failures() -> list[str]:
    """Return unavailable services without inheriting desktop proxy settings."""
    import requests

    settings = tool_settings()
    recog_url = str(settings.get("RECOG_SERVICE_URL", "http://127.0.0.1:8001")).rstrip(
        "/"
    )
    qwen_url = str(
        settings.get("QWEN3_VL_2B_SERVICE_URL", "http://127.0.0.1:8002/v1")
    ).rstrip("/")
    timeout = max(
        1.0,
        float(settings.get("REMOTE_TOOL_HEALTH_TIMEOUT_SECONDS", 5.0)),
    )
    checks = (
        ("recognition service", f"{recog_url}/health", None),
        ("Neo4j", f"{recog_url}/neo4j/health", None),
        (
            "Qwen3-VL-2B service",
            f"{qwen_url}/models",
            {
                "Authorization": f"Bearer {settings.get('QWEN3_VL_2B_API_KEY', 'EMPTY')}"
            },
        ),
    )
    failures: list[str] = []
    with requests.Session() as session:
        # The endpoint is a Tailscale address. Sending health probes through a
        # desktop HTTP proxy would report the proxy's health, not the peer's.
        session.trust_env = False
        for label, url, headers in checks:
            try:
                response = session.get(url, headers=headers, timeout=timeout)
                response.raise_for_status()
            except requests.RequestException as error:
                failures.append(f"{label}: {type(error).__name__}: {error}")
    return failures


async def _wait_for_remote_tool_services() -> None:
    """Wait indefinitely until every service required by tool rollouts is ready."""
    retry_seconds = _remote_tool_retry_seconds()
    attempt = 0
    while True:
        failures = await asyncio.to_thread(_remote_tool_health_failures)
        if not failures:
            if attempt:
                print("remote tool services recovered; resuming the pending batch")
            return
        attempt += 1
        if attempt == 1 or attempt % 20 == 0:
            print(
                "remote tool services unavailable; training is paused without "
                f"advancing its cursor, retrying every {retry_seconds:g}s: "
                + " | ".join(failures)
            )
        await asyncio.sleep(retry_seconds)


async def _gather_groups(
    art: Any,
    model: Any,
    samples: list[InspectionSample],
    runtime: RuntimeConfig,
    reward_function: RewardFunction | None,
    rollouts_per_group: int,
    *,
    temperature: float | None = None,
):
    wrapped = _wrap_rollout_with_cleanup(model, inspection_rollout)
    # This controls application-side concurrent episodes (including remote tool
    # waits). vLLM's max_num_seqs is a separate GPU scheduler ceiling.
    semaphore = asyncio.Semaphore(runtime.rollout_concurrency)

    async def limited_rollout(sample: InspectionSample):
        async with semaphore:
            return await wrapped(model, sample, runtime, reward_function, temperature)

    await _wait_for_remote_tool_services()
    completed: list[Any | None] = [None] * len(samples)
    pending_indices = list(range(len(samples)))
    infrastructure_retry_counts: dict[int, int] = {}
    while pending_indices:
        # TrajectoryGroup owns one-shot coroutine objects. Rebuild only sample
        # groups affected by a disconnected tool or inference service;
        # successful validation samples can otherwise take hours to reproduce.
        group_awaitables = [
            art.TrajectoryGroup(
                tuple(
                    limited_rollout(samples[index]) for _ in range(rollouts_per_group)
                ),
                metadata={
                    "sample_id": samples[index].sample_id or samples[index].image_path
                },
            )
            for index in pending_indices
        ]
        attempted_groups = await art.gather_trajectory_groups(
            group_awaitables,
            pbar_desc="multimodal rollout",
            # ART 0.5.18 otherwise stores rollout failures inside TrajectoryGroup and
            # can silently return an empty GRPO batch. Fail fast so the real tool,
            # schema, or inference error remains actionable.
            max_exceptions=0,
        )
        if len(attempted_groups) != len(pending_indices):
            raise RuntimeError(
                "rollout retry returned a different number of trajectory groups"
            )
        retry_indices: list[int] = []
        remote_retry_indices: list[int] = []
        infrastructure_retry_indices: list[int] = []
        remote_failures = 0
        for index, group in zip(pending_indices, attempted_groups, strict=True):
            infrastructure_errors = _rollout_infrastructure_errors((group,))
            if infrastructure_errors:
                retry_count = infrastructure_retry_counts.get(index, 0) + 1
                infrastructure_retry_counts[index] = retry_count
                if retry_count <= ROLLOUT_INFRASTRUCTURE_MAX_RETRIES:
                    retry_indices.append(index)
                    infrastructure_retry_indices.append(index)
                    continue
                # Return the exhausted group so the caller's existing guard
                # raises the original actionable error before cursor commit.
                completed[index] = group
                continue
            group_failures = sum(
                int(trajectory.metrics.get("remote_tool_failures", 0))
                for trajectory in getattr(group, "trajectories", ())
            )
            if group_failures:
                remote_failures += group_failures
                retry_indices.append(index)
                remote_retry_indices.append(index)
            else:
                completed[index] = group
        if not retry_indices:
            break
        retry_seconds = 0.0
        if infrastructure_retry_indices:
            retry_number = max(
                infrastructure_retry_counts[index]
                for index in infrastructure_retry_indices
            )
            retry_seconds = max(
                retry_seconds,
                ROLLOUT_INFRASTRUCTURE_RETRY_BASE_SECONDS * (2 ** (retry_number - 1)),
            )
            print(
                "local rollout inference connection failed; preserving "
                f"{len(samples) - len(retry_indices)}/{len(samples)} completed "
                f"sample group(s) and retrying only "
                f"{len(infrastructure_retry_indices)} affected group(s) "
                f"in {retry_seconds:g}s "
                f"(retry {retry_number}/{ROLLOUT_INFRASTRUCTURE_MAX_RETRIES})"
            )
        if remote_retry_indices:
            remote_retry_seconds = _remote_tool_retry_seconds()
            retry_seconds = max(retry_seconds, remote_retry_seconds)
            print(
                "remote tool connection failed during rollout; preserving "
                f"{len(samples) - len(retry_indices)}/{len(samples)} completed "
                f"sample group(s) and retrying only "
                f"{len(remote_retry_indices)} affected group(s) after recovery "
                f"({remote_failures} failed tool request(s))"
            )
        await asyncio.sleep(retry_seconds)
        if remote_retry_indices:
            await _wait_for_remote_tool_services()
        pending_indices = retry_indices
    if any(group is None for group in completed):
        raise RuntimeError("rollout retry completed without every trajectory group")
    return [group for group in completed if group is not None]


def _remove_langgraph_rollout_logs(log_path: str | Path) -> None:
    """Remove ART's per-rollout disk log after it became a trajectory.

    ART 0.5.18's ``wrap_rollout`` leaves both the LangGraph event log and its
    pickle sidecar under the process working directory's ``.art/langgraph``.
    Multimodal tool results make those temporary files very large even though
    training no longer needs them after ``create_messages_from_logs`` returns.
    """
    path = Path(log_path)
    for candidate in (path, Path(f"{path}.pkl")):
        try:
            candidate.unlink(missing_ok=True)
        except OSError as error:
            warnings.warn(
                f"Could not remove temporary ART rollout log {candidate}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )


def _wrap_rollout_with_cleanup(model: Any, rollout: Callable[..., Any]):
    """ART ``wrap_rollout`` equivalent that does not leak multimodal logs."""
    # These are the two primitives used by ART 0.5.18's public wrap_rollout.
    # Keeping the conversion unchanged preserves the exact Trajectory format.
    from art.langgraph.llm_wrapper import add_thread, create_messages_from_logs

    async def wrapped(*args: Any, **kwargs: Any):
        thread_id = str(uuid.uuid4())
        # inference_model_name is populated only once during registration.
        # Local training creates a new step-qualified LoRA after every update,
        # and a selective vLLM cold restart serves only that latest alias.
        # Resolve the name for every rollout so the client and server cannot
        # drift onto different checkpoint suffixes.
        inference_model_name = model.get_inference_name()
        log_path = add_thread(
            thread_id,
            model.inference_base_url,
            model.inference_api_key,
            inference_model_name,
        )
        try:
            result = await rollout(*args, **kwargs)
            return create_messages_from_logs(log_path, result)
        finally:
            # Also clean failed/aborted rollouts; their logs cannot be resumed.
            _remove_langgraph_rollout_logs(log_path)

    return wrapped


def _rollout_infrastructure_errors(groups: Iterable[Any]) -> list[str]:
    """Collect inference transport failures stored inside ART trajectories."""
    infrastructure_markers = (
        "notfounderror",
        "apiconnectionerror",
        "connection error",
        "connection refused",
        "404 not found",
        "does not exist",
    )
    errors: list[str] = []
    for group in groups:
        for trajectory in getattr(group, "trajectories", ()):
            metadata = getattr(trajectory, "metadata", {})
            error = metadata.get("error") if isinstance(metadata, Mapping) else None
            if not isinstance(error, str):
                continue
            lowered = error.lower()
            if any(marker in lowered for marker in infrastructure_markers):
                errors.append(error)
    return list(dict.fromkeys(errors))


def _raise_on_rollout_infrastructure_errors(groups: Iterable[Any]) -> None:
    """Fail before cursor commit when inference infrastructure is unavailable."""
    if errors := _rollout_infrastructure_errors(groups):
        raise RuntimeError(
            "rollout inference infrastructure failed; refusing to advance the "
            "training cursor after transient retries were exhausted: "
            + " | ".join(errors[:3])
        )


def _schedule_rollout_infrastructure_restart(
    state: dict[str, Any],
    state_path: Path,
    error: RuntimeError,
    *,
    max_steps_per_run: int | None,
    run_batches: int,
) -> _TrainingProcessRestart:
    """Persist a bounded clean-process retry without advancing data progress."""
    restart_count = int(state.get("rollout_infrastructure_restart_count", 0)) + 1
    if restart_count > ROLLOUT_INFRASTRUCTURE_MAX_PROCESS_RESTARTS:
        raise RuntimeError(
            "rollout inference process failed after "
            f"{ROLLOUT_INFRASTRUCTURE_MAX_PROCESS_RESTARTS} clean-process "
            "restarts; the managed vLLM log contains the underlying GPU/server "
            f"failure: {state_path.parent / 'logs' / 'vllm-runtime.log'}"
        ) from error
    state["rollout_infrastructure_restart_count"] = restart_count
    state["last_rollout_infrastructure_error"] = str(error)
    _write_json_atomic(state_path, state)
    remaining_batches = (
        None if max_steps_per_run is None else max_steps_per_run - run_batches
    )
    return _TrainingProcessRestart(
        "Managed vLLM became unavailable during rollout; the training cursor "
        "was not advanced. Restarting the Python/CUDA process and retrying the "
        f"pending batch ({restart_count}/"
        f"{ROLLOUT_INFRASTRUCTURE_MAX_PROCESS_RESTARTS}).",
        remaining_batches,
    )


async def _sleep_training_runtime(service: Any) -> None:
    """Label only the pre-update control timeout as eligible for recovery."""
    import httpx

    try:
        await service._sleep_runtime()
    except httpx.TimeoutException as error:
        raise TrainingRuntimeError(
            "managed vLLM sleep timed out before the training update"
        ) from error


def _is_retryable_training_runtime_error(error: Exception) -> bool:
    if isinstance(error, TrainingRuntimeError):
        return True
    message = str(error).lower()
    return isinstance(error, RuntimeError) and (
        "cuda error: unknown error" in message or "cudaerrorunknown" in message
    )


def _schedule_training_runtime_restart(
    state: dict[str, Any],
    state_path: Path,
    error: Exception,
    *,
    runtime: RuntimeConfig,
    max_steps_per_run: int | None,
    run_batches: int,
) -> _TrainingProcessRestart:
    """Retry a failed update only from an unchanged, fully saved checkpoint."""
    log_path = state_path.parent / "logs" / "training-runtime-errors.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"\n{datetime.now(UTC).isoformat()}\n")
            traceback.print_exception(error, file=stream)
            # ART truncates this runtime log on startup; retain bounded evidence
            # before replacing the process, especially for sleep timeouts.
            runtime_log = log_path.with_name("vllm-runtime.log")
            if runtime_log.is_file():
                try:
                    with runtime_log.open("rb") as source:
                        source.seek(0, os.SEEK_END)
                        source.seek(max(0, source.tell() - 65536))
                        stream.write("\n--- previous vLLM log tail ---\n")
                        stream.write(source.read().decode("utf-8", errors="replace"))
                except OSError as runtime_log_error:
                    stream.write(f"\nvLLM log unavailable: {runtime_log_error}\n")
    except OSError as log_error:
        warnings.warn(f"could not save training failure details: {log_error}")
    pending = state.get("pending")
    checkpoint_root = _model_art_dir(runtime) / "checkpoints"
    existing = (
        {
            int(path.name): path
            for path in checkpoint_root.iterdir()
            if path.is_dir() and path.name.isdigit()
        }
        if checkpoint_root.is_dir()
        else {}
    )
    pending_step = int(pending["checkpoint_step"]) if isinstance(pending, dict) else -1
    if not existing or max(existing) != pending_step:
        raise RuntimeError(
            "automatic training recovery stopped: checkpoint creation may have "
            "started; pending progress was retained for inspection. "
            f"Original failure: {log_path}"
        ) from error
    checkpoint = existing[pending_step]
    required = [checkpoint / "adapter_config.json", checkpoint / OPTIMIZER_STATE_FILE]
    weights = [
        checkpoint / name for name in ("adapter_model.safetensors", "adapter_model.bin")
    ]
    if not all(
        path.is_file() and path.stat().st_size > 0 for path in required
    ) or not any(path.is_file() and path.stat().st_size > 0 for path in weights):
        raise RuntimeError(
            f"automatic training recovery requires saved weights and optimizer: {checkpoint}"
        ) from error
    restart_count = int(state.get("training_runtime_restart_count", 0)) + 1
    remaining_batches = (
        None if max_steps_per_run is None else max_steps_per_run - run_batches
    )
    if restart_count > TRAINING_RUNTIME_MAX_PROCESS_RESTARTS:
        raise RuntimeError(
            "training runtime failed after "
            f"{TRAINING_RUNTIME_MAX_PROCESS_RESTARTS} clean-process restarts; "
            f"checkpoint {pending_step} and progress are retained. Details: {log_path}"
        ) from error
    if remaining_batches is not None and remaining_batches <= 0:
        raise RuntimeError(
            "cannot recover with an exhausted training batch budget"
        ) from error
    state["training_runtime_restart_count"] = restart_count
    state["last_training_runtime_error"] = f"{type(error).__name__}: {error}"
    _write_json_atomic(state_path, state)
    return _TrainingProcessRestart(
        f"Training runtime failed: {type(error).__name__}: {str(error).splitlines()[0]}. "
        f"Checkpoint {pending_step} is unchanged; restarting the Python/CUDA process "
        f"to retry this batch ({restart_count}/{TRAINING_RUNTIME_MAX_PROCESS_RESTARTS}). "
        f"Details: {log_path}",
        remaining_batches,
    )


async def _close_training_backend(backend: Any) -> None:
    """A CUDA cleanup failure must not hide the original error or restart."""
    active_error = sys.exc_info()[1]
    try:
        await backend.close()
    except Exception as cleanup_error:
        if active_error is None:
            raise
        note = f"backend cleanup also failed: {type(cleanup_error).__name__}: {cleanup_error}"
        active_error.add_note(note)
        warnings.warn(note)


def _print_trajectory(trajectory: Any) -> None:
    def decode_metadata(name: str, default: Any = None) -> Any:
        value = trajectory.metadata.get(name, default)
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    print("\n================ Agent-RL rollout ================")
    print(f"reward       : {trajectory.reward}")
    print(f"tool calls   : {decode_metadata('tool_calls', {})}")
    if prediction := decode_metadata("prediction"):
        print(json.dumps(prediction, ensure_ascii=False, indent=2))
    if error := decode_metadata("error"):
        print(f"error        : {error}")
    print("==================================================")


async def run_rollout_command(
    sample: InspectionSample,
    runtime: RuntimeConfig,
    reward_function: RewardFunction | None,
) -> None:
    art, backend, model = await _register_model(runtime)
    try:
        groups = await _gather_groups(
            art,
            model,
            [sample],
            runtime,
            reward_function,
            rollouts_per_group=1,
        )
        if not groups or not groups[0].trajectories:
            raise RuntimeError("rollout produced no trajectory")
        trajectory = groups[0].trajectories[0]
        _print_trajectory(trajectory)
    finally:
        await backend.close()


def _model_art_dir(runtime: RuntimeConfig) -> Path:
    return runtime.art_path / ART_PROJECT / "models" / ART_MODEL_NAME


def _append_scalar_metrics(
    runtime: RuntimeConfig,
    *,
    split: str,
    step: int,
    metrics: Mapping[str, Any],
) -> None:
    """Persist compact scalar metrics without serializing multimodal trajectories."""
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "split": split,
        "step": int(step),
        "metrics": {
            str(key): value
            for key, value in metrics.items()
            if isinstance(value, (bool, int, float))
        },
    }
    path = _model_art_dir(runtime) / SCALAR_METRICS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _export_adapter_snapshot(
    runtime: RuntimeConfig,
    *,
    stage: int,
    checkpoint_step: int,
    metrics: Mapping[str, Any],
    selection: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically export portable LoRA weights outside the mutable ART tree."""
    source = _model_art_dir(runtime) / "checkpoints" / f"{checkpoint_step:04d}"
    if not source.is_dir():
        raise RuntimeError(f"cannot export missing Stage-{stage} checkpoint: {source}")
    destination = ADAPTER_EXPORT_ROOT / f"stage{stage}"
    manifest_path = destination / "export_manifest.json"
    if manifest_path.is_file():
        existing = _read_json_object(manifest_path)
        if int(existing.get("checkpoint_step", -1)) == int(checkpoint_step) and all(
            existing.get(key) == value for key, value in (selection or {}).items()
        ):
            return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".stage{stage}-{uuid.uuid4().hex}.tmp"
    previous = destination.parent / f".stage{stage}-{uuid.uuid4().hex}.old"
    try:
        shutil.copytree(
            source,
            temporary,
            ignore=shutil.ignore_patterns(OPTIMIZER_STATE_FILE, SCHEDULER_STATE_FILE),
        )
        weight_path = next(
            (
                temporary / name
                for name in ("adapter_model.safetensors", "adapter_model.bin")
                if (temporary / name).is_file()
            ),
            None,
        )
        if weight_path is None or not (temporary / "adapter_config.json").is_file():
            raise RuntimeError(f"checkpoint is not a portable LoRA adapter: {source}")
        _write_json_atomic(
            temporary / "export_manifest.json",
            {
                "schema_version": 1,
                "stage": int(stage),
                "checkpoint_step": int(checkpoint_step),
                "source_checkpoint": str(source),
                "base_model": str(runtime.model_dir),
                "weight_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
                "exported_at": datetime.now(UTC).isoformat(),
                **dict(selection or {}),
                "validation_metrics": {
                    str(key): value
                    for key, value in metrics.items()
                    if isinstance(value, (bool, int, float))
                },
            },
        )
        if destination.exists():
            destination.rename(previous)
        temporary.rename(destination)
        if previous.exists():
            shutil.rmtree(previous)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        if previous.exists() and not destination.exists():
            previous.rename(destination)
        raise
    print(f"Stage-{stage} portable adapter exported: {destination}")
    return destination


def _seed_sft_adapter_checkpoint(runtime: RuntimeConfig) -> bool:
    """Seed a fresh ART run from SFT while preserving every RL resume.

    ART loads the numerically latest adapter checkpoint at registration.  A
    copied SFT adapter at step 0000 therefore initializes both Unsloth training
    and vLLM rollout with the same weights.  Once any ART checkpoint exists,
    it is authoritative and is never overwritten by SFT.
    """
    checkpoint_root = _model_art_dir(runtime) / "checkpoints"
    existing_steps = (
        sorted(
            int(path.name)
            for path in checkpoint_root.iterdir()
            if path.is_dir() and path.name.isdigit()
        )
        if checkpoint_root.is_dir()
        else []
    )
    if existing_steps:
        print(
            f"RL resume: keeping existing ART checkpoint {existing_steps[-1]:04d}; "
            "SFT warm-start is applied only to a fresh paths.art_path"
        )
        return False

    adapter_dir = runtime.sft_adapter_dir
    config_path = adapter_dir / "adapter_config.json"
    weight_path = next(
        (
            adapter_dir / name
            for name in ("adapter_model.safetensors", "adapter_model.bin")
            if (adapter_dir / name).is_file()
        ),
        None,
    )
    if not config_path.is_file() or weight_path is None:
        raise RuntimeError(
            f"invalid SFT adapter at {adapter_dir}: adapter_config.json and "
            "adapter_model.safetensors/bin are required"
        )
    adapter_config = _read_json_object(config_path)
    expected_targets = set(runtime.lora_target_modules)
    actual_targets = set(adapter_config.get("target_modules") or [])
    mismatches: list[str] = []
    if int(adapter_config.get("r", -1)) != runtime.lora_rank:
        mismatches.append("rank")
    if int(adapter_config.get("lora_alpha", -1)) != runtime.lora_alpha:
        mismatches.append("alpha")
    if actual_targets != expected_targets:
        mismatches.append("target_modules")
    base_name = Path(str(adapter_config.get("base_model_name_or_path") or "")).name
    if base_name and base_name != runtime.model_dir.name:
        mismatches.append("base_model")
    if mismatches:
        raise RuntimeError(
            "SFT adapter is incompatible with RL configuration: "
            + ", ".join(mismatches)
        )

    checkpoint_root.mkdir(parents=True, exist_ok=True)
    destination = checkpoint_root / "0000"
    temporary = checkpoint_root / f".sft-seed-{uuid.uuid4().hex}"
    try:
        shutil.copytree(adapter_dir, temporary)
        seeded_adapter_config = dict(adapter_config)
        seeded_adapter_config["base_model_name_or_path"] = str(runtime.model_dir)
        _write_json_atomic(temporary / "adapter_config.json", seeded_adapter_config)
        digest = hashlib.sha256(weight_path.read_bytes()).hexdigest()
        _write_json_atomic(
            temporary / "sft_warm_start.json",
            {
                "source_adapter": str(adapter_dir),
                "weight_sha256": digest,
                "base_model": str(runtime.model_dir),
                "seeded_at": datetime.now(UTC).isoformat(),
            },
        )
        temporary.replace(destination)
    except BaseException:
        if temporary.is_dir():
            shutil.rmtree(temporary)
        raise
    print(f"RL warm-start: seeded ART checkpoint 0000 from {adapter_dir}")
    return True


async def _art_train_context(backend: Any, model: Any) -> Any:
    """Return ART 0.5.18's pinned in-process train context."""
    get_service = getattr(backend, "_get_service", None)
    if get_service is None:
        raise RuntimeError("ART backend does not expose the pinned local service")
    service = get_service(model)
    if inspect.isawaitable(service):
        service = await service
    context = getattr(service, "_state", None)
    if context is None:
        raise RuntimeError("ART local service has no initialized train context")
    return context


async def _save_training_state(
    backend: Any, model: Any, runtime: RuntimeConfig, checkpoint_step: int
) -> None:
    """Add optimizer and optional scheduler state to an ART checkpoint."""
    checkpoint_dir = (
        _model_art_dir(runtime) / "checkpoints" / f"{int(checkpoint_step):04d}"
    )
    if not checkpoint_dir.is_dir():
        raise RuntimeError(
            f"ART checkpoint missing after optimizer step: {checkpoint_dir}"
        )
    context = await _art_train_context(backend, model)
    save_optimizer = getattr(context, "save_optimizer_state", None)
    if save_optimizer is None:
        raise RuntimeError("ART train context cannot save optimizer state")
    saved = save_optimizer(checkpoint_dir)
    if inspect.isawaitable(saved):
        await saved

    scheduler = getattr(getattr(context, "trainer", None), "lr_scheduler", None)
    if scheduler is not None:
        import torch

        temporary = checkpoint_dir / f".{SCHEDULER_STATE_FILE}.{uuid.uuid4().hex}.tmp"
        torch.save(scheduler.state_dict(), temporary)
        temporary.replace(checkpoint_dir / SCHEDULER_STATE_FILE)


async def _restore_training_state(
    backend: Any, model: Any, runtime: RuntimeConfig
) -> bool:
    """Restore full training state, accepting legacy adapter-only checkpoints."""
    checkpoint_step = int(await model.get_step())
    if checkpoint_step <= 0:
        return False
    checkpoint_dir = _model_art_dir(runtime) / "checkpoints" / f"{checkpoint_step:04d}"
    if not (checkpoint_dir / OPTIMIZER_STATE_FILE).is_file():
        warnings.warn(
            f"checkpoint {checkpoint_step} predates optimizer-state persistence; "
            "resuming its LoRA weights with a fresh optimizer"
        )
        return False
    context = await _art_train_context(backend, model)
    load_optimizer = getattr(context, "load_optimizer_state", None)
    if load_optimizer is None:
        raise RuntimeError("ART train context cannot load optimizer state")
    loaded = load_optimizer(checkpoint_dir)
    if inspect.isawaitable(loaded):
        await loaded

    scheduler_path = checkpoint_dir / SCHEDULER_STATE_FILE
    scheduler = getattr(getattr(context, "trainer", None), "lr_scheduler", None)
    if scheduler_path.is_file():
        if scheduler is None:
            warnings.warn(
                f"checkpoint {checkpoint_step} has scheduler state but the current "
                "trainer has no scheduler; optimizer state was still restored"
            )
        else:
            import torch

            scheduler.load_state_dict(
                torch.load(scheduler_path, map_location="cpu", weights_only=True)
            )
    print(f"restored optimizer/scheduler state from checkpoint {checkpoint_step}")
    return True


_CHECKPOINT_REFERENCE_KEYS = {
    "checkpoint_step",
    "last_checkpoint_step",
    "last_validation_step",
    "stage1_checkpoint_step",
    "baseline_checkpoint_step",
    "best_checkpoint_step",
    "accuracy_reference_checkpoint_step",
    "best_safe_checkpoint_step",
    "selected_source_checkpoint_step",
    "rollback_source_checkpoint_step",
    "source_checkpoint_step",
    "target_checkpoint_step",
}


def _checkpoint_references(model_dir: Path) -> set[int] | None:
    """Read durable checkpoint references; return None when pruning is unsafe."""
    references: set[int] = set()
    historical_keys = {"validation_history", "rollback_history", "points"}

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                # Historical metrics and Pareto points are audit records, not
                # restart dependencies. Retaining every referenced step here
                # defeats checkpoint_keep_last and can consume hundreds of GB.
                if key in historical_keys:
                    continue
                if (
                    key in _CHECKPOINT_REFERENCE_KEYS
                    and isinstance(nested, int)
                    and not isinstance(nested, bool)
                    and nested >= 0
                ):
                    references.add(nested)
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    for filename in (
        STAGE1_STATE_FILE,
        STAGE1_SUMMARY_FILE,
        STAGE2_STATE_FILE,
    ):
        path = model_dir / filename
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            warnings.warn(
                f"checkpoint pruning skipped because {path} is unreadable: {error}"
            )
            return None
        visit(payload)
    return references


def _prune_checkpoints(runtime: RuntimeConfig, latest_step: int) -> list[int]:
    """Keep recent and explicitly referenced ART checkpoints, deleting older ones."""
    checkpoint_root = _model_art_dir(runtime) / "checkpoints"
    if not checkpoint_root.is_dir():
        return []
    step_dirs = {
        int(path.name): path
        for path in checkpoint_root.iterdir()
        if path.name.isdigit() and path.is_dir() and not path.is_symlink()
    }
    if not step_dirs:
        return []
    references = _checkpoint_references(checkpoint_root.parent)
    if references is None:
        return []
    keep = set(sorted(step_dirs)[-runtime.checkpoint_keep_last :])
    keep.update(step for step in references if step in step_dirs)
    if latest_step in step_dirs:
        keep.add(latest_step)

    deleted: list[int] = []
    for step in sorted(set(step_dirs) - keep):
        path = step_dirs[step]
        tombstone = checkpoint_root / f".prune-{path.name}-{uuid.uuid4().hex}"
        try:
            path.rename(tombstone)
            shutil.rmtree(tombstone)
        except OSError as error:
            warnings.warn(f"failed to prune checkpoint {path}: {error}")
            continue
        deleted.append(step)
    if deleted:
        print(
            f"checkpoint retention: deleted {len(deleted)} old checkpoint(s); "
            f"kept steps={sorted(keep)}"
        )
    return deleted


def _evaluation_rank(evaluation: Mapping[str, Any]) -> tuple[float, ...]:
    """Rank eligible Stage-1 checkpoints by the actual training objective."""
    return (
        float(evaluation.get("mean_performance_reward", -1.0)),
        float(evaluation.get("classification_accuracy", 0.0)),
        -float(evaluation.get("invalid_rollout_rate", 1.0)),
        -float(evaluation.get("mean_brier_score", 1.0)),
        float(evaluation.get("mean_localization_iou", 0.0)),
        float(evaluation.get("mean_defect_type_score", 0.0)),
    )


def _is_better_evaluation(
    candidate: Mapping[str, Any],
    incumbent: Mapping[str, Any] | None,
    *,
    accuracy_reference: float | None = None,
    accuracy_tolerance: float = 0.005,
) -> bool:
    reference = max(
        float(candidate["classification_accuracy"]),
        float(incumbent["classification_accuracy"]) if incumbent else 0.0,
        accuracy_reference if accuracy_reference is not None else 0.0,
    )
    floor = reference - accuracy_tolerance
    if float(candidate["classification_accuracy"]) < floor - 1e-12:
        return False
    if (
        incumbent is not None
        and float(incumbent["classification_accuracy"]) < floor - 1e-12
    ):
        return True
    return incumbent is None or _evaluation_rank(candidate) > _evaluation_rank(
        incumbent
    )


STAGE1_SELECTION_POLICY = "accuracy_floor_reward_v1"


def _select_stage1_candidates(
    state: dict[str, Any],
    candidates: list[dict[str, Any]],
    config: Stage1StabilityConfig,
) -> bool:
    """Keep the accuracy/reward frontier so a rising floor can reselect history."""
    old_step = state.get("best_checkpoint_step")
    reference = max(
        [float(state.get("accuracy_reference", 0.0))]
        + [float(point["classification_accuracy"]) for point in candidates]
    )
    eligible = [
        point
        for point in candidates
        if float(point["classification_accuracy"])
        >= reference - config.accuracy_drop_tolerance - 1e-12
    ]
    if not eligible:
        if candidates or state.get("best_validation") is not None:
            raise RuntimeError(
                "No retained Stage-1 checkpoint meets the historical accuracy floor"
            )
        state.update(accuracy_reference=reference, selection_candidates=[])
        return False
    # Equal metrics need only one copy. Prefer the currently selected copy.
    ordered = sorted(
        eligible,
        key=lambda p: (
            _evaluation_rank(p),
            p["checkpoint_step"] == old_step,
            int(p["checkpoint_step"]),
        ),
        reverse=True,
    )
    frontier: list[dict[str, Any]] = []
    for point in ordered:
        if not any(
            float(other["classification_accuracy"])
            >= float(point["classification_accuracy"])
            and float(other["mean_performance_reward"])
            >= float(point["mean_performance_reward"])
            for other in frontier
        ):
            frontier.append(point)
    best = frontier[0]
    accuracy_best = max(frontier, key=lambda p: float(p["classification_accuracy"]))
    state.update(
        accuracy_reference=reference,
        accuracy_reference_checkpoint_step=int(accuracy_best["checkpoint_step"]),
        selection_candidates=frontier,
        best_checkpoint_step=int(best["checkpoint_step"]),
        best_validation={k: v for k, v in best.items() if k != "checkpoint_step"},
    )
    return old_step != state["best_checkpoint_step"]


def _reset_stage1_stability(state: dict[str, Any]) -> None:
    best = state.get("best_validation") or {}
    state.update(
        validation_accuracy_ewma=best.get("classification_accuracy"),
        validation_reward_ewma=best.get("mean_performance_reward"),
        consecutive_degraded_validations=0,
        consecutive_reward_degraded_validations=0,
        validations_since_best=0,
        reward_validations_since_best=0,
    )


def _replace_stage1_candidate_step(
    state: dict[str, Any], source: int, target: int
) -> None:
    """Follow full-checkpoint promotions without retaining redundant copies."""
    for point in state.get("selection_candidates", []):
        if point["checkpoint_step"] == source:
            point["checkpoint_step"] = target
    if state.get("accuracy_reference_checkpoint_step") == source:
        state["accuracy_reference_checkpoint_step"] = target


def _migrate_stage1_selection(
    state: dict[str, Any],
    model_dir: Path,
    config: Stage1StabilityConfig,
) -> bool:
    """Rebuild selection from retained history without changing training progress."""
    saved = state.get("stability_config")
    policy = state.get("selection_policy")
    if policy not in (None, STAGE1_SELECTION_POLICY):
        raise RuntimeError(f"Unsupported Stage-1 selection policy: {policy}")
    if saved is not None:
        ignored = (
            {"accuracy_drop_tolerance", "reward_drop_tolerance"}
            if policy is None
            else set()
        )
        expected = asdict(config)
        if any(
            saved.get(k) != expected.get(k)
            for k in set(saved) | set(expected)
            if k not in ignored
        ):
            raise SystemExit(
                "Stage-1 stability settings differ from saved state; restore the previous values"
            )
    if policy == STAGE1_SELECTION_POLICY:
        return False
    points: dict[int, dict[str, Any]] = {}
    history = model_dir / PARETO_HISTORY_FILE
    if history.is_file():
        for line in history.read_text(encoding="utf-8").splitlines():
            point = json.loads(line)
            if point.get("stage") == 1:
                points[int(point["checkpoint_step"])] = {
                    k: v
                    for k, v in point.items()
                    if isinstance(v, (int, float)) and k != "stage"
                }
    # Promoted checkpoints inherit their source evaluation; they need no new rollout.
    for prefix in ("baseline", "last", "best"):
        step_key = (
            "last_validation_step" if prefix == "last" else f"{prefix}_checkpoint_step"
        )
        step, metrics = state.get(step_key), state.get(f"{prefix}_validation")
        if step is not None and isinstance(metrics, Mapping):
            points[int(step)] = {**metrics, "checkpoint_step": int(step)}
    state["accuracy_reference"] = max(
        [float(state.get("accuracy_reference", 0.0))]
        + [float(p["classification_accuracy"]) for p in points.values()]
    )
    retained = [
        p
        for step, p in points.items()
        if (model_dir / "checkpoints" / f"{step:04d}").is_dir()
    ]
    _select_stage1_candidates(state, retained, config)
    _reset_stage1_stability(state)
    state["selection_policy"] = STAGE1_SELECTION_POLICY
    state["stability_config"] = asdict(config)
    return True


def _promote_checkpoint(
    runtime: RuntimeConfig, *, source_step: int, current_step: int
) -> int:
    """Promote an older full checkpoint to a new monotonic ART step."""
    if source_step == current_step:
        return current_step
    if source_step < 0 or current_step < 0 or source_step > current_step:
        raise ValueError(f"invalid checkpoint promotion {source_step=} {current_step=}")
    checkpoint_root = _model_art_dir(runtime) / "checkpoints"
    source = checkpoint_root / f"{source_step:04d}"
    promoted_step = current_step + 1
    destination = checkpoint_root / f"{promoted_step:04d}"
    if not source.is_dir():
        raise RuntimeError(f"selected checkpoint does not exist: {source}")
    if destination.exists():
        raise RuntimeError(f"promotion destination already exists: {destination}")
    temporary = checkpoint_root / f".promote-{promoted_step:04d}-{uuid.uuid4().hex}"
    try:
        shutil.copytree(source, temporary)
        temporary.rename(destination)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(
        f"checkpoint promotion: selected step {source_step} -> durable latest "
        f"step {promoted_step}"
    )
    return promoted_step


def _observe_stage1_stability(
    state: dict[str, Any],
    evaluation: Mapping[str, Any],
    evaluation_step: int,
    config: Stage1StabilityConfig,
    *,
    improved: bool,
) -> bool:
    """Persist a noise-resistant degradation decision and return rollback need."""
    accuracy = float(evaluation["classification_accuracy"])
    previous_ewma = state.get("validation_accuracy_ewma")
    ewma = (
        accuracy
        if previous_ewma is None
        else config.ewma_alpha * accuracy
        + (1.0 - config.ewma_alpha) * float(previous_ewma)
    )
    best = state.get("best_validation")
    best_accuracy = float(
        state.get(
            "accuracy_reference",
            (
                float(best.get("classification_accuracy", accuracy))
                if isinstance(best, Mapping)
                else accuracy
            ),
        )
    )
    significantly_down = (
        accuracy < best_accuracy - config.accuracy_drop_tolerance - 1e-12
    )
    # Reward improvements must never reset accuracy protection.
    consecutive = (
        int(state.get("consecutive_degraded_validations", 0)) + 1
        if significantly_down
        else 0
    )
    ewma_down = ewma < best_accuracy - config.accuracy_drop_tolerance - 1e-12
    # Count consecutive smoothed dips separately from raw validation dips.
    since_best = int(state.get("validations_since_best", 0)) + 1 if ewma_down else 0
    accuracy_rollback = consecutive >= config.degradation_patience or (
        since_best >= config.degradation_patience and significantly_down
    )
    reward = float(evaluation["mean_performance_reward"])
    best_reward = (
        float(best["mean_performance_reward"]) if isinstance(best, Mapping) else reward
    )
    previous_reward_ewma = state.get("validation_reward_ewma")
    reward_ewma = (
        reward
        if previous_reward_ewma is None or improved
        else config.ewma_alpha * reward
        + (1.0 - config.ewma_alpha) * float(previous_reward_ewma)
    )
    reward_down = reward < best_reward - config.reward_drop_tolerance - 1e-12
    reward_count = (
        int(state.get("consecutive_reward_degraded_validations", 0)) + 1
        if reward_down and not improved
        else 0
    )
    reward_ewma_down = reward_ewma < best_reward - config.reward_drop_tolerance - 1e-12
    reward_since_best = (
        0
        if improved or not reward_ewma_down
        else int(state.get("reward_validations_since_best", 0)) + 1
    )
    reward_rollback = not improved and (
        reward_count >= config.degradation_patience
        or (reward_since_best >= config.degradation_patience and reward_down)
    )
    rollback = accuracy_rollback or reward_rollback
    history = list(state.get("validation_history") or [])
    history.append(
        {
            "checkpoint_step": int(evaluation_step),
            "classification_accuracy": accuracy,
            "mean_performance_reward": float(
                evaluation.get("mean_performance_reward", -1.0)
            ),
            "accuracy_ewma": ewma,
            "best_accuracy": best_accuracy,
            "accuracy_floor": best_accuracy - config.accuracy_drop_tolerance,
            "best_reward": best_reward,
            "reward_ewma": reward_ewma,
            "reward_significantly_down": reward_down,
            "significantly_down": significantly_down,
            "improved": improved,
            "rollback_triggered": rollback,
            "rollback_reasons": (["accuracy"] if accuracy_rollback else [])
            + (["reward"] if reward_rollback else []),
        }
    )
    state.update(
        {
            "validation_accuracy_ewma": ewma,
            "validation_reward_ewma": reward_ewma,
            "consecutive_reward_degraded_validations": reward_count,
            "reward_validations_since_best": reward_since_best,
            "consecutive_degraded_validations": consecutive,
            "validations_since_best": since_best,
            "validation_history": history,
        }
    )
    return rollback


def _automatic_stage_sequence(model_dir: Path) -> tuple[int, ...]:
    """Select unfinished stages using durable on-disk transition markers."""
    stage2_state_path = model_dir / STAGE2_STATE_FILE
    if stage2_state_path.is_file():
        state = _read_json_object(stage2_state_path)
        if int(state.get("schema_version", 0)) != STAGE2_STATE_VERSION:
            raise SystemExit(
                "Legacy Stage-2 artifacts remain; fixed classification-error penalties "
                "require a fresh Stage-2. Run Train/reset_stage2.py --dry-run to review cleanup."
            )
        if bool(state.get("complete", False)):
            return ()
    if (model_dir / STAGE1_SUMMARY_FILE).is_file():
        return (2,)
    return (1, 2)


def _stage2_reference(
    runtime: RuntimeConfig, summary: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind Stage 2 to the actual, immutable Stage-1 adapter, including on resume."""
    step = int(summary["checkpoint_step"])
    path = (_model_art_dir(runtime) / "checkpoints" / f"{step:04d}").resolve()
    weights = path / "adapter_model.safetensors"
    adapter_config = path / "adapter_config.json"
    if not weights.is_file() or not adapter_config.is_file():
        raise SystemExit(f"Stage-2 fixed Stage-1 reference is incomplete: {path}")
    return {
        "checkpoint_step": step,
        "adapter_path": str(path),
        "weight_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(adapter_config.read_bytes()).hexdigest(),
    }


def _stage2_rollout_metrics(groups: Iterable[Any]) -> dict[str, float]:
    """Record actual accuracy, calls and penalty without storing images."""
    groups = list(groups)
    trajectories = _trajectories(groups)
    if not trajectories:
        return {}
    advantages = []
    for group in groups:
        items = list(group.trajectories)
        if not items:
            continue
        mean = fmean(float(item.reward) for item in items)
        advantages.extend(abs(float(item.reward) - mean) for item in items)
    metrics = {
        "data/sampled_image_groups": float(len(groups)),
        "data/sampled_rollouts": float(len(trajectories)),
        "reward/raw_group_advantage_abs_mean": fmean(advantages),
    }
    for name in ("classification_correct", "performance_reward", "tool_calls", "error_penalty",
                 "classification_error_penalty", "tool_cost_penalty", "invalid_output_penalty"):
        metrics[f"reward/{name}_mean"] = fmean(float(item.metrics.get(name, 0.0)) for item in trajectories)
    return metrics


def _stage2_selection_summary(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "improvement_achieved": bool(state["improvement_achieved"]),
        "outcome": str(state["outcome"]),
        "selected_source_checkpoint_step": int(
            state["selected_source_checkpoint_step"]
        ),
    }


def _finish_stage2_selection(
    runtime: RuntimeConfig,
    state: dict[str, Any],
    state_path: Path,
) -> None:
    """Finish a journaled full-state promotion, including after a process crash."""
    plan = state.get("selection_pending")
    if not isinstance(plan, dict):
        return
    target_step = int(plan["target_checkpoint_step"])
    checkpoint_root = _model_art_dir(runtime) / "checkpoints"
    target = checkpoint_root / f"{target_step:04d}"
    if not target.is_dir():
        step = _promote_checkpoint(
            runtime,
            source_step=int(plan["source_checkpoint_step"]),
            current_step=int(plan["rejected_checkpoint_step"]),
        )
        if step != target_step:
            raise RuntimeError("Stage-2 selection promotion produced an unexpected step")
    # Promotions rename a complete directory atomically. A surviving journal
    # can therefore reuse its destination without copying twice.
    for filename in ("adapter_model.safetensors", OPTIMIZER_STATE_FILE):
        if not (target / filename).is_file():
            raise RuntimeError(f"Stage-2 selection checkpoint is incomplete: {target}")
    state.update(plan["state_updates"])
    state.pop("selection_pending", None)
    _write_json_atomic(state_path, state)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _write_text_atomic(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )


def _write_text_atomic(path: Path, content: str) -> None:
    """Atomically replace and fsync small control-plane files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"required training state not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"training state must be a JSON object: {path}")
    return payload


def _select_validation_samples(
    samples: list[InspectionSample],
    *,
    count: int | None,
    seed: int,
) -> list[InspectionSample]:
    if count is None:
        return list(samples)
    if count < 1:
        raise ValueError("validation sample count must be positive")
    if count >= len(samples):
        return list(samples)
    by_label: dict[int | None, list[InspectionSample]] = {}
    for sample in samples:
        by_label.setdefault(sample.label, []).append(sample)
    rng = random.Random(seed)
    selected: list[InspectionSample] = []
    # Preserve both normal/anomalous examples when the dataset contains both.
    for label in sorted(by_label, key=lambda value: str(value)):
        bucket = by_label[label]
        quota = min(len(bucket), max(1, round(count * len(bucket) / len(samples))))
        selected.extend(rng.sample(bucket, quota))
    if len(selected) > count:
        selected = rng.sample(selected, count)
    elif len(selected) < count:
        chosen_ids = {sample.sample_id for sample in selected}
        remainder = [sample for sample in samples if sample.sample_id not in chosen_ids]
        selected.extend(rng.sample(remainder, count - len(selected)))
    return selected


def _validation_samples_from_summary(
    samples: list[InspectionSample], summary: Mapping[str, Any]
) -> list[InspectionSample]:
    requested = [str(value) for value in summary.get("validation_sample_ids") or []]
    if not requested:
        raise SystemExit("saved training state has no validation_sample_ids")
    by_id = {sample.sample_id: sample for sample in samples}
    missing = [sample_id for sample_id in requested if sample_id not in by_id]
    if missing:
        raise SystemExit(
            "validation dataset no longer contains Stage-1 samples: "
            + ", ".join(missing[:5])
        )
    return [by_id[sample_id] for sample_id in requested]


def _trajectories(groups: Iterable[Any]) -> list[Any]:
    return [
        trajectory
        for group in groups
        for trajectory in getattr(group, "trajectories", [])
    ]


def _aggregate_evaluation(groups: Iterable[Any]) -> dict[str, float]:
    trajectories = _trajectories(groups)
    if not trajectories:
        raise RuntimeError("validation produced no trajectories")

    def average_metric(name: str, default: float = 0.0) -> float:
        return fmean(
            float(trajectory.metrics.get(name, default)) for trajectory in trajectories
        )

    return {
        "classification_accuracy": average_metric("classification_correct"),
        "mean_performance_reward": average_metric("performance_reward", -1.0),
        "mean_brier_score": average_metric("brier_score", 1.0),
        "mean_localization_iou": average_metric("localization_iou"),
        "mean_defect_type_score": average_metric("defect_type_score"),
        "mean_tool_calls": average_metric("tool_calls"),
        "invalid_rollout_rate": average_metric("invalid_rollout"),
        "sample_count": float(len(trajectories)),
    }


async def _evaluate_model(
    art: Any,
    model: Any,
    samples: list[InspectionSample],
    runtime: RuntimeConfig,
    performance_config: PerformanceRewardConfig,
) -> tuple[list[Any], dict[str, float]]:
    def validation_reward(sample, prediction, rollout_metrics):
        return performance_reward(
            sample,
            prediction,
            rollout_metrics,
            config=performance_config,
        )

    groups = await _gather_groups(
        art,
        model,
        samples,
        runtime,
        validation_reward,
        rollouts_per_group=1,
        temperature=runtime.validation_temperature,
    )
    return groups, _aggregate_evaluation(groups)


async def _evaluate_and_record(
    art: Any,
    model: Any,
    samples: list[InspectionSample],
    runtime: RuntimeConfig,
    performance_config: PerformanceRewardConfig,
    *,
    stage: int,
    event_name: str,
    point_metadata: Mapping[str, Any] | None = None,
    record_pareto: bool = True,
    split: str = "val",
) -> tuple[dict[str, float], int]:
    """Run a quality-gated validation and publish only an accepted attempt."""
    evaluation: dict[str, float] | None = None
    for attempt in range(1, runtime.validation_max_attempts + 1):
        _, candidate = await _evaluate_model(
            art, model, samples, runtime, performance_config
        )
        invalid_rate = float(candidate["invalid_rollout_rate"])
        if invalid_rate <= runtime.validation_max_invalid_rollout_rate:
            evaluation = candidate
            break
        print(
            "validation attempt rejected: "
            f"attempt={attempt}/{runtime.validation_max_attempts}, "
            f"invalid_rollout_rate={invalid_rate:.4f} exceeds "
            f"{runtime.validation_max_invalid_rollout_rate:.4f}; "
            "discarding the attempt without writing metrics"
            + (" or Pareto state" if record_pareto else "")
        )
    if evaluation is None:
        raise RuntimeError(
            "validation failed after "
            f"{runtime.validation_max_attempts} attempts: invalid_rollout_rate "
            f"exceeded {runtime.validation_max_invalid_rollout_rate:.4f} every time; "
            "checkpoint selection was left unchanged"
        )
    step = int(await model.get_step())
    _append_scalar_metrics(runtime, split=split, step=step, metrics=evaluation)
    if record_pareto:
        _record_pareto_point(
            runtime,
            {
                "event_id": f"{event_name}-checkpoint-{step}",
                "timestamp": datetime.now(UTC).isoformat(),
                "stage": stage,
                "checkpoint_step": step,
                **dict(point_metadata or {}),
                **evaluation,
            },
        )
    prefix = "validation" if split == "val" else f"{split} validation"
    print(
        f"{prefix} step {step}: "
        f"accuracy={evaluation['classification_accuracy']:.4f} "
        f"tools={evaluation['mean_tool_calls']:.3f} "
        f"reward={evaluation['mean_performance_reward']:.4f}"
    )
    return evaluation, step


def _pareto_frontier(
    points: list[dict[str, Any]], *, max_invalid_rollout_rate: float
) -> list[dict[str, Any]]:
    # An invalid rollout performs no useful work and normally makes no tool
    # calls. Without this quality gate, a completely failed validation such as
    # accuracy=0/tool_calls=0 looks non-dominated on the cost axis.
    eligible = [
        point
        for point in points
        if float(point.get("invalid_rollout_rate", 1.0)) <= max_invalid_rollout_rate
    ]
    frontier: list[dict[str, Any]] = []
    for candidate in eligible:
        candidate_accuracy = float(candidate["classification_accuracy"])
        candidate_calls = float(candidate["mean_tool_calls"])
        dominated = any(
            float(other["classification_accuracy"]) >= candidate_accuracy
            and float(other["mean_tool_calls"]) <= candidate_calls
            and (
                float(other["classification_accuracy"]) > candidate_accuracy
                or float(other["mean_tool_calls"]) < candidate_calls
            )
            for other in eligible
            if other is not candidate
        )
        if not dominated:
            frontier.append(candidate)
    return sorted(
        frontier,
        key=lambda point: (
            float(point["mean_tool_calls"]),
            -float(point["classification_accuracy"]),
        ),
    )


def _record_pareto_point(runtime: RuntimeConfig, point: dict[str, Any]) -> None:
    model_dir = _model_art_dir(runtime)
    model_dir.mkdir(parents=True, exist_ok=True)
    history_path = model_dir / PARETO_HISTORY_FILE
    points = [
        json.loads(line)
        for line in (
            history_path.read_text(encoding="utf-8").splitlines()
            if history_path.is_file()
            else []
        )
        if line.strip()
    ]
    event_id = point.get("event_id")
    if event_id is not None:
        points = [item for item in points if item.get("event_id") != event_id]
    points.append(point)
    _write_text_atomic(
        history_path,
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in points),
    )
    _write_json_atomic(
        model_dir / PARETO_FRONTIER_FILE,
        {
            "updated_at": datetime.now(UTC).isoformat(),
            "objective": "maximize classification_accuracy and minimize mean_tool_calls",
            "points": _pareto_frontier(
                points,
                max_invalid_rollout_rate=(runtime.validation_max_invalid_rollout_rate),
            ),
        },
    )


def _parse_number_tuple(
    value: str | Iterable[Any],
    *,
    cast: Callable[[str], Any],
    name: str,
) -> tuple[Any, ...]:
    try:
        items = value.split(",") if isinstance(value, str) else value
        parsed = tuple(cast(str(item).strip()) for item in items if str(item).strip())
    except (TypeError, ValueError) as error:
        raise SystemExit(f"invalid {name}: {value}") from error
    if not parsed:
        raise SystemExit(f"{name} cannot be empty")
    return parsed


def _dataset_signature(samples: list[InspectionSample]) -> str:
    digest = hashlib.sha256()
    for sample in samples:
        digest.update((sample.sample_id or sample.image_path).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _dataset_content_signature(samples: list[InspectionSample]) -> str:
    """Fingerprint labels/metadata as well as sample order for safe resume."""
    digest = hashlib.sha256()
    for sample in samples:
        encoded = json.dumps(
            sample.reward_payload(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(encoded)
        digest.update(b"\0")
    return digest.hexdigest()


def _stratified_epoch(
    samples: list[InspectionSample], *, seed: int, epoch: int
) -> list[InspectionSample]:
    """Return every sample exactly once, interleaving category/label buckets."""
    buckets: dict[tuple[str, int | None], list[InspectionSample]] = {}
    for sample in samples:
        buckets.setdefault((sample.category, sample.label), []).append(sample)
    rng = random.Random(seed + epoch)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = sorted(buckets, key=lambda item: (item[0], str(item[1])))
    order: list[InspectionSample] = []
    while True:
        appended = False
        for key in keys:
            if buckets[key]:
                order.append(buckets[key].pop())
                appended = True
        if not appended:
            return order


def _group_learning_value(group: Any) -> dict[str, float]:
    trajectories = list(getattr(group, "trajectories", []))
    if not trajectories:
        return {"count": 1.0, "priority_sum": 2.0, "incorrect_sum": 1.0}

    def mean_metric(name: str, default: float) -> float:
        return fmean(float(item.metrics.get(name, default)) for item in trajectories)

    accuracy = mean_metric("classification_correct", 0.0)
    performance = mean_metric("performance_reward", -1.0)
    brier = mean_metric("brier_score", 1.0)
    invalid = mean_metric("invalid_rollout", 0.0)
    # Misclassification dominates; calibration/invalidity break ties among
    # otherwise similar examples. This is a sampling priority, not a reward.
    priority = (
        0.55 * (1.0 - accuracy)
        + 0.20 * (1.0 - max(-1.0, min(1.0, performance))) / 2.0
        + 0.15 * max(0.0, min(1.0, brier))
        + 0.10 * max(0.0, min(1.0, invalid))
    )
    return {
        "count": 1.0,
        "priority_sum": priority,
        "incorrect_sum": 1.0 - accuracy,
    }


def _commit_stage1_pending(state: dict[str, Any]) -> None:
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return
    phase = str(pending["phase"])
    state[f"{phase}_cursor"] = int(pending["next_cursor"])
    stats = state.setdefault("sample_stats", {})
    for sample_id, update in (pending.get("sample_updates") or {}).items():
        current = stats.setdefault(
            sample_id,
            {"count": 0.0, "priority_sum": 0.0, "incorrect_sum": 0.0},
        )
        for key in ("count", "priority_sum", "incorrect_sum"):
            current[key] = float(current.get(key, 0.0)) + float(update.get(key, 0.0))
    state["completed_batches"] = int(state.get("completed_batches", 0)) + 1
    state["pending"] = None


def _commit_stage2_pending(
    state: dict[str, Any], *, committed_checkpoint_step: int
) -> None:
    """Atomically advance Stage-2 data state after a proven optimizer commit."""
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return
    state["sample_cursor"] = int(pending["next_cursor"])
    state["last_checkpoint_step"] = int(committed_checkpoint_step)
    state["completed_batches"] = int(state.get("completed_batches", 0)) + 1
    if bool(pending.get("validation_due", False)):
        state["validation_pending"] = {
            "checkpoint_step": int(committed_checkpoint_step),
            "validation_index": int(pending["validation_index"]),
            "validation_fraction": float(pending["validation_fraction"]),
            "sample_cursor": int(pending["next_cursor"]),
            "error_penalty": float(pending["error_penalty"]),
        }
    state["pending"] = None


def _reconcile_stage1_pending(
    state: dict[str, Any], *, latest_checkpoint_step: int
) -> str | None:
    """Resolve a Stage-1 write-ahead journal from the durable adapter step."""
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return None
    pending_step = int(pending["checkpoint_step"])
    if latest_checkpoint_step < pending_step:
        raise RuntimeError(
            f"latest checkpoint {latest_checkpoint_step} is older than pending "
            f"Stage-1 checkpoint {pending_step}"
        )
    if latest_checkpoint_step > pending_step:
        _commit_stage1_pending(state)
        state["last_checkpoint_step"] = int(latest_checkpoint_step)
        return "committed"
    state["pending"] = None
    return "retry"


def _reconcile_stage2_pending(
    state: dict[str, Any], *, latest_checkpoint_step: int
) -> str | None:
    """Reconcile a crash window from the durable checkpoint step.

    Returns ``"committed"`` when the adapter proves the update finished,
    ``"retry"`` when no new adapter exists, otherwise ``None``.
    """
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return None
    pending_step = int(pending["checkpoint_step"])
    if latest_checkpoint_step < pending_step:
        raise RuntimeError(
            f"latest checkpoint {latest_checkpoint_step} is older than pending "
            f"Stage-2 checkpoint {pending_step}"
        )
    if latest_checkpoint_step > pending_step:
        _commit_stage2_pending(state, committed_checkpoint_step=latest_checkpoint_step)
        return "committed"
    state["pending"] = None
    return "retry"


def _hard_sample_ids(
    samples: list[InspectionSample], state: Mapping[str, Any], fraction: float
) -> list[str]:
    stats = state.get("sample_stats") or {}

    def key(sample: InspectionSample) -> tuple[float, float, str]:
        sample_id = sample.sample_id or sample.image_path
        values = stats.get(sample_id) or {}
        count = max(1.0, float(values.get("count", 0.0)))
        return (
            float(values.get("priority_sum", 0.0)) / count,
            float(values.get("incorrect_sum", 0.0)) / count,
            sample_id,
        )

    count = max(1, min(len(samples), round(len(samples) * fraction)))
    ranked = sorted(samples, key=key, reverse=True)
    return [sample.sample_id or sample.image_path for sample in ranked[:count]]


async def run_train_command(
    samples: list[InspectionSample],
    validation_pool: list[InspectionSample],
    runtime: RuntimeConfig,
    performance_config: PerformanceRewardConfig,
    stage2_config: Stage2TrainingConfig,
    *,
    stage: int,
    max_steps_per_run: int | None,
    groups_per_step: int,
    rollouts_per_group: int,
    seed: int,
    validation_samples: int | None,
    validation_seed: int,
    validate_every_epochs: int,
    coverage_epochs: int,
    hard_mining_epochs: int,
    hard_fraction: float,
    stage1_stability: Stage1StabilityConfig,
    min_accuracy: float,
) -> tuple[bool, int]:
    """Run or resume one stage and return ``(stage_complete, batches_run)``."""
    if stage not in (1, 2):
        raise SystemExit("training stage must be 1 or 2")
    if rollouts_per_group < 2:
        raise SystemExit("GSPO/GRPO requires train.rollouts_per_group >= 2")
    if groups_per_step < 1 or validate_every_epochs < 1:
        raise SystemExit("groups_per_step and validate_every_epochs must be positive")
    if max_steps_per_run is not None and max_steps_per_run < 1:
        raise SystemExit("max_steps_per_run must be null or positive")
    if coverage_epochs < 1 or hard_mining_epochs < 0:
        raise SystemExit(
            "coverage_epochs must be positive and hard_mining_epochs non-negative"
        )
    if not 0.0 < hard_fraction <= 1.0:
        raise SystemExit("hard_fraction must be within (0, 1]")
    if not samples or not validation_pool:
        raise SystemExit("training and validation datasets must be non-empty")
    invalid_labels = [
        sample.sample_id
        for sample in samples + validation_pool
        if sample.label not in (0, 1)
    ]
    if invalid_labels:
        raise SystemExit(
            "built-in rewards require binary labels for every sample; invalid: "
            + ", ".join(str(value) for value in invalid_labels[:5])
        )
    if not math.isfinite(min_accuracy) or not 0.0 <= min_accuracy <= 1.0:
        raise SystemExit("min_accuracy must be finite and in [0, 1]")
    performance_config.validate()
    stage1_stability.validate()
    stage2_config.validate()
    batches_per_epoch = (len(samples) + groups_per_step - 1) // groups_per_step
    stage2_total_samples = len(samples)
    stage2_total_batches = batches_per_epoch
    stage2_validation_markers = stage2_config.validation_markers(stage2_total_samples)
    planned_hard_samples = (
        max(1, min(len(samples), round(len(samples) * hard_fraction)))
        if hard_mining_epochs
        else 0
    )
    stage1_coverage_samples = len(samples) * coverage_epochs
    stage1_hard_samples = planned_hard_samples * hard_mining_epochs
    stage1_total_samples = stage1_coverage_samples + stage1_hard_samples
    stage1_total_batches = (
        batches_per_epoch * coverage_epochs
        + ((planned_hard_samples + groups_per_step - 1) // groups_per_step)
        * hard_mining_epochs
    )

    model_dir = _model_art_dir(runtime)
    stage1_summary_path = model_dir / STAGE1_SUMMARY_FILE
    stage1_state_path = model_dir / STAGE1_STATE_FILE
    stage2_state_path = model_dir / STAGE2_STATE_FILE
    training_signature = _dataset_signature(samples)
    training_content_signature = _dataset_content_signature(samples)
    validation_content_signature = _dataset_content_signature(validation_pool)
    stage1_summary: dict[str, Any] | None = None
    stage1_state: dict[str, Any] | None = None
    stage2_state: dict[str, Any] | None = None
    if stage == 1:
        if stage2_state_path.exists():
            raise SystemExit(
                "This ART path already contains Stage-2 state. Use train.stage=2 "
                "or train.stage='auto' to resume it, or choose a new paths.art_path "
                "for a fresh Stage 1."
            )
        selected_validation = _select_validation_samples(
            validation_pool,
            count=validation_samples,
            seed=validation_seed,
        )
        if stage1_state_path.is_file():
            stage1_state = _read_json_object(stage1_state_path)
            if stage1_state.get("dataset_signature") != training_signature:
                raise SystemExit(
                    "training dataset/order changed since Stage-1 state was saved"
                )
            saved_content_signature = stage1_state.get("dataset_content_signature")
            if (
                saved_content_signature is not None
                and saved_content_signature != training_content_signature
            ):
                raise SystemExit(
                    "training labels/metadata changed since Stage-1 state was saved"
                )
            saved_validation_signature = stage1_state.get(
                "validation_content_signature"
            )
            if (
                saved_validation_signature is not None
                and saved_validation_signature != validation_content_signature
            ):
                raise SystemExit(
                    "validation dataset changed since Stage-1 state was saved"
                )
            expected_plan = {
                "coverage_epochs": coverage_epochs,
                "hard_mining_epochs": hard_mining_epochs,
                "hard_fraction": hard_fraction,
                "groups_per_step": groups_per_step,
                "rollouts_per_group": rollouts_per_group,
                "seed": seed,
            }
            if stage1_state.get("plan") != expected_plan:
                raise SystemExit(
                    "Stage-1 sampling plan differs from the saved state; restore "
                    "the previous JSON values or use a new paths.art_path"
                )
            stage1_state.setdefault("last_validation", None)
            stage1_state.setdefault("last_validation_step", None)
            stage1_state.setdefault("baseline_validation", None)
            stage1_state.setdefault("baseline_checkpoint_step", None)
            stage1_state.setdefault("best_validation", None)
            stage1_state.setdefault("best_checkpoint_step", None)
            legacy_state = json.loads(json.dumps(stage1_state))
            if _migrate_stage1_selection(stage1_state, model_dir, stage1_stability):
                backup = model_dir / "stage1_state.before_reward_selection.json"
                if not backup.exists():
                    _write_json_atomic(backup, legacy_state)
                print(
                    "Stage-1 selection migrated to accuracy-floor/reward policy: "
                    f"best step={stage1_state.get('best_checkpoint_step')}, "
                    f"accuracy reference={stage1_state['accuracy_reference']:.6f}; "
                    "coverage, optimizer checkpoint and learning rate preserved"
                )
            stage1_state.setdefault("current_learning_rate", runtime.learning_rate)
            stage1_state.setdefault("validation_accuracy_ewma", None)
            stage1_state.setdefault("consecutive_degraded_validations", 0)
            stage1_state.setdefault("validations_since_best", 0)
            stage1_state.setdefault("validation_history", [])
            stage1_state.setdefault("rollback_history", [])
            stage1_state.setdefault("restart_required_after_rollback", False)
            stage1_state.setdefault("validation_pending", None)
            # Schema-3 runs created before durable Stage-1 validation markers
            # can be interrupted after committing a scheduled training batch
            # but before publishing its validation. Recover that exact window.
            completed_batches = int(stage1_state.get("completed_batches", 0))
            last_checkpoint_step = int(stage1_state.get("last_checkpoint_step", 0))
            last_validation_step = stage1_state.get("last_validation_step")
            if (
                completed_batches > 0
                and completed_batches % stage1_stability.validate_every_batches == 0
                and last_checkpoint_step
                != (
                    int(last_validation_step)
                    if last_validation_step is not None
                    else -1
                )
            ):
                stage1_state["validation_pending"] = {
                    "checkpoint_step": last_checkpoint_step,
                    "completed_batches": completed_batches,
                }
            stage1_state["dataset_content_signature"] = training_content_signature
            stage1_state["validation_content_signature"] = validation_content_signature
            saved_validation_ids = stage1_state.get("validation_sample_ids")
            if saved_validation_ids:
                selected_validation = _validation_samples_from_summary(
                    validation_pool,
                    {"validation_sample_ids": saved_validation_ids},
                )
            else:
                stage1_state["validation_sample_ids"] = [
                    sample.sample_id for sample in selected_validation
                ]
            stage1_state["schema_version"] = 3
            _write_json_atomic(stage1_state_path, stage1_state)
        else:
            stage1_state = {
                "schema_version": 3,
                "dataset_signature": training_signature,
                "dataset_content_signature": training_content_signature,
                "validation_content_signature": validation_content_signature,
                "validation_sample_ids": [
                    sample.sample_id for sample in selected_validation
                ],
                "plan": {
                    "coverage_epochs": coverage_epochs,
                    "hard_mining_epochs": hard_mining_epochs,
                    "hard_fraction": hard_fraction,
                    "groups_per_step": groups_per_step,
                    "rollouts_per_group": rollouts_per_group,
                    "seed": seed,
                },
                "phase": "coverage",
                "coverage_cursor": 0,
                "hard_mining_cursor": 0,
                "hard_sample_ids": [],
                "sample_stats": {},
                "completed_batches": 0,
                "last_checkpoint_step": 0,
                "last_validation": None,
                "last_validation_step": None,
                "baseline_validation": None,
                "baseline_checkpoint_step": None,
                "best_validation": None,
                "best_checkpoint_step": None,
                "selection_policy": STAGE1_SELECTION_POLICY,
                "selection_candidates": [],
                "accuracy_reference": 0.0,
                "stability_config": asdict(stage1_stability),
                "current_learning_rate": runtime.learning_rate,
                "validation_accuracy_ewma": None,
                "consecutive_degraded_validations": 0,
                "validations_since_best": 0,
                "validation_history": [],
                "rollback_history": [],
                "restart_required_after_rollback": False,
                "validation_pending": None,
                "pending": None,
            }
            _write_json_atomic(stage1_state_path, stage1_state)
    else:
        stage1_summary = _read_json_object(stage1_summary_path)
        if stage1_summary.get("model_name") != ART_MODEL_NAME:
            raise SystemExit("Stage-1 summary belongs to a different ART model")
        expected_adapter_config = {
            "base_model": str(runtime.model_dir),
            "lora_rank": runtime.lora_rank,
            "lora_alpha": runtime.lora_alpha,
            "lora_dropout": runtime.lora_dropout,
            "lora_target_modules": list(runtime.lora_target_modules),
            "max_sequence_length": runtime.max_sequence_length,
            "packed_sequence_length": runtime.packed_sequence_length,
            "load_in_4bit": runtime.load_in_4bit,
            "load_in_8bit": runtime.load_in_8bit,
            "load_in_16bit": runtime.load_in_16bit,
        }
        if stage1_summary.get("adapter_config") != expected_adapter_config:
            raise SystemExit(
                "Stage-2 base model/LoRA/sequence configuration must match the "
                "Stage-1 summary"
            )
        saved_performance_config = stage1_summary.get("performance_reward_config")
        expected_performance_config = asdict(performance_config)
        if saved_performance_config != expected_performance_config:
            raise SystemExit(
                "Stage-2 performance reward weights must match the Stage-1 summary"
            )
        stage1_metrics = stage1_summary.get("validation_metrics")
        if not isinstance(stage1_metrics, Mapping):
            raise SystemExit("Stage-1 summary has no validation metrics")
        stage2_reference = _stage2_reference(runtime, stage1_summary)
        _export_adapter_snapshot(
            runtime,
            stage=1,
            checkpoint_step=int(stage1_summary["checkpoint_step"]),
            metrics=stage1_metrics,
        )
        selected_validation = _validation_samples_from_summary(
            validation_pool, stage1_summary
        )
        if len(selected_validation) != len(validation_pool):
            raise SystemExit(
                "Stage-2 requires the full validation dataset, but the Stage-1 "
                "summary contains only a subset. Re-evaluate the Stage-1 checkpoint "
                "on the full validation set before starting Stage-2."
            )
        summary_validation_signature = stage1_summary.get(
            "validation_content_signature"
        )
        if (
            summary_validation_signature is not None
            and summary_validation_signature != validation_content_signature
        ):
            raise SystemExit("validation dataset changed after Stage-1 completion")
        baseline_accuracy = float(stage1_summary["classification_accuracy"])
        baseline_reward = float(stage1_metrics["mean_performance_reward"])
        stage2_policy_config = {
            "reward_policy": "tool_calls_fixed_error_penalty_v6",
            "selection_policy": "absolute_accuracy_any_cost_saving_v3",
            "min_accuracy": min_accuracy,
            "training_config": json.loads(json.dumps(asdict(stage2_config))),
            "scale_rewards": False,
            "optimizer_update_policy": "one_step_per_image_batch_v1",
            "advantage_policy": "group_centered_unscaled_v1",
            "kl_policy": "independent_k3_v1",
            "kl_coefficient": float(_stage2_setting("kl_coefficient", 0.02)),
            "reference": stage2_reference,
        }
        if stage2_state_path.is_file():
            saved = _read_json_object(stage2_state_path)
            if int(saved.get("schema_version", 0)) != STAGE2_STATE_VERSION:
                raise SystemExit(
                    "Stage-2 state predates fixed classification-error penalties. "
                    "Run Train/reset_stage2.py before starting the new Stage-2."
                )
            if not _stage2_policy_allows_schedule_change(saved.get("policy_config"), stage2_policy_config):
                raise SystemExit(
                    "Stage-2 policy settings differ from persisted state; "
                    "run Train/reset_stage2.py before restarting with new settings"
                )
            if saved.get("baseline_validation") != dict(stage1_metrics):
                raise SystemExit(
                    "Stage-1 baseline validation changed since Stage-2 started; "
                    "restore the original summary or start a fresh Stage-2"
                )
            stage2_state = saved
            _finish_stage2_selection(runtime, stage2_state, stage2_state_path)
            expected_plan = {
                "groups_per_step": groups_per_step,
                "rollouts_per_group": rollouts_per_group,
                "seed": seed,
            }
            saved_plan = saved.get("plan")
            if saved_plan is not None and saved_plan != expected_plan:
                raise SystemExit("Stage-2 sampling plan differs from persisted state")
            if (
                saved_plan is None
                and int(saved.get("groups_per_step", groups_per_step))
                != groups_per_step
            ):
                raise SystemExit(
                    "train.groups_per_step differs from legacy Stage-2 state"
                )
            if saved.get("dataset_signature") != training_signature:
                raise SystemExit(
                    "training dataset changed since Stage-2 state was saved"
                )
            saved_content_signature = saved.get("dataset_content_signature")
            if (
                saved_content_signature is not None
                and saved_content_signature != training_content_signature
            ):
                raise SystemExit(
                    "training labels/metadata changed since Stage-2 state was saved"
                )
            saved_validation_signature = saved.get("validation_content_signature")
            if (
                saved_validation_signature is not None
                and saved_validation_signature != validation_content_signature
            ):
                raise SystemExit(
                    "validation dataset changed since Stage-2 state was saved"
                )
            saved_cursor = int(stage2_state.get("sample_cursor", 0))
            cursor_derived_batches = (
                saved_cursor + groups_per_step - 1
            ) // groups_per_step
            stage2_state["completed_batches"] = max(
                int(stage2_state.get("completed_batches", 0)),
                cursor_derived_batches,
            )
            stage2_state.setdefault("pending", None)
            stage2_state.setdefault("validation_pending", None)
            stage2_state.setdefault("last_validation", None)
            stage2_state.setdefault("last_validation_step", None)
            stage2_state.setdefault(
                "best_safe_checkpoint_step",
                int(stage1_summary["checkpoint_step"]),
            )
            stage2_state.setdefault(
                "best_safe_validation", stage1_summary.get("validation_metrics")
            )
            stage2_state.setdefault("next_validation_index", 0)
            stage2_state.setdefault("validation_history", [])
            stage2_state.setdefault("complete", False)
            stage2_state["plan"] = expected_plan
            stage2_state["dataset_content_signature"] = training_content_signature
            stage2_state["validation_content_signature"] = validation_content_signature
            stage2_state["baseline_reward"] = baseline_reward
            stage2_state["min_accuracy"] = min_accuracy
            stage2_state["schema_version"] = STAGE2_STATE_VERSION
            _write_json_atomic(stage2_state_path, stage2_state)
        else:
            stage2_state = {
                "schema_version": STAGE2_STATE_VERSION,
                "current_learning_rate": stage2_config.learning_rate,
                "stage1_checkpoint_step": int(stage1_summary["checkpoint_step"]),
                "last_checkpoint_step": int(stage1_summary["checkpoint_step"]),
                "dataset_signature": training_signature,
                "dataset_content_signature": training_content_signature,
                "validation_content_signature": validation_content_signature,
                "plan": {
                    "groups_per_step": groups_per_step,
                    "rollouts_per_group": rollouts_per_group,
                    "seed": seed,
                },
                "sample_cursor": 0,
                "completed_batches": 0,
                "pending": None,
                "validation_pending": None,
                "last_validation": dict(stage1_metrics),
                "last_validation_step": int(stage1_summary["checkpoint_step"]),
                "best_safe_checkpoint_step": int(stage1_summary["checkpoint_step"]),
                "best_safe_validation": stage1_summary.get("validation_metrics"),
                "next_validation_index": 0,
                "validation_history": [],
                "baseline_accuracy": baseline_accuracy,
                "min_accuracy": min_accuracy,
                "baseline_reward": baseline_reward,
                "baseline_validation": dict(stage1_metrics),
                "improvement_achieved": False,
                "policy_config": stage2_policy_config,
                "complete": False,
            }
            _write_json_atomic(stage2_state_path, stage2_state)

    def progress_message(*, next_batch_size: int | None = None) -> str:
        if stage == 1:
            assert stage1_state is not None
            phase = str(stage1_state.get("phase", "coverage"))
            coverage_cursor = min(
                int(stage1_state.get("coverage_cursor", 0)),
                stage1_coverage_samples,
            )
            hard_cursor = min(
                int(stage1_state.get("hard_mining_cursor", 0)),
                stage1_hard_samples,
            )
            if phase == "coverage":
                processed_samples = coverage_cursor
                phase_detail = f"coverage {coverage_cursor}/{stage1_coverage_samples}"
            elif phase == "hard_mining":
                processed_samples = stage1_coverage_samples + hard_cursor
                phase_detail = f"hard_mining {hard_cursor}/{stage1_hard_samples}"
            else:
                processed_samples = stage1_total_samples
                phase_detail = "complete"
            state = stage1_state
            total_samples = stage1_total_samples
            total_batches = stage1_total_batches
        else:
            assert stage2_state is not None
            processed_samples = min(
                int(stage2_state.get("sample_cursor", 0)), stage2_total_samples
            )
            pending_validation = stage2_state.get("validation_pending")
            next_validation_cursor = (
                int(pending_validation["sample_cursor"])
                if isinstance(pending_validation, dict)
                else next((point for point in stage2_validation_markers if point > processed_samples),
                          stage2_validation_markers[-1])
            )
            phase_detail = (
                f"fixed_error_penalty={stage2_config.error_penalty:.4f}, "
                f"next_validation={next_validation_cursor}"
            )
            state = stage2_state
            total_samples = stage2_total_samples
            total_batches = stage2_total_batches
        completed_batches = min(int(state.get("completed_batches", 0)), total_batches)
        percentage = 100.0 * processed_samples / max(1, total_samples)
        upcoming = (
            f", next_batch_samples={next_batch_size}"
            if next_batch_size is not None
            else ""
        )
        return (
            f"[Stage-{stage} progress] samples={processed_samples}/{total_samples} "
            f"({percentage:.2f}%), batches={completed_batches}/{total_batches}, "
            f"{phase_detail}{upcoming}"
        )

    if stage == 2 and bool((stage2_state or {}).get("complete", False)):
        completed_metrics = (stage2_state or {}).get("final_validation")
        if not isinstance(completed_metrics, Mapping):
            completed_metrics = (stage2_state or {}).get("last_validation")
        if not isinstance(completed_metrics, Mapping):
            raise RuntimeError("completed Stage-2 state has no validation metrics")
        _export_adapter_snapshot(
            runtime,
            stage=2,
            checkpoint_step=int((stage2_state or {})["last_checkpoint_step"]),
            metrics=completed_metrics,
            selection=_stage2_selection_summary(stage2_state),
        )
        print(progress_message())
        print(f"Stage-2 is already complete: {stage2_state_path}")
        return True, 0

    print(progress_message())

    art, backend, model = await _register_model(runtime)
    try:
        initial_step = await model.get_step()
        if stage == 2:
            assert stage1_summary is not None
            stage1_checkpoint_step = int(stage1_summary["checkpoint_step"])
            if initial_step < stage1_checkpoint_step:
                raise SystemExit(
                    f"ART latest checkpoint {initial_step} is older than the Stage-1 "
                    f"checkpoint {stage1_checkpoint_step}"
                )
            if stage2_state_path.is_file():
                saved_state_step = int(
                    _read_json_object(stage2_state_path).get("last_checkpoint_step", 0)
                )
                if initial_step < saved_state_step:
                    raise SystemExit(
                        f"ART latest checkpoint {initial_step} is older than persisted "
                        f"Stage-2 state step {saved_state_step}"
                    )
            checkpoint_dir = model_dir / "checkpoints" / f"{stage1_checkpoint_step:04d}"
            if not checkpoint_dir.is_dir():
                raise SystemExit(
                    f"Stage-1 checkpoint directory not found: {checkpoint_dir}"
                )
        else:
            stage1_checkpoint_step = -1
        print(
            f"ART LocalBackend ready: {model.inference_base_url} "
            f"model={model.get_inference_name()} step={initial_step} stage={stage}"
        )
        last_evaluation: dict[str, float] | None = None
        last_evaluation_step: int | None = None
        run_batches = 0
        stage1_complete = False

        def record_stage1_selection(
            evaluation: Mapping[str, Any], evaluation_step: int
        ) -> bool:
            """Persist the latest validation and update the best checkpoint."""
            assert stage1_state is not None
            normalized = {
                str(key): float(value)
                for key, value in evaluation.items()
                if isinstance(value, (int, float))
            }
            candidates = [
                point
                for point in stage1_state.get("selection_candidates", [])
                if int(point["checkpoint_step"]) != evaluation_step
            ]
            candidates.append({**normalized, "checkpoint_step": int(evaluation_step)})
            improved = _select_stage1_candidates(
                stage1_state, candidates, stage1_stability
            )
            stage1_state.update(
                {
                    "last_validation": normalized,
                    "last_validation_step": int(evaluation_step),
                }
            )
            if improved:
                selected = stage1_state["best_validation"]
                print(
                    "Stage-1 best checkpoint updated: "
                    f"step={stage1_state['best_checkpoint_step']}, "
                    f"accuracy={selected['classification_accuracy']:.4f}, "
                    f"reward={selected['mean_performance_reward']:.4f}, "
                    f"accuracy floor={stage1_state['accuracy_reference'] - stage1_stability.accuracy_drop_tolerance:.4f}"
                )
            _write_json_atomic(stage1_state_path, stage1_state)
            return improved

        def handle_stage1_validation(
            evaluation: Mapping[str, Any], evaluation_step: int
        ) -> bool:
            """Record validation and promote the best full state after persistent degradation."""
            assert stage1_state is not None
            improved = record_stage1_selection(evaluation, evaluation_step)
            # Raising the floor may select an older candidate. That does not
            # make the current rollout a reward improvement.
            improved = (
                improved and stage1_state["best_checkpoint_step"] == evaluation_step
            )
            rollback = _observe_stage1_stability(
                stage1_state,
                evaluation,
                evaluation_step,
                stage1_stability,
                improved=improved,
            )
            # The evaluation and its Pareto record are now durable. Clearing
            # this marker prevents a normal restart from repeating it.
            stage1_state["validation_pending"] = None
            if not rollback:
                _write_json_atomic(stage1_state_path, stage1_state)
                return False
            source_step = int(stage1_state["best_checkpoint_step"])
            best = stage1_state.get("best_validation")
            if not isinstance(best, Mapping):
                raise RuntimeError("Stage-1 rollback has no persisted best validation")
            rollback_step = _promote_checkpoint(
                runtime, source_step=source_step, current_step=evaluation_step
            )
            old_lr = float(
                stage1_state.get("current_learning_rate", runtime.learning_rate)
            )
            new_lr = max(
                stage1_stability.min_learning_rate,
                old_lr * stage1_stability.learning_rate_decay,
            )
            best_metrics = {
                str(key): float(value)
                for key, value in best.items()
                if isinstance(value, (int, float))
            }
            rollback_history = list(stage1_state.get("rollback_history") or [])
            rollback_history.append(
                {
                    "rejected_checkpoint_step": int(evaluation_step),
                    "source_checkpoint_step": source_step,
                    "promoted_checkpoint_step": rollback_step,
                    "old_learning_rate": old_lr,
                    "new_learning_rate": new_lr,
                    "coverage_cursor": int(stage1_state.get("coverage_cursor", 0)),
                    "hard_mining_cursor": int(
                        stage1_state.get("hard_mining_cursor", 0)
                    ),
                }
            )
            stage1_state.update(
                {
                    "last_checkpoint_step": rollback_step,
                    "last_validation": best_metrics,
                    "last_validation_step": rollback_step,
                    "best_checkpoint_step": rollback_step,
                    "best_validation": best_metrics,
                    "rollback_source_checkpoint_step": source_step,
                    "current_learning_rate": new_lr,
                    "validation_accuracy_ewma": best_metrics["classification_accuracy"],
                    "consecutive_degraded_validations": 0,
                    "validations_since_best": 0,
                    "rollback_history": rollback_history,
                    "restart_required_after_rollback": True,
                }
            )
            _reset_stage1_stability(stage1_state)
            _replace_stage1_candidate_step(stage1_state, source_step, rollback_step)
            _write_json_atomic(stage1_state_path, stage1_state)
            print(
                "Stage-1 persistent degradation confirmed: rejected step "
                f"{evaluation_step}, restored full checkpoint {source_step} as "
                f"step {rollback_step}, learning rate {old_lr:.3g} -> {new_lr:.3g}. "
                "Coverage cursors were preserved; training will continue with unseen samples."
            )
            return True

        async def complete_stage2_validation(
            marker: Mapping[str, Any],
        ) -> tuple[dict[str, float], int]:
            assert stage2_state is not None
            marker_step = int(marker["checkpoint_step"])
            current_step = int(await model.get_step())
            if current_step != marker_step:
                raise RuntimeError(
                    "Stage-2 validation marker/checkpoint mismatch: "
                    f"marker={marker_step}, latest={current_step}"
                )
            accuracy_floor = float(stage2_state["min_accuracy"])
            evaluation, evaluation_step = await _evaluate_and_record(
                art, model, selected_validation, runtime, performance_config,
                stage=2, event_name=f"stage2-cursor-{marker['sample_cursor']}",
                point_metadata={"sample_cursor": int(marker["sample_cursor"]), "validation_scope": "full"},
            )
            is_safe = float(evaluation["classification_accuracy"]) >= accuracy_floor - 1e-12
            stage2_state.setdefault("validation_history", []).append({
                "checkpoint_step": evaluation_step,
                "sample_cursor": int(marker["sample_cursor"]),
                "validation_fraction": float(marker["validation_fraction"]),
                "validation_scope": "full", "safe": is_safe,
                "classification_accuracy": evaluation["classification_accuracy"],
                "mean_tool_calls": evaluation["mean_tool_calls"],
                "mean_performance_reward": evaluation["mean_performance_reward"],
            })
            best_step = int(stage2_state["best_safe_checkpoint_step"])
            best_evaluation = stage2_state.get("best_safe_validation")
            if not isinstance(best_evaluation, Mapping):
                raise RuntimeError(
                    "Stage-2 has no full-validation model selection baseline"
                )
            if _stage2_safe_candidate_is_better(
                evaluation,
                best_evaluation,
                baseline=stage2_state["baseline_validation"],
                min_accuracy=accuracy_floor,
            ):
                best_step = evaluation_step
                best_evaluation = evaluation
                stage2_state["improvement_achieved"] = True
            stage2_update = {
                "last_checkpoint_step": evaluation_step,
                "last_validation": evaluation,
                "last_validation_step": evaluation_step,
                "validation_pending": None,
                "next_validation_index": sum(
                    point <= int(marker["sample_cursor"]) for point in stage2_validation_markers
                ),
                "best_safe_checkpoint_step": best_step,
                "best_safe_validation": best_evaluation,
            }
            stage2_state.update(stage2_update)
            if float(marker["validation_fraction"]) == 1.0:
                selected_source_step = int(stage2_state["best_safe_checkpoint_step"])
                selected_metrics = {
                    str(key): float(value)
                    for key, value in stage2_state["best_safe_validation"].items()
                    if isinstance(value, (int, float))
                }
                selected_step = (
                    evaluation_step + 1
                    if selected_source_step != evaluation_step
                    else evaluation_step
                )
                # Journal final selection before copying weights, just as for
                # rollback: interruption must not strand a newer checkpoint
                # beside an older pending validation marker.
                stage2_state["selection_pending"] = {
                    "source_checkpoint_step": selected_source_step,
                    "rejected_checkpoint_step": evaluation_step,
                    "target_checkpoint_step": selected_step,
                    "state_updates": {
                        "selected_source_checkpoint_step": selected_source_step,
                        "last_checkpoint_step": selected_step,
                        "last_validation": selected_metrics,
                        "last_validation_step": selected_step,
                        "best_safe_checkpoint_step": selected_step,
                        "best_safe_validation": selected_metrics,
                        "pending": None,
                        "validation_pending": None,
                        "complete": True,
                        "completed_at": datetime.now(UTC).isoformat(),
                        "completion_reason": "single_epoch_complete",
                        "outcome": "improved"
                        if stage2_state["improvement_achieved"]
                        else "no_improvement",
                        "final_validation": selected_metrics,
                    },
                }
                _write_json_atomic(stage2_state_path, stage2_state)
                _finish_stage2_selection(runtime, stage2_state, stage2_state_path)
                print(
                    "Stage-2 one-epoch schedule complete: selected best safe "
                    f"checkpoint {selected_source_step} as latest step {selected_step}."
                )
                return selected_metrics, selected_step
            _write_json_atomic(stage2_state_path, stage2_state)
            print(
                f"Stage-2 full validation at {100 * float(marker['validation_fraction']):.0f}%: "
                f"accuracy={evaluation['classification_accuracy']:.2%}, "
                f"tools={evaluation['mean_tool_calls']:.4f}, "
                f"selected_improvement={stage2_state['improvement_achieved']}."
            )
            return evaluation, evaluation_step

        if stage == 1:
            assert stage1_state is not None
            saved_evaluation = stage1_state.get("last_validation")
            if isinstance(saved_evaluation, dict):
                last_evaluation = {
                    str(key): float(value)
                    for key, value in saved_evaluation.items()
                    if isinstance(value, (int, float))
                }
                saved_step = stage1_state.get("last_validation_step")
                last_evaluation_step = (
                    int(saved_step) if saved_step is not None else None
                )
            has_pending = isinstance(stage1_state.get("pending"), dict)
            saved_state_step = int(stage1_state.get("last_checkpoint_step", 0))
            if not has_pending and initial_step != saved_state_step:
                raise RuntimeError(
                    "Stage-1 checkpoint/state mismatch without a pending batch: "
                    f"checkpoint={initial_step}, state={saved_state_step}"
                )
            reconciliation = _reconcile_stage1_pending(
                stage1_state, latest_checkpoint_step=initial_step
            )
            if reconciliation is not None:
                _write_json_atomic(stage1_state_path, stage1_state)
                print(
                    "Stage-1 pending batch reconciliation: "
                    f"{reconciliation} at checkpoint {initial_step}"
                )
            if bool(stage1_state.get("restart_required_after_rollback", False)):
                stage1_state["restart_required_after_rollback"] = False
                _write_json_atomic(stage1_state_path, stage1_state)
                print(
                    "Stage-1 rollback checkpoint is resident; continuing from the "
                    "preserved coverage cursor with the reduced learning rate."
                )
            if not isinstance(stage1_state.get("baseline_validation"), Mapping):
                baseline_evaluation, baseline_step = await _evaluate_and_record(
                    art,
                    model,
                    selected_validation,
                    runtime,
                    performance_config,
                    stage=1,
                    event_name="stage1-baseline",
                )
                # A legacy run may already contain optimizer progress. Preserve
                # it and label the measurement as a resume baseline.
                baseline_origin = "base" if baseline_step == 0 else "resume"
                stage1_state.update(
                    {
                        "baseline_validation": baseline_evaluation,
                        "baseline_checkpoint_step": baseline_step,
                    }
                )
                record_stage1_selection(baseline_evaluation, baseline_step)
                last_evaluation = baseline_evaluation
                last_evaluation_step = baseline_step
                print(
                    f"Stage-1 {baseline_origin} baseline recorded at step "
                    f"{baseline_step}"
                )
            validation_marker = stage1_state.get("validation_pending")
            if isinstance(validation_marker, dict):
                expected_step = int(validation_marker["checkpoint_step"])
                resident_step = int(await model.get_step())
                if resident_step != expected_step:
                    raise RuntimeError(
                        "pending Stage-1 validation checkpoint mismatch: "
                        f"resident={resident_step}, expected={expected_step}"
                    )
                print(
                    "Completing pending Stage-1 scheduled full validation before "
                    "the next training batch."
                )
                last_evaluation, last_evaluation_step = await _evaluate_and_record(
                    art,
                    model,
                    selected_validation,
                    runtime,
                    performance_config,
                    stage=1,
                    event_name="stage1",
                )
                if handle_stage1_validation(last_evaluation, last_evaluation_step):
                    return False, run_batches
        else:
            assert stage2_state is not None
            saved_evaluation = stage2_state.get("last_validation")
            if isinstance(saved_evaluation, dict):
                last_evaluation = {
                    str(key): float(value)
                    for key, value in saved_evaluation.items()
                    if isinstance(value, (int, float))
                }
                saved_step = stage2_state.get("last_validation_step")
                last_evaluation_step = (
                    int(saved_step) if saved_step is not None else None
                )
            has_pending = isinstance(stage2_state.get("pending"), dict)
            saved_state_step = int(stage2_state.get("last_checkpoint_step", 0))
            if not has_pending and initial_step != saved_state_step:
                raise RuntimeError(
                    "Stage-2 checkpoint/state mismatch without a pending batch: "
                    f"checkpoint={initial_step}, state={saved_state_step}"
                )
            reconciliation = _reconcile_stage2_pending(
                stage2_state, latest_checkpoint_step=initial_step
            )
            if reconciliation is not None:
                _write_json_atomic(stage2_state_path, stage2_state)
                print(
                    "Stage-2 pending batch reconciliation: "
                    f"{reconciliation} at checkpoint {initial_step}"
                )
            if stage2_state["policy_config"] != stage2_policy_config:
                schedule_backup = stage2_state_path.with_name(
                    f"stage2_state.before_validation_schedule-{uuid.uuid4().hex[:8]}.json"
                )
                _write_json_atomic(schedule_backup, stage2_state)
                _migrate_stage2_validation_schedule(
                    stage2_state, stage2_policy_config, total_samples=stage2_total_samples,
                )
                _write_json_atomic(stage2_state_path, stage2_state)
                print("Stage-2 validation schedule updated; checkpoint and training progress preserved.")
            validation_marker = stage2_state.get("validation_pending")
            if isinstance(validation_marker, dict):
                print(
                    "Completing pending Stage-2 scheduled full validation before "
                    "the next training batch."
                )
                (
                    last_evaluation,
                    last_evaluation_step,
                ) = await complete_stage2_validation(validation_marker)

        while True:
            if stage == 2 and bool((stage2_state or {}).get("complete", False)):
                break
            if max_steps_per_run is not None and run_batches >= max_steps_per_run:
                print(
                    f"run limit reached after {run_batches} batches; state saved at "
                    f"{stage1_state_path if stage == 1 else stage2_state_path}"
                )
                break
            current_step = await model.get_step()
            if stage == 1:
                assert stage1_state is not None
                phase = str(stage1_state.get("phase", "coverage"))
                if phase == "coverage":
                    phase_pool = samples
                    phase_epochs = coverage_epochs
                    cursor_key = "coverage_cursor"
                    phase_seed = seed
                elif phase == "hard_mining":
                    by_id = {
                        sample.sample_id or sample.image_path: sample
                        for sample in samples
                    }
                    phase_pool = [
                        by_id[sample_id]
                        for sample_id in stage1_state.get("hard_sample_ids", [])
                    ]
                    phase_epochs = hard_mining_epochs
                    cursor_key = "hard_mining_cursor"
                    phase_seed = seed + 1_000_000
                elif phase == "complete":
                    stage1_complete = True
                    break
                else:
                    raise RuntimeError(f"unknown Stage-1 phase: {phase}")

                cursor = int(stage1_state.get(cursor_key, 0))
                phase_total = len(phase_pool) * phase_epochs
                if cursor >= phase_total:
                    if phase == "coverage" and hard_mining_epochs > 0:
                        stage1_state["hard_sample_ids"] = _hard_sample_ids(
                            samples, stage1_state, hard_fraction
                        )
                        stage1_state["phase"] = "hard_mining"
                        _write_json_atomic(stage1_state_path, stage1_state)
                        print(progress_message())
                        print(
                            "Stage-1-1 coverage complete; Stage-1-2 selected "
                            f"{len(stage1_state['hard_sample_ids'])} hard samples "
                            "from saved rollout outcomes"
                        )
                        continue
                    stage1_state["phase"] = "complete"
                    _write_json_atomic(stage1_state_path, stage1_state)
                    stage1_complete = True
                    print(progress_message())
                    break

                epoch = cursor // len(phase_pool)
                offset = cursor % len(phase_pool)
                epoch_order = _stratified_epoch(
                    phase_pool, seed=phase_seed, epoch=epoch
                )
                take = min(groups_per_step, len(phase_pool) - offset)
                batch_samples = epoch_order[offset : offset + take]
                next_cursor = cursor + len(batch_samples)
                epoch_finished = next_cursor % len(phase_pool) == 0
                completed_epoch = next_cursor // len(phase_pool)

                def reward_function(sample, prediction, rollout_metrics):
                    return performance_reward(
                        sample,
                        prediction,
                        rollout_metrics,
                        config=performance_config,
                    )

            else:
                assert stage2_state is not None
                stage2_cursor = int(stage2_state.get("sample_cursor", 0))
                if stage2_cursor >= stage2_total_samples:
                    break
                validation_index = int(stage2_state.get("next_validation_index", 0))
                if validation_index >= len(stage2_validation_markers):
                    raise RuntimeError(
                        "Stage-2 exhausted validation markers before the epoch ended"
                    )
                next_validation_cursor = stage2_validation_markers[validation_index]
                def reward_function(
                    sample, prediction, rollout_metrics, *, error_penalty=stage2_config.error_penalty,
                ):
                    return stage2_reward(
                        sample, prediction, rollout_metrics,
                        performance_config=performance_config,
                        error_penalty=error_penalty, hard_limit=runtime.tool_call_limit,
                    )

                epoch_order = _stratified_epoch(
                    samples,
                    seed=seed + 2_000_000,
                    epoch=0,
                )
                take = min(
                    groups_per_step,
                    len(samples) - stage2_cursor,
                    next_validation_cursor - stage2_cursor,
                )
                batch_samples = epoch_order[stage2_cursor : stage2_cursor + take]
                next_stage2_cursor = stage2_cursor + len(batch_samples)
                validation_due = next_stage2_cursor == next_validation_cursor
                epoch_finished = False
                completed_epoch = 0
            print(progress_message(next_batch_size=len(batch_samples)))
            groups = await _gather_groups(
                art,
                model,
                batch_samples,
                runtime,
                reward_function,
                rollouts_per_group=rollouts_per_group,
            )
            if len(groups) != len(batch_samples):
                raise RuntimeError(
                    "rollout group count does not match the scheduled training batch"
                )
            try:
                _raise_on_rollout_infrastructure_errors(groups)
            except RuntimeError as infrastructure_error:
                active_state = stage1_state if stage == 1 else stage2_state
                active_state_path = (
                    stage1_state_path if stage == 1 else stage2_state_path
                )
                assert active_state is not None
                raise _schedule_rollout_infrastructure_restart(
                    active_state,
                    active_state_path,
                    infrastructure_error,
                    max_steps_per_run=max_steps_per_run,
                    run_batches=run_batches,
                ) from infrastructure_error
            active_state = stage1_state if stage == 1 else stage2_state
            active_state_path = stage1_state_path if stage == 1 else stage2_state_path
            assert active_state is not None
            if active_state.pop("rollout_infrastructure_restart_count", 0):
                active_state.pop("last_rollout_infrastructure_error", None)
                _write_json_atomic(active_state_path, active_state)
            if stage == 1:
                assert stage1_state is not None
                sample_updates = {
                    (sample.sample_id or sample.image_path): _group_learning_value(
                        group
                    )
                    for sample, group in zip(batch_samples, groups, strict=True)
                }
                stage1_state["pending"] = {
                    "phase": phase,
                    "checkpoint_step": current_step,
                    "sample_ids": [sample.sample_id for sample in batch_samples],
                    "next_cursor": next_cursor,
                    "sample_updates": sample_updates,
                }
                _write_json_atomic(stage1_state_path, stage1_state)
                stage2_pending = None
            else:
                assert stage2_state is not None
                stage2_pending = {
                    "checkpoint_step": current_step,
                    "sample_ids": [sample.sample_id for sample in batch_samples],
                    "next_cursor": next_stage2_cursor,
                    "validation_due": validation_due,
                    "validation_index": validation_index,
                    "validation_fraction": next_stage2_cursor / stage2_total_samples,
                    "error_penalty": stage2_config.error_penalty,
                }
            trainable = [
                group
                for group in groups
                if len(group.trajectories) >= 2
                and len({trajectory.reward for trajectory in group.trajectories}) > 1
            ]
            rollout_metrics = _stage2_rollout_metrics(groups) if stage == 2 else {}
            if not trainable:
                _append_scalar_metrics(
                    runtime,
                    split="train",
                    metrics={
                        "data/no_reward_variance_step": 1.0,
                        **rollout_metrics,
                    },
                    step=current_step,
                )
                print(
                    f"step {current_step}: no group had reward variance; "
                    "GSPO/GRPO update skipped"
                )
                if stage == 2:
                    assert stage2_state is not None and stage2_pending is not None
                    # No optimizer side effect exists. Commit the cursor and
                    # optional validation marker in one atomic state write.
                    stage2_state["pending"] = stage2_pending
                    _commit_stage2_pending(
                        stage2_state, committed_checkpoint_step=current_step
                    )
                    _write_json_atomic(stage2_state_path, stage2_state)
            else:
                if stage == 2:
                    assert stage2_state is not None and stage2_pending is not None
                    # Write-ahead journal: from here until cursor commit, the
                    # adapter checkpoint is the source of truth on restart.
                    stage2_state["pending"] = stage2_pending
                    _write_json_atomic(stage2_state_path, stage2_state)
                try:
                    with (
                        stage2_backend.stage2_training_scope(
                            reference_adapter_path=stage2_reference["adapter_path"],
                            kl_coefficient=stage2_policy_config["kl_coefficient"],
                        )
                        if stage == 2
                        else nullcontext()
                    ):
                        result = await backend.train(
                            model,
                            trainable,
                            learning_rate=(
                                float(
                                    stage1_state.get(
                                        "current_learning_rate", runtime.learning_rate
                                    )
                                )
                                if stage == 1 and stage1_state is not None
                                else float(stage2_state["current_learning_rate"])
                            ),
                            loss_fn="ppo",
                            importance_sampling_level=runtime.importance_sampling_level,
                            epsilon=runtime.ppo_epsilon,
                            epsilon_high=runtime.ppo_epsilon_high,
                            scale_rewards=(
                                runtime.scale_rewards
                                if stage == 1
                                else bool(_stage2_setting("scale_rewards", False))
                            ),
                            logprob_calculation_chunk_size=runtime.logprob_chunk_size,
                            # ART packs/compacts one sequence at a time for 16 GB VRAM.
                            packed_sequence_length=runtime.packed_sequence_length,
                            save_checkpoint=True,
                            verbose=True,
                        )
                except Exception as training_error:
                    if stage != 2 or not _is_retryable_training_runtime_error(
                        training_error
                    ):
                        raise
                    assert stage2_state is not None
                    raise _schedule_training_runtime_restart(
                        stage2_state,
                        stage2_state_path,
                        training_error,
                        runtime=runtime,
                        max_steps_per_run=max_steps_per_run,
                        run_batches=run_batches,
                    ) from training_error
                if stage == 2 and (
                    result.metrics.get("data/step_num_gradient_steps") != 1.0
                    or result.metrics.get("train/raw_advantages") != 1.0
                ):
                    raise RuntimeError(
                        "Stage-2 backend controls did not run: expected one optimizer "
                        "update with unscaled advantages; pending batch was retained"
                    )
                if result.step <= current_step:
                    raise RuntimeError(
                        f"Stage-{stage} optimizer returned no newer checkpoint; "
                        "leaving the write-ahead journal pending for a safe retry"
                    )
                await _save_training_state(backend, model, runtime, result.step)
                if stage == 2:
                    assert stage2_state is not None
                    # Reset retries only after an update and its optimizer state
                    # are safely saved; successful rollout alone is insufficient.
                    stage2_state.pop("training_runtime_restart_count", None)
                    stage2_state.pop("last_training_runtime_error", None)
                    # Commit data progress before non-essential metric logging;
                    # a logging failure must never repeat a weight update.
                    _commit_stage2_pending(
                        stage2_state, committed_checkpoint_step=result.step
                    )
                    _write_json_atomic(stage2_state_path, stage2_state)
                _append_scalar_metrics(
                    runtime,
                    split="train",
                    metrics={**result.metrics, **rollout_metrics},
                    step=result.step,
                )
                # LocalBackend saved and hot-loaded the step-qualified LoRA with
                # load_inplace=true. The resident 8B base model was not restarted.
                print(
                    f"step {result.step}: adapter={result.checkpoint_path} "
                    f"live_model={model.get_inference_name()}"
                )
            run_batches += 1
            if stage == 1:
                assert stage1_state is not None
                _commit_stage1_pending(stage1_state)
                stage1_state["last_checkpoint_step"] = await model.get_step()
                _write_json_atomic(stage1_state_path, stage1_state)
                completed_batches = int(stage1_state.get("completed_batches", 0))
                should_validate = (
                    completed_batches % stage1_stability.validate_every_batches == 0
                    or (epoch_finished and completed_epoch % validate_every_epochs == 0)
                )
                if should_validate:
                    stage1_state["validation_pending"] = {
                        "checkpoint_step": int(stage1_state["last_checkpoint_step"]),
                        "completed_batches": completed_batches,
                    }
                    _write_json_atomic(stage1_state_path, stage1_state)
            else:
                # Cursor/checkpoint commit happened transactionally above.
                # A scheduled marker remains durable until its full validation
                # and performance guard are both recorded.
                assert stage2_state is not None
                should_validate = isinstance(
                    stage2_state.get("validation_pending"), dict
                )
            _prune_checkpoints(runtime, int(await model.get_step()))
            print(progress_message())
            if not should_validate:
                continue
            if stage == 2:
                validation_marker = stage2_state.get("validation_pending")
                assert isinstance(validation_marker, dict)
                (
                    last_evaluation,
                    last_evaluation_step,
                ) = await complete_stage2_validation(validation_marker)
                if bool(stage2_state.get("complete", False)):
                    break
                continue
            last_evaluation, last_evaluation_step = await _evaluate_and_record(
                art,
                model,
                selected_validation,
                runtime,
                performance_config,
                stage=1,
                event_name="stage1",
            )
            if handle_stage1_validation(last_evaluation, last_evaluation_step):
                return False, run_batches

        if stage == 1 and not stage1_complete:
            # A user-configured per-run cap is a clean pause, not completion.
            return False, run_batches
        if stage == 2:
            assert stage2_state is not None
            if not bool(stage2_state.get("complete", False)):
                if int(stage2_state.get("sample_cursor", 0)) < stage2_total_samples:
                    return False, run_batches
                raise RuntimeError(
                    "Stage-2 reached the end of its epoch without the scheduled "
                    "100% full validation marker"
                )
        if stage == 2:
            # Final selection may promote an older checkpoint. Its matching full-validation metrics are
            # already durable; the live model can still hold the rejected or
            # unselected weights until the next process starts.
            final_checkpoint_step = int(stage2_state["last_checkpoint_step"])
        else:
            final_checkpoint_step = int(await model.get_step())
        if last_evaluation is None or last_evaluation_step != final_checkpoint_step:
            last_evaluation, last_evaluation_step = await _evaluate_and_record(
                art,
                model,
                selected_validation,
                runtime,
                performance_config,
                stage=stage,
                event_name=f"stage{stage}-final",
            )
            if stage == 1:
                assert stage1_state is not None
                if handle_stage1_validation(last_evaluation, last_evaluation_step):
                    return False, run_batches
            else:
                assert stage2_state is not None
                stage2_state.update(
                    {
                        "last_checkpoint_step": last_evaluation_step,
                        "last_validation": last_evaluation,
                        "last_validation_step": last_evaluation_step,
                    }
                )
                _write_json_atomic(stage2_state_path, stage2_state)
        if stage == 1:
            assert stage1_state is not None
            current_final_step = int(await model.get_step())
            best_step = int(stage1_state["best_checkpoint_step"])
            best_validation = stage1_state.get("best_validation")
            if not isinstance(best_validation, Mapping):
                raise RuntimeError("Stage-1 completed without a best validation")
            final_step = _promote_checkpoint(
                runtime,
                source_step=best_step,
                current_step=current_final_step,
            )
            last_evaluation = {
                str(key): float(value)
                for key, value in best_validation.items()
                if isinstance(value, (int, float))
            }
            last_evaluation_step = final_step
            stage1_state.update(
                {
                    "selected_source_checkpoint_step": best_step,
                    "last_checkpoint_step": final_step,
                    "last_validation": last_evaluation,
                    "last_validation_step": final_step,
                    "best_checkpoint_step": final_step,
                    "best_validation": last_evaluation,
                }
            )
            _replace_stage1_candidate_step(stage1_state, best_step, final_step)
            _write_json_atomic(stage1_state_path, stage1_state)
            summary = {
                "schema_version": 1,
                "created_at": datetime.now(UTC).isoformat(),
                "project": ART_PROJECT,
                "model_name": ART_MODEL_NAME,
                "art_path": str(runtime.art_path),
                "checkpoint_step": final_step,
                "checkpoint_path": str(model_dir / "checkpoints" / f"{final_step:04d}"),
                "adapter_config": {
                    "base_model": str(runtime.model_dir),
                    "lora_rank": runtime.lora_rank,
                    "lora_alpha": runtime.lora_alpha,
                    "lora_dropout": runtime.lora_dropout,
                    "lora_target_modules": list(runtime.lora_target_modules),
                    "max_sequence_length": runtime.max_sequence_length,
                    "packed_sequence_length": runtime.packed_sequence_length,
                    "load_in_4bit": runtime.load_in_4bit,
                    "load_in_8bit": runtime.load_in_8bit,
                    "load_in_16bit": runtime.load_in_16bit,
                },
                "classification_accuracy": last_evaluation["classification_accuracy"],
                "validation_metrics": last_evaluation,
                "baseline_checkpoint_step": stage1_state.get(
                    "baseline_checkpoint_step"
                ),
                "baseline_validation_metrics": stage1_state.get("baseline_validation"),
                "validation_sample_ids": [
                    sample.sample_id for sample in selected_validation
                ],
                "validation_content_signature": validation_content_signature,
                "validation_is_full_dataset": len(selected_validation)
                == len(validation_pool),
                "stage1_sampling": stage1_state.get("plan") if stage1_state else {},
                "algorithm": {
                    "loss_fn": "ppo",
                    "importance_sampling_level": runtime.importance_sampling_level,
                    "name": (
                        "gspo"
                        if runtime.importance_sampling_level == "sequence"
                        else "grpo"
                    ),
                    "epsilon": runtime.ppo_epsilon,
                    "epsilon_high": runtime.ppo_epsilon_high,
                    "scale_rewards": runtime.scale_rewards,
                },
                "performance_reward_config": asdict(performance_config),
            }
            _write_json_atomic(stage1_summary_path, summary)
            _export_adapter_snapshot(
                runtime,
                stage=1,
                checkpoint_step=final_step,
                metrics=last_evaluation,
            )
            print(f"Stage-1 summary saved: {stage1_summary_path}")
        else:
            assert stage2_state is not None and last_evaluation is not None
            _export_adapter_snapshot(
                runtime,
                stage=2,
                checkpoint_step=int(stage2_state["last_checkpoint_step"]),
                metrics=last_evaluation,
                selection=_stage2_selection_summary(stage2_state),
            )
            outcome = (
                "improved"
                if stage2_state["improvement_achieved"]
                else "no improvement; retained Stage-1 weights"
            )
            print(f"Stage-2 complete ({outcome}): {stage2_state_path}")
    finally:
        await _close_training_backend(backend)
    return True, run_batches


TRAIN_CONFIG_KEYS: dict[str, set[str]] = {
    "run": {"command"},
    "paths": {
        "model_dir",
        "sft_adapter_dir",
        "art_path",
        "train_dataset",
        "validation_dataset",
    },
    "runtime": {"port", "max_sequence_length"},
    "vllm": {
        "gpu_memory_utilization",
        "max_num_seqs",
        "quantization",
        "load_format",
        "kv_cache_dtype",
        "compute_dtype",
        "enforce_eager",
        "enable_sleep_mode",
        "enable_prefix_caching",
        "min_pixels",
        "max_pixels",
    },
    "lora": {
        "rank",
        "alpha",
        "dropout",
        "target_modules",
        "random_state",
        "load_in_4bit",
        "load_in_8bit",
        "load_in_16bit",
    },
    "trainer": {
        "learning_rate",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "num_generations",
        "generation_batch_size",
        "gradient_checkpointing",
        "optimizer",
        "max_grad_norm",
        "bf16",
        "fp16",
        "logprob_chunk_size",
        "packed_sequence_length",
        "adaptive_packing_alignment",
        "max_safe_packed_sequence_length",
        "cold_restart_vllm_vision_patch_threshold",
        "checkpoint_keep_last",
        "importance_sampling_level",
        "epsilon",
        "epsilon_high",
        "scale_rewards",
    },
    "rollout": {"image", "product", "sample_index", "score", "reward_plugin"},
    "train": {
        "stage",
        "max_steps_per_run",
        "groups_per_step",
        "rollouts_per_group",
        "rollout_concurrency",
        "seed",
        "validation_samples",
        "validation_seed",
        "validation_max_attempts",
        "validation_max_invalid_rollout_rate",
        "validate_every_epochs",
        "coverage_epochs",
        "hard_mining_epochs",
        "hard_fraction",
    },
    "stage1_reward": {
        "classification_weight",
        "calibration_weight",
        "localization_weight",
        "defect_type_weight",
        "wrong_class_aux_gate",
        "invalid_reward",
    },
    "stage1_stability": {
        "validate_every_batches",
        "degradation_patience",
        "ewma_alpha",
        "accuracy_drop_tolerance",
        "reward_drop_tolerance",
        "learning_rate_decay",
        "min_learning_rate",
    },
    "stage2": {
        "learning_rate", "error_penalty",
        "validation_fractions", "min_accuracy", "groups_per_step", "scale_rewards", "kl_coefficient",
    },
}


def _load_train_config(path: Path) -> dict[str, Any]:
    """Load and strictly validate the user-editable JSON defaults."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"training config not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in {path}: {error}") from error
    if not isinstance(payload, dict):
        raise SystemExit(f"training config must be a JSON object: {path}")
    if payload.get("schema_version") != 1:
        raise SystemExit(f"{path}: schema_version must be 1")
    unknown_sections = set(payload) - {"schema_version", *TRAIN_CONFIG_KEYS}
    if unknown_sections:
        raise SystemExit(
            f"{path}: unknown config sections: {', '.join(sorted(unknown_sections))}"
        )
    for section, allowed_keys in TRAIN_CONFIG_KEYS.items():
        value = payload.get(section, {})
        if not isinstance(value, dict):
            raise SystemExit(f"{path}: section {section!r} must be an object")
        unknown_keys = set(value) - allowed_keys
        if unknown_keys:
            raise SystemExit(
                f"{path}: unknown keys in {section}: " + ", ".join(sorted(unknown_keys))
            )
    _validate_stage2_settings(payload)
    _ACTIVE_TRAIN_CONFIG.clear()
    _ACTIVE_TRAIN_CONFIG.update(payload)
    payload["_config_path"] = str(path)
    return payload


def _config_default(
    config: Mapping[str, Any], section: str, key: str, fallback: Any
) -> Any:
    return config.get(section, {}).get(key, fallback)


def _config_bool(
    config: Mapping[str, Any], section: str, key: str, fallback: bool
) -> bool:
    value = _config_default(config, section, key, fallback)
    if not isinstance(value, bool):
        raise SystemExit(f"{section}.{key} must be true or false")
    return value


def _config_path_default(
    config: Mapping[str, Any], section: str, key: str, fallback: Path
) -> Path:
    value = Path(str(_config_default(config, section, key, fallback))).expanduser()
    # Project-relative paths keep Train/train.json portable inside this repo.
    return value if value.is_absolute() else PROJECT_ROOT / value


def _validated_runtime(values: RuntimeConfig) -> RuntimeConfig:
    if "FP8" in values.model_dir.name.upper():
        raise SystemExit("Refusing FP8 RL base checkpoint; use Qwen3-VL-8B-Instruct")
    if values.packed_sequence_length is not None:
        if values.packed_sequence_length < 1:
            raise SystemExit("trainer.packed_sequence_length must be positive or null")
        if values.packed_sequence_length > values.max_sequence_length:
            raise SystemExit(
                "trainer.packed_sequence_length cannot exceed "
                "runtime.max_sequence_length"
            )
        if values.packed_sequence_length % values.logprob_chunk_size != 0:
            raise SystemExit(
                "trainer.packed_sequence_length must be divisible by "
                "trainer.logprob_chunk_size"
            )
    if values.adaptive_packing_alignment < 1:
        raise SystemExit("trainer.adaptive_packing_alignment must be positive")
    if values.adaptive_packing_alignment % values.logprob_chunk_size != 0:
        raise SystemExit(
            "trainer.adaptive_packing_alignment must be divisible by "
            "trainer.logprob_chunk_size"
        )
    if values.max_safe_packed_sequence_length is not None:
        if values.max_safe_packed_sequence_length < 1:
            raise SystemExit(
                "trainer.max_safe_packed_sequence_length must be positive or null"
            )
        if values.max_safe_packed_sequence_length > values.max_sequence_length:
            raise SystemExit(
                "trainer.max_safe_packed_sequence_length cannot exceed "
                "runtime.max_sequence_length"
            )
        if values.max_safe_packed_sequence_length % values.logprob_chunk_size != 0:
            raise SystemExit(
                "trainer.max_safe_packed_sequence_length must be divisible by "
                "trainer.logprob_chunk_size"
            )
        if (
            values.packed_sequence_length is not None
            and values.packed_sequence_length > values.max_safe_packed_sequence_length
        ):
            raise SystemExit(
                "trainer.packed_sequence_length cannot exceed "
                "trainer.max_safe_packed_sequence_length"
            )
    if (
        values.cold_restart_vllm_vision_patch_threshold is not None
        and values.cold_restart_vllm_vision_patch_threshold < 1
    ):
        raise SystemExit(
            "trainer.cold_restart_vllm_vision_patch_threshold must be positive or null"
        )
    if values.checkpoint_keep_last < 1:
        raise SystemExit("trainer.checkpoint_keep_last must be positive")
    load_modes = (values.load_in_4bit, values.load_in_8bit, values.load_in_16bit)
    if sum(bool(value) for value in load_modes) != 1:
        raise SystemExit(
            "exactly one of load_in_4bit/load_in_8bit/load_in_16bit must be true"
        )
    positive_values = {
        "port": values.port,
        "max_sequence_length": values.max_sequence_length,
        "max_num_seqs": values.max_num_seqs,
        "lora_rank": values.lora_rank,
        "lora_alpha": values.lora_alpha,
        "per_device_train_batch_size": values.per_device_train_batch_size,
        "gradient_accumulation_steps": values.gradient_accumulation_steps,
        "num_generations": values.num_generations,
        "generation_batch_size": values.generation_batch_size,
        "logprob_chunk_size": values.logprob_chunk_size,
        "max_tool_calls": values.tool_call_limit,
        "max_tcrop_ex_calls": values.tcrop_ex_call_limit,
        "max_tcrop_ex_images": values.max_tcrop_ex_images,
        "recent_tcrop_a_images": values.recent_tcrop_a_images,
        "top_k": values.top_k,
        "max_completion_tokens": values.max_completion_tokens,
        "rollout_concurrency": values.rollout_concurrency,
        "validation_max_attempts": values.validation_max_attempts,
    }
    invalid_positive = [name for name, value in positive_values.items() if value < 1]
    if invalid_positive:
        raise SystemExit("parameters must be positive: " + ", ".join(invalid_positive))
    if values.learning_rate <= 0:
        raise SystemExit("trainer.learning_rate must be positive")
    if values.timeout <= 0:
        raise SystemExit("runtime.timeout must be positive")
    if values.port > 65535:
        raise SystemExit("runtime.port must not exceed 65535")
    if values.generation_batch_size % values.num_generations != 0:
        raise SystemExit("generation_batch_size must be divisible by num_generations")
    if values.max_grad_norm < 0:
        raise SystemExit("trainer.max_grad_norm must be non-negative")
    if values.tcrop_ex_call_limit > values.tool_call_limit:
        raise SystemExit("agent.max_tcrop_ex_calls cannot exceed max_tool_calls")
    if not 0.0 < values.gpu_memory_utilization <= 1.0:
        raise SystemExit("gpu_memory_utilization must be within (0, 1]")
    if not 0.0 <= values.lora_dropout < 1.0:
        raise SystemExit("lora_dropout must be within [0, 1)")
    if values.min_pixels < 1 or values.max_pixels < values.min_pixels:
        raise SystemExit("pixel limits must satisfy 1 <= min_pixels <= max_pixels")
    if values.bf16 == values.fp16:
        raise SystemExit("exactly one of bf16/fp16 must be true")
    if values.importance_sampling_level not in {
        "token",
        "sequence",
        "average",
        "geometric_average",
    }:
        raise SystemExit("invalid trainer.importance_sampling_level")
    if values.rollout_temperature <= 0.0:
        raise SystemExit("train.rollout_temperature must be positive for grouped RL")
    if values.validation_temperature < 0.0:
        raise SystemExit("train.validation_temperature must be non-negative")
    if not 0.0 <= values.validation_max_invalid_rollout_rate < 1.0:
        raise SystemExit(
            "train.validation_max_invalid_rollout_rate must be within [0, 1)"
        )
    if not 0.0 < values.top_p <= 1.0:
        raise SystemExit("train.top_p must be within (0, 1]")
    if not -2.0 <= values.presence_penalty <= 2.0:
        raise SystemExit("train.presence_penalty must be within [-2, 2]")
    if values.max_completion_tokens > values.max_sequence_length:
        raise SystemExit(
            "train.max_completion_tokens cannot exceed runtime.max_sequence_length"
        )
    if values.ppo_epsilon <= 0.0 or values.ppo_epsilon_high <= 0.0:
        raise SystemExit("trainer epsilon values must be positive")
    if values.ppo_epsilon_high < values.ppo_epsilon:
        raise SystemExit("trainer.epsilon_high cannot be smaller than epsilon")
    return values


def _runtime_from_json_config(config: Mapping[str, Any]) -> RuntimeConfig:
    """Map Train/train.json to the validated ART runtime configuration."""
    run_config = config.get("train", {})
    # Agent-flow settings (budgets, image window, decoding parameters,
    # timeout) are read from the merged Utils/config.json, not train.json.
    agent = agent_settings()
    values = RuntimeConfig(
        model_dir=_config_path_default(
            config, "paths", "model_dir", DEFAULT_MODEL_DIR
        ).resolve(),
        sft_adapter_dir=_config_path_default(
            config, "paths", "sft_adapter_dir", DEFAULT_SFT_ADAPTER_DIR
        ).resolve(),
        art_path=_config_path_default(
            config, "paths", "art_path", DEFAULT_ART_PATH
        ).resolve(),
        port=int(_config_default(config, "runtime", "port", 8000)),
        timeout=float(agent["timeout"]),
        max_sequence_length=int(
            _config_default(
                config,
                "runtime",
                "max_sequence_length",
                DEFAULT_MAX_SEQUENCE_LENGTH,
            )
        ),
        gpu_memory_utilization=float(
            _config_default(config, "vllm", "gpu_memory_utilization", 0.78)
        ),
        max_num_seqs=int(_config_default(config, "vllm", "max_num_seqs", 1)),
        vllm_quantization=_config_default(
            config, "vllm", "quantization", "bitsandbytes"
        ),
        vllm_load_format=str(
            _config_default(config, "vllm", "load_format", "bitsandbytes")
        ),
        kv_cache_dtype=str(
            _config_default(config, "vllm", "kv_cache_dtype", "bfloat16")
        ),
        compute_dtype=str(_config_default(config, "vllm", "compute_dtype", "bfloat16")),
        enforce_eager=_config_bool(config, "vllm", "enforce_eager", True),
        enable_sleep_mode=_config_bool(config, "vllm", "enable_sleep_mode", True),
        enable_prefix_caching=_config_bool(
            config, "vllm", "enable_prefix_caching", False
        ),
        min_pixels=int(_config_default(config, "vllm", "min_pixels", 4096)),
        max_pixels=int(_config_default(config, "vllm", "max_pixels", 786432)),
        lora_rank=int(_config_default(config, "lora", "rank", 8)),
        lora_alpha=int(_config_default(config, "lora", "alpha", 16)),
        lora_dropout=float(_config_default(config, "lora", "dropout", 0.0)),
        lora_target_modules=_parse_number_tuple(
            _config_default(
                config, "lora", "target_modules", list(DEFAULT_LORA_TARGET_MODULES)
            ),
            cast=str,
            name="lora.target_modules",
        ),
        lora_random_state=int(_config_default(config, "lora", "random_state", 3407)),
        load_in_4bit=_config_bool(config, "lora", "load_in_4bit", True),
        load_in_8bit=_config_bool(config, "lora", "load_in_8bit", False),
        load_in_16bit=_config_bool(config, "lora", "load_in_16bit", False),
        learning_rate=float(_config_default(config, "trainer", "learning_rate", 5e-6)),
        per_device_train_batch_size=int(
            _config_default(config, "trainer", "per_device_train_batch_size", 1)
        ),
        gradient_accumulation_steps=int(
            _config_default(config, "trainer", "gradient_accumulation_steps", 1)
        ),
        num_generations=int(_config_default(config, "trainer", "num_generations", 2)),
        generation_batch_size=int(
            _config_default(config, "trainer", "generation_batch_size", 2)
        ),
        gradient_checkpointing=_config_bool(
            config, "trainer", "gradient_checkpointing", True
        ),
        optimizer=str(
            _config_default(config, "trainer", "optimizer", "paged_adamw_8bit")
        ),
        max_grad_norm=float(_config_default(config, "trainer", "max_grad_norm", 0.1)),
        bf16=_config_bool(config, "trainer", "bf16", True),
        fp16=_config_bool(config, "trainer", "fp16", False),
        logprob_chunk_size=int(
            _config_default(
                config, "trainer", "logprob_chunk_size", DEFAULT_LOGPROB_CHUNK_SIZE
            )
        ),
        packed_sequence_length=(
            None
            if _config_default(config, "trainer", "packed_sequence_length", None)
            is None
            else int(_config_default(config, "trainer", "packed_sequence_length", None))
        ),
        adaptive_packing_alignment=int(
            _config_default(config, "trainer", "adaptive_packing_alignment", 512)
        ),
        max_safe_packed_sequence_length=(
            None
            if _config_default(
                config, "trainer", "max_safe_packed_sequence_length", 4096
            )
            is None
            else int(
                _config_default(
                    config, "trainer", "max_safe_packed_sequence_length", 4096
                )
            )
        ),
        cold_restart_vllm_vision_patch_threshold=(
            None
            if _config_default(
                config,
                "trainer",
                "cold_restart_vllm_vision_patch_threshold",
                3000,
            )
            is None
            else int(
                _config_default(
                    config,
                    "trainer",
                    "cold_restart_vllm_vision_patch_threshold",
                    3000,
                )
            )
        ),
        checkpoint_keep_last=int(
            _config_default(config, "trainer", "checkpoint_keep_last", 3)
        ),
        importance_sampling_level=str(
            _config_default(config, "trainer", "importance_sampling_level", "sequence")
        ),
        ppo_epsilon=float(_config_default(config, "trainer", "epsilon", 0.2)),
        ppo_epsilon_high=float(_config_default(config, "trainer", "epsilon_high", 0.2)),
        scale_rewards=_config_bool(config, "trainer", "scale_rewards", True),
        rollout_temperature=float(agent["rollout_temperature"]),
        validation_temperature=float(agent["validation_temperature"]),
        top_p=float(agent["top_p"]),
        top_k=int(agent["top_k"]),
        presence_penalty=float(agent["presence_penalty"]),
        max_completion_tokens=int(agent["max_completion_tokens"]),
        rollout_concurrency=int(run_config.get("rollout_concurrency", 1)),
        validation_max_attempts=int(run_config.get("validation_max_attempts", 3)),
        validation_max_invalid_rollout_rate=float(
            run_config.get("validation_max_invalid_rollout_rate", 0.25)
        ),
        tool_call_limit=int(agent["max_tool_calls"]),
        tcrop_ex_call_limit=int(agent["max_tcrop_ex_calls"]),
        recent_tcrop_a_images=int(agent["recent_tcrop_a_images"]),
        max_tcrop_ex_images=int(agent["max_tcrop_ex_images"]),
    )
    return _validated_runtime(values)


def main(config_path: Path = DEFAULT_TRAIN_CONFIG) -> int:
    """IDE entry point: Train/train.json is the only user configuration."""
    restart_payload = os.environ.pop(PROCESS_RESTART_ENV, None)
    resumed_batch_limit: int | None = None
    if restart_payload is not None:
        resume = json.loads(restart_payload)
        config_path = Path(resume["config_path"])
        if resume["remaining_batches"] is not None:
            resumed_batch_limit = int(resume["remaining_batches"])
            if resumed_batch_limit < 1:
                raise SystemExit("process restart has an exhausted batch budget")
    train_config = _load_train_config(config_path)
    runtime = _runtime_from_json_config(train_config)
    command = str(_config_default(train_config, "run", "command", "preflight"))
    if command not in {"preflight", "rollout", "train"}:
        raise SystemExit("run.command must be one of: preflight, rollout, train")
    print(f"Loaded training config: {Path(train_config['_config_path'])}")
    print(f"Run command: {command}")
    if command == "preflight":
        return run_preflight(runtime, train_config)

    if command == "train" and str(
        train_config.get("train", {}).get("stage", "auto")
    ).lower() in {"auto", "2"}:
        # Reject old completed runs before importing CUDA or stopping a server.
        _automatic_stage_sequence(_model_art_dir(runtime))

    _require_runtime_dependencies()
    if not runtime.model_dir.is_dir():
        raise SystemExit(f"model directory not found: {runtime.model_dir}")
    configure_runtime_environment()
    _terminate_local_port_listeners(runtime.port)
    _assert_local_port_available(runtime.port)

    if command == "rollout":
        rollout_config = train_config.get("rollout", {})
        reward_plugin = rollout_config.get("reward_plugin")
        reward_function = _load_reward_plugin(reward_plugin)
        score = _config_bool(train_config, "rollout", "score", False)
        if score and reward_function is not None:
            raise SystemExit("use either rollout.score or reward_plugin, not both")
        if score:
            reward_function = performance_reward
        image_value = rollout_config.get("image")
        product = rollout_config.get("product")
        if image_value:
            image_path = Path(str(image_value)).expanduser()
            if not image_path.is_absolute():
                image_path = PROJECT_ROOT / image_path
            sample = _explicit_sample(image_path, product)
        else:
            validation_json = _config_path_default(
                train_config, "paths", "validation_dataset", DEFAULT_VAL_JSON
            )
            samples = _load_samples(validation_json)
            sample_index = int(rollout_config.get("sample_index", 0))
            if not 0 <= sample_index < len(samples):
                raise SystemExit(
                    f"sample index {sample_index} outside [0,{len(samples)})"
                )
            sample = samples[sample_index]
            if product:
                sample = InspectionSample(
                    **{**asdict(sample), "category": str(product)}
                )
        asyncio.run(run_rollout_command(sample, runtime, reward_function))
        return 0

    samples = _load_samples(
        _config_path_default(train_config, "paths", "train_dataset", DEFAULT_TRAIN_JSON)
    )
    validation_pool = _load_samples(
        _config_path_default(
            train_config, "paths", "validation_dataset", DEFAULT_VAL_JSON
        )
    )
    reward_config = train_config.get("stage1_reward", {})
    reward_defaults = PerformanceRewardConfig()
    performance_config = PerformanceRewardConfig(
        **{
            field: float(reward_config.get(field, getattr(reward_defaults, field)))
            for field in asdict(reward_defaults)
        }
    )
    stability_config = train_config.get("stage1_stability", {})
    stability_defaults = Stage1StabilityConfig()
    stage1_stability = Stage1StabilityConfig(
        validate_every_batches=int(
            stability_config.get(
                "validate_every_batches", stability_defaults.validate_every_batches
            )
        ),
        degradation_patience=int(
            stability_config.get(
                "degradation_patience", stability_defaults.degradation_patience
            )
        ),
        ewma_alpha=float(
            stability_config.get("ewma_alpha", stability_defaults.ewma_alpha)
        ),
        reward_drop_tolerance=float(
            stability_config.get(
                "reward_drop_tolerance", stability_defaults.reward_drop_tolerance
            )
        ),
        accuracy_drop_tolerance=float(
            stability_config.get(
                "accuracy_drop_tolerance",
                stability_defaults.accuracy_drop_tolerance,
            )
        ),
        learning_rate_decay=float(
            stability_config.get(
                "learning_rate_decay", stability_defaults.learning_rate_decay
            )
        ),
        min_learning_rate=float(
            stability_config.get(
                "min_learning_rate", stability_defaults.min_learning_rate
            )
        ),
    )
    stage1_stability.validate()
    run_config = train_config.get("train", {})
    groups_per_step = int(run_config.get("groups_per_step", 1))
    rollouts_per_group = int(run_config.get("rollouts_per_group", 4))
    if groups_per_step < 1:
        raise SystemExit("train.groups_per_step must be positive")
    stage2_config = train_config.get("stage2", {})
    stage2_groups_per_step = int(stage2_config.get("groups_per_step", 8))
    if stage2_groups_per_step < 1:
        raise SystemExit("stage2.groups_per_step must be positive")
    stage1_batches_per_epoch = (len(samples) + groups_per_step - 1) // groups_per_step
    stage2_batches_per_epoch = (
        len(samples) + stage2_groups_per_step - 1
    ) // stage2_groups_per_step
    stage2_training = Stage2TrainingConfig(
        learning_rate=float(stage2_config.get("learning_rate", 5e-7)),
        error_penalty=float(stage2_config.get("error_penalty", 5.0)),
        validation_fractions=_parse_number_tuple(
            stage2_config.get("validation_fractions", STAGE2_VALIDATION_FRACTIONS),
            cast=float, name="stage2.validation_fractions",
        ),
    )
    stage2_training.validate()
    coverage_epochs = int(run_config.get("coverage_epochs", 1))
    hard_mining_epochs = int(run_config.get("hard_mining_epochs", 1))
    hard_fraction = float(run_config.get("hard_fraction", 0.25))
    planned_hard_samples = (
        max(1, min(len(samples), round(len(samples) * hard_fraction)))
        if hard_mining_epochs
        else 0
    )
    stage1_total_samples = (
        len(samples) * coverage_epochs + planned_hard_samples * hard_mining_epochs
    )
    stage1_total_batches = (
        stage1_batches_per_epoch * coverage_epochs
        + (planned_hard_samples + groups_per_step - 1)
        // groups_per_step
        * hard_mining_epochs
    )
    stage2_total_samples = len(samples)
    stage2_total_batches = stage2_batches_per_epoch
    raw_stage = run_config.get("stage", "auto")
    if isinstance(raw_stage, str) and raw_stage.strip().lower() == "auto":
        stage: int | str = "auto"
    else:
        try:
            stage = int(raw_stage)
        except (TypeError, ValueError) as error:
            raise SystemExit("train.stage must be 'auto', 1, or 2") from error
        if stage not in (1, 2):
            raise SystemExit("train.stage must be 'auto', 1, or 2")
    configured_run_limit = run_config.get("max_steps_per_run")
    max_steps_per_run = (
        None if configured_run_limit is None else int(configured_run_limit)
    )
    if resumed_batch_limit is not None:
        max_steps_per_run = (
            resumed_batch_limit
            if max_steps_per_run is None
            else min(max_steps_per_run, resumed_batch_limit)
        )
    configured_validation_count = run_config.get("validation_samples")
    validation_count = (
        None
        if configured_validation_count is None
        else int(configured_validation_count)
    )
    min_accuracy = float(stage2_config.get("min_accuracy", 0.75))
    print(
        "Training layout: "
        f"stage1_groups_per_step={groups_per_step}, "
        f"stage2_groups_per_step={stage2_groups_per_step}, "
        f"stage2_scale_rewards={bool(stage2_config.get('scale_rewards', False))}, "
        f"stage2_optimizer_updates_per_batch=1, "
        f"stage2_kl_coefficient={float(stage2_config.get('kl_coefficient', 0.02))}, "
        f"rollouts_per_group={rollouts_per_group}, "
        f"rollout_concurrency={runtime.rollout_concurrency}, "
        f"algorithm={'GSPO' if runtime.importance_sampling_level == 'sequence' else 'GRPO'}, "
        f"micro_batch={runtime.per_device_train_batch_size}, "
        f"gradient_accumulation={runtime.gradient_accumulation_steps}, "
        f"packed_sequence_length="
        f"{runtime.packed_sequence_length or 'adaptive'}, "
        f"adaptive_packing_alignment={runtime.adaptive_packing_alignment}, "
        f"max_safe_packed_sequence_length="
        f"{runtime.max_safe_packed_sequence_length or 'disabled'}"
    )
    print(
        "Training totals: "
        f"Stage-1 samples={stage1_total_samples}, batches={stage1_total_batches}; "
        f"Stage-2 samples={stage2_total_samples}, batches={stage2_total_batches}, "
        f"scheduled_full_validations={len(stage2_training.validation_fractions)}, "
        f"stage2_learning_rate={stage2_training.learning_rate:.3g}, "
        f"stage2_min_accuracy={min_accuracy:.2%}, "
        f"stage2_fixed_error_penalty={stage2_training.error_penalty:.3g}"
    )
    stage_kwargs = {
        "rollouts_per_group": rollouts_per_group,
        "seed": int(run_config.get("seed", 3407)),
        "validation_samples": validation_count,
        "validation_seed": int(run_config.get("validation_seed", 2026)),
        "validate_every_epochs": int(run_config.get("validate_every_epochs", 1)),
        "coverage_epochs": coverage_epochs,
        "hard_mining_epochs": hard_mining_epochs,
        "hard_fraction": hard_fraction,
        "stage1_stability": stage1_stability,
        "min_accuracy": min_accuracy,
    }

    async def run_configured_pipeline() -> None:
        async def run_stage_with_automatic_rollbacks(
            selected_stage: int, batch_limit: int | None
        ) -> tuple[bool, int]:
            total_batches_run = 0
            remaining = batch_limit
            while True:
                complete, batches_run = await run_train_command(
                    samples,
                    validation_pool,
                    runtime,
                    performance_config,
                    stage2_training,
                    stage=selected_stage,
                    max_steps_per_run=remaining,
                    groups_per_step=(
                        stage2_groups_per_step
                        if selected_stage == 2
                        else groups_per_step
                    ),
                    **stage_kwargs,
                )
                total_batches_run += batches_run
                if remaining is not None:
                    remaining -= batches_run
                if complete:
                    return complete, total_batches_run
                state_path = _model_art_dir(runtime) / (
                    STAGE1_STATE_FILE if selected_stage == 1 else STAGE2_STATE_FILE
                )
                restart = selected_stage == 1 and state_path.is_file() and bool(
                    _read_json_object(state_path).get(
                        "restart_required_after_rollback", False
                    )
                )
                if not restart or (remaining is not None and remaining <= 0):
                    return False, total_batches_run
                # Backend.close() has run, but in-process Python references and
                # CUDA/pinned-host allocator caches can outlive that backend.
                # Never allocate a second 8B train context in this interpreter.
                raise _TrainingProcessRestart(
                    "Restarting the training Python process automatically after rollback.",
                    remaining,
                )

        if stage != "auto":
            await run_stage_with_automatic_rollbacks(int(stage), max_steps_per_run)
            return

        model_dir = _model_art_dir(runtime)
        stage2_state_path = model_dir / STAGE2_STATE_FILE
        # A Stage-1 summary is written only after coverage, hard mining, and
        # the complete validation have succeeded. Its presence is therefore
        # the durable transaction marker for the automatic transition.
        stages = _automatic_stage_sequence(model_dir)
        if not stages:
            print("Automatic Stage-1 → Stage-2 pipeline is already complete.")
            return
        remaining_batches = max_steps_per_run
        for selected_stage in stages:
            if selected_stage == 2 and stage2_state_path.is_file():
                saved_stage2 = _read_json_object(stage2_state_path)
                if bool(saved_stage2.get("complete", False)):
                    print("Automatic Stage-1 → Stage-2 pipeline is already complete.")
                    return
            complete, batches_run = await run_stage_with_automatic_rollbacks(
                selected_stage, remaining_batches
            )
            if remaining_batches is not None:
                remaining_batches -= batches_run
            if not complete:
                print(
                    f"Automatic pipeline paused in Stage-{selected_stage}; "
                    "run the same JSON again to resume."
                )
                return
            if remaining_batches is not None and remaining_batches <= 0:
                print(
                    "Automatic pipeline run limit reached at a stage boundary; "
                    "run the same JSON again to continue."
                )
                return
            if selected_stage == 1:
                raise _TrainingProcessRestart(
                    "Stage-1 complete; starting Stage-2 in a fresh training process.",
                    remaining_batches,
                )

    try:
        asyncio.run(run_configured_pipeline())
    except _TrainingProcessRestart as restart:
        # asyncio.run has now closed its loop/executor and unwound the previous
        # stage. Runtime retries reach here only after a bounded retry is
        # persisted and the unchanged checkpoint is verified on disk.
        print(str(restart), flush=True)
        _restart_training_process(config_path, restart.remaining_batches)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
