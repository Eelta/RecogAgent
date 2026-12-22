# ruff: noqa: E402

import hashlib
import json
import logging
import os
import queue
import sys
import threading
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

REMOTE_NUM_THREADS = 50
LOCAL_NUM_THREADS = 50
NUM_ALI_THREADS = REMOTE_NUM_THREADS
SAMPLE_MAX_ATTEMPTS = 10
SAMPLE_RETRY_BASE_SECONDS = 2.0
SAMPLE_RETRY_MAX_SECONDS = 30.0
# The local multimodal server may take over a minute for a cold or tool-assisted call.
TEST_API_TIMEOUT_SECONDS = 300
TEST_API_MAX_RETRIES = 0
# How long to wait for a model server to become ready (e.g. vLLM warm-up)
# before failing the startup preflight.
API_READY_TIMEOUT_SECONDS = 120
# Bump whenever experiment-affecting agent code/prompts/tools change so stale
# checkpoints are rejected and all affected experiments rerun.
EXPERIMENT_CODE_VERSION = 6


SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
SUMMARY_DIR = RESULTS_DIR / "summary"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoint"
TOOLS_DIR = SCRIPT_DIR
PROJECT_ROOT = SCRIPT_DIR.parent
TCROP_DIR = TOOLS_DIR / "Tcrop"
TIPS_DIR = TCROP_DIR / "TipsV2-ZALD"
TPRIOR_DIR = TOOLS_DIR / "Tprior"
for path in (PROJECT_ROOT, TOOLS_DIR, TCROP_DIR, TIPS_DIR, TPRIOR_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import Test_one as tips
from NMS import (
    FUSION_AGENT_SCORE,
    FUSION_MAX_REGIONS,
    FUSION_NMS_IOU,
    fuse_regions_with_tips,
    request_tips_payload_safe,
)
from PIL import Image
from Tcrop import TCROP_A_TOOL_DESCRIPTION, build_tcrop_a_tool
from Tcrop_ex import (
    TCROP_EX_MAX_CALLS,
    TCROP_EX_SEED,
    TCROP_EX_TOOL_DESCRIPTION,
    build_tcrop_ex_tool,
    request_tips_analysis,
    request_tips_metadata,
)
from Tprior import TPRIOR_TOOL_DESCRIPTION, build_tprior_tool
from tqdm import tqdm

from Utils.API_Agent import get_ali_config
from Utils.config import eval_mode, evaluation_agent_settings, tool_settings
from Utils.Langchain_Agent import (
    DEFAULT_MODEL_NAME,
    SYSTEM_PROMPT,
    USER_PROMPT,
    InvalidAgentOutputError,
    agent_recursion_limit,
    build_langchain_agent,
    run_langchain_agent,
)
from Utils.Metrics import MetricsAccumulator, bbox_iou, norm_bbox_to_xyxy

MODEL_NAME_ALI = DEFAULT_MODEL_NAME
# Local multimodal server config (Qwen3-VL-8B-Instruct-FP8).
LOCAL_API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
LOCAL_API_URL = "http://localhost:8000/v1"
# Remote Ali API config, read from Utils/API_Agent -> WSL2.txt.
PLUS_MODEL_NAME = "qwen3.7-plus"
MAX_MODEL_NAME = "qwen3.8-max"
MAX_API_KEY, MAX_API_URL = get_ali_config()
TIPS_CROP_CONFIG = tips.CandidateCropConfig()

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
warnings.filterwarnings("ignore")

VAL_JSON = PROJECT_ROOT / "industrial_jsons" / "val_pool.json"
TEST_JSON = PROJECT_ROOT / "industrial_jsons" / "test_pool.json"
# Keep validation as the safe default during model development. Set the
# environment variable to ``test`` only once, after RL/checkpoint selection is
# complete: RECOGAGENT_EVALUATION_SPLIT=test
EVALUATION_SPLIT = (
    os.environ.get("RECOGAGENT_EVALUATION_SPLIT", "validation").strip().lower()
)
TIPS_CHECKPOINT = TIPS_DIR / "weights/best.pth"
if not TIPS_CHECKPOINT.is_file():
    TIPS_CHECKPOINT = TIPS_DIR / "weights/latest.pth"
TIPS_MODEL_PATH = PROJECT_ROOT / "hugging_face_cache/tipsv2-l14"
TIPS_ZERO_SHOT_CONFIG = TIPS_DIR / "weights/best_zero_shot_config.json"
TIPS_BENCHMARK_MAX_SAMPLES = None
TIPS_CLASSIFICATION_SCORE = "patch_max"
TIPS_CLASSIFICATION_THRESHOLD = 0.5


@dataclass(frozen=True)
class Experiment:
    name: str
    output_path: Path
    prompt: str
    enable_tcrop_a: bool = False
    enable_tcrop_ex: bool = False
    enable_tprior: bool = False
    model_name: str = MODEL_NAME_ALI
    api_key: str = LOCAL_API_KEY
    base_url: str = LOCAL_API_URL
    threads: int = LOCAL_NUM_THREADS
    evaluation_split: str = "validation"
    adapter_sha256: str | None = None

    @property
    def has_tools(self):
        return self.has_crop_tools or self.enable_tprior

    @property
    def has_crop_tools(self):
        return self.enable_tcrop_a or self.enable_tcrop_ex


QWEN_BASE_EXPERIMENT = Experiment(
    name="qwen3_base",
    output_path=SUMMARY_DIR / "qwen3_base_summary.json",
    prompt=USER_PROMPT,
)
EXPERIMENTS = (
    QWEN_BASE_EXPERIMENT,
    # qwen3.8-max remote experiments: standalone first establishes a
    # same-model baseline, followed by the complete tcrop_a/tcrop_ex/tprior
    # agent. Output/checkpoint names are independent from qwen3.7-plus.
    Experiment(
        name="qwen3_tcrop_a",
        output_path=SUMMARY_DIR / "qwen3_tcrop_a_summary.json",
        enable_tcrop_a=True,
        prompt=USER_PROMPT,
    ),
    Experiment(
        name="qwen3_tcrop_ex",
        output_path=SUMMARY_DIR / "qwen3_tcrop_ex_summary.json",
        enable_tcrop_ex=True,
        prompt=USER_PROMPT,
    ),
    Experiment(
        name="qwen3_tcrop_a_ex",
        output_path=SUMMARY_DIR / "qwen3_tcrop_a_ex_summary.json",
        enable_tcrop_a=True,
        enable_tcrop_ex=True,
        prompt=USER_PROMPT,
    ),
    Experiment(
        name="qwen3_tprior",
        output_path=SUMMARY_DIR / "qwen3_tprior_summary.json",
        enable_tprior=True,
        prompt=USER_PROMPT,
    ),
    Experiment(
        name="qwen3_tprior_tcrop_a",
        output_path=SUMMARY_DIR / "qwen3_tprior_tcrop_a_summary.json",
        enable_tcrop_a=True,
        enable_tprior=True,
        prompt=USER_PROMPT,
    ),
    Experiment(
        name="qwen3_tprior_tcrop_ex",
        output_path=SUMMARY_DIR / "qwen3_tprior_tcrop_ex_summary.json",
        enable_tcrop_ex=True,
        enable_tprior=True,
        prompt=USER_PROMPT,
    ),
    Experiment(
        name="qwen3_tprior_tcrop_a_ex",
        output_path=SUMMARY_DIR / "qwen3_tprior_tcrop_a_ex_summary.json",
        enable_tcrop_a=True,
        enable_tcrop_ex=True,
        enable_tprior=True,
        prompt=USER_PROMPT,
    ),
    # qwen3.7-plus remote-API experiments. Prompts and tools are identical to the
    # qwen3 experiments; only the model and the API endpoint differ. The
    # standalone run must precede the full-tools run so the latter gets a
    # same-model paired comparison baseline. The standalone output replaces the
    # earlier unreliable qwen3.7-plus_summary.json.
    Experiment(
        name="qwen3.7-plus",
        output_path=SUMMARY_DIR / "qwen3.7-plus_summary.json",
        prompt=USER_PROMPT,
        model_name=PLUS_MODEL_NAME,
        api_key=MAX_API_KEY,
        base_url=MAX_API_URL,
        threads=REMOTE_NUM_THREADS,
    ),
    Experiment(
        name="qwen3.7-plus_full_tools",
        output_path=SUMMARY_DIR / "qwen3.7-plus_full_tools_summary.json",
        enable_tcrop_a=True,
        enable_tcrop_ex=True,
        enable_tprior=True,
        prompt=USER_PROMPT,
        model_name=PLUS_MODEL_NAME,
        api_key=MAX_API_KEY,
        base_url=MAX_API_URL,
        threads=REMOTE_NUM_THREADS,
    ),
    Experiment(
        name="qwen3.8-max",
        output_path=SUMMARY_DIR / "qwen3.8-max_summary.json",
        prompt=USER_PROMPT,
        model_name=MAX_MODEL_NAME,
        api_key=MAX_API_KEY,
        base_url=MAX_API_URL,
        threads=REMOTE_NUM_THREADS,
    ),
    Experiment(
        name="qwen3.8-max_full_tools",
        output_path=SUMMARY_DIR / "qwen3.8-max_full_tools_summary.json",
        enable_tcrop_a=True,
        enable_tcrop_ex=True,
        enable_tprior=True,
        prompt=USER_PROMPT,
        model_name=MAX_MODEL_NAME,
        api_key=MAX_API_KEY,
        base_url=MAX_API_URL,
        threads=REMOTE_NUM_THREADS,
    ),
)

# API credentials are configured per experiment (Experiment.api_key/base_url):
# qwen3 experiments use the local server (LOCAL_API_*); qwen3.7-plus and
# qwen3.8-max use the remote Ali API loaded from Utils/API_Agent.


def _normalize_agent_output(
    answer,
    image_size,
):
    score = answer.confidence if answer.is_anomaly else 1.0 - answer.confidence
    width, height = image_size
    regions = []
    for region_id, raw_region in enumerate(answer.regions):
        xmin, ymin, xmax, ymax = raw_region.bbox
        bbox_norm = {
            "xmin": round(xmin),
            "ymin": round(ymin),
            "xmax": round(xmax),
            "ymax": round(ymax),
        }
        regions.append(
            {
                "region_id": region_id,
                "bbox_xyxy_original": norm_bbox_to_xyxy(bbox_norm, width, height),
                "bbox_norm_1000": bbox_norm,
                "description": raw_region.description,
            }
        )
    return score, regions, answer.model_dump()


def _configure_tips():
    global TIPS_CROP_CONFIG
    metadata = request_tips_metadata()
    TIPS_CROP_CONFIG = tips.CandidateCropConfig(**metadata["candidate_crop_config"])
    return TIPS_CROP_CONFIG


def _agent_stats(experiment, results):
    evaluated = [item for item in results if item.get("status") != "skipped"]
    stats = {
        "evaluated_samples": len(evaluated),
        "skipped_samples": len(results) - len(evaluated),
        "retried_samples": sum(item.get("attempts", 1) > 1 for item in results),
        "total_sample_retries": sum(
            max(0, item.get("attempts", 1) - 1) for item in results
        ),
        "invalid_output_samples": sum(
            item.get("skip_reason") == "invalid_agent_output" for item in results
        ),
        "api_image_rejection_samples": sum(
            item.get("skip_reason") == "api_image_rejection" for item in results
        ),
    }
    if not experiment.has_tools:
        return stats

    if experiment.has_crop_tools:
        a_called_samples = sum(
            item.get("tcrop_a_call_count", 0) > 0 for item in evaluated
        )
        ex_called_samples = sum(
            item.get("tcrop_ex_call_count", 0) > 0 for item in evaluated
        )
        any_called_samples = sum(
            item.get("tcrop_a_call_count", 0) > 0
            or item.get("tcrop_ex_call_count", 0) > 0
            for item in evaluated
        )
        a_images = sum(item.get("tcrop_a_image_count", 0) for item in evaluated)
        ex_images = sum(item.get("tcrop_ex_image_count", 0) for item in evaluated)
        ex_candidates = sum(
            item.get("tcrop_ex_candidate_count", 0) for item in evaluated
        )
        fallback_samples = sum(
            item.get("inference_fallback") == "tool_image_rejected"
            for item in evaluated
        )
        stats.update(
            {
                "tcrop_any_called_samples": any_called_samples,
                "tcrop_any_call_rate": (
                    round(any_called_samples / len(evaluated), 4) if evaluated else 0.0
                ),
                "tcrop_a_called_samples": a_called_samples,
                "tcrop_a_images": a_images,
                "tcrop_ex_called_samples": ex_called_samples,
                "tcrop_ex_images": ex_images,
                "tcrop_ex_candidates": ex_candidates,
                "tool_image_api_fallback_samples": fallback_samples,
            }
        )
    if experiment.enable_tprior:
        tprior_called_samples = sum(
            item.get("tprior_call_count", 0) > 0 for item in evaluated
        )
        tprior_calls = sum(item.get("tprior_call_count", 0) for item in evaluated)
        stats.update(
            {
                "tprior_called_samples": tprior_called_samples,
                "tprior_calls": tprior_calls,
            }
        )
    return stats


def _best_result_iou(result, item):
    """Return the best predicted-to-GT IoU for one defective sample."""
    if int(item["label"]) != 1:
        return None
    width, height = result["original_size"]
    gt_boxes = [norm_bbox_to_xyxy(gt_bbox, width, height) for gt_bbox in item["bbox"]]
    pred_boxes = [region["bbox_xyxy_original"] for region in result.get("regions", [])]
    return max(
        (bbox_iou(gt_box, pred_box) for gt_box in gt_boxes for pred_box in pred_boxes),
        default=0.0,
    )


def _paired_comparison(base_results, crop_results, data):
    """Compare original-only and tool-assisted results sample by sample."""
    items_by_id = dict(_indexed_samples(data))
    base_by_id = {
        result["sample_id"]: result
        for result in base_results
        if result.get("status") != "skipped" and "sample_id" in result
    }

    classification_corrected = 0
    classification_harmed = 0
    localization_improved = 0
    localization_degraded = 0
    localization_unchanged = 0
    paired_samples = 0
    localization_paired_samples = 0
    excluded_without_crop_input = 0
    unmatched_samples = 0

    for crop_result in crop_results:
        if crop_result.get("status") == "skipped":
            continue
        sample_id = crop_result.get("sample_id")
        base_result = base_by_id.get(sample_id)
        item = items_by_id.get(sample_id)
        if (
            base_result is None
            or item is None
            or base_result.get("image") != crop_result.get("image")
        ):
            unmatched_samples += 1
            continue
        if (
            crop_result.get("tcrop_a_image_count", 0)
            + crop_result.get("tcrop_ex_image_count", 0)
        ) < 1 or crop_result.get("inference_fallback") == "tool_image_rejected":
            excluded_without_crop_input += 1
            continue

        paired_samples += 1
        label = int(item["label"])
        base_correct = int(base_result["pred_label"]) == label
        crop_correct = int(crop_result["pred_label"]) == label
        classification_corrected += not base_correct and crop_correct
        classification_harmed += base_correct and not crop_correct

        base_iou = _best_result_iou(base_result, item)
        if base_iou is None:
            continue
        crop_iou = _best_result_iou(crop_result, item)
        localization_paired_samples += 1
        if crop_iou > base_iou:
            localization_improved += 1
        elif crop_iou < base_iou:
            localization_degraded += 1
        else:
            localization_unchanged += 1

    return {
        "paired_samples": paired_samples,
        "unmatched_samples": unmatched_samples,
        "excluded_without_crop_input": excluded_without_crop_input,
        "classification_corrected": classification_corrected,
        "classification_harmed": classification_harmed,
        "classification_corrected_rate": (
            round(classification_corrected / paired_samples, 4)
            if paired_samples
            else 0.0
        ),
        "classification_harmed_rate": (
            round(classification_harmed / paired_samples, 4) if paired_samples else 0.0
        ),
        "localization_paired_samples": localization_paired_samples,
        "localization_improved": localization_improved,
        "localization_degraded": localization_degraded,
        "localization_unchanged": localization_unchanged,
        "localization_improved_rate": (
            round(localization_improved / localization_paired_samples, 4)
            if localization_paired_samples
            else 0.0
        ),
        "localization_degraded_rate": (
            round(localization_degraded / localization_paired_samples, 4)
            if localization_paired_samples
            else 0.0
        ),
    }


def _sample_id(item):
    """Return a stable ID so checkpoints survive process restarts."""
    identity = {
        key: item.get(key)
        for key in ("image_path", "dataset", "category", "label", "bbox")
    }
    payload = json.dumps(
        identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _indexed_samples(data):
    """Add an occurrence suffix so even duplicate dataset rows resume correctly."""
    occurrences = {}
    samples = []
    for item in data:
        fingerprint = _sample_id(item)
        occurrence = occurrences.get(fingerprint, 0)
        occurrences[fingerprint] = occurrence + 1
        samples.append((f"{fingerprint}:{occurrence}", item))
    return samples


def _checkpoint_path(experiment):
    return CHECKPOINT_DIR / (f"{experiment.output_path.stem}_checkpoint.jsonl")


def _check_api_endpoint(
    base_url,
    api_key,
    label,
    timeout=API_READY_TIMEOUT_SECONDS,
):
    """Wait for an OpenAI-compatible API to become ready, then fail fast on error."""
    url = f"{base_url.rstrip('/')}/models"
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            response = requests.get(
                url,
                timeout=5,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if response.status_code == 200:
                return
            last_error = RuntimeError(f"HTTP {response.status_code}")
        except Exception as error:
            last_error = error
        time.sleep(2)
    raise RuntimeError(
        f"Cannot reach API server for {label} at {base_url} within "
        f"{timeout:g}s. Last error: {last_error}. "
        "Start the model server before running experiments."
    ) from last_error


def _check_qwen2b_ready(timeout=API_READY_TIMEOUT_SECONDS):
    """Require Qwen3-VL-2B before running Tprior-enabled experiments.

    Tprior compression reads its endpoint from Utils/config.json (tools
    section) and is independent of the main experiment model, so it is checked
    separately.
    """
    settings = tool_settings()
    base_url = str(
        settings.get("QWEN3_VL_2B_SERVICE_URL", "http://127.0.0.1:8002/v1")
    ).rstrip("/")
    api_key = str(settings.get("QWEN3_VL_2B_API_KEY", "EMPTY"))
    model_name = str(settings.get("QWEN3_VL_2B_MODEL_NAME", "Qwen3-VL-2B-Instruct"))

    print(
        f"Checking Qwen3-VL-2B for Tprior compression: {base_url} (model={model_name})",
        flush=True,
    )
    _check_api_endpoint(
        base_url,
        api_key,
        model_name,
        timeout=timeout,
    )

    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 16,
        "temperature": 0,
    }
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=20,
            )
            if response.status_code == 200:
                content = (
                    response.json()
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                if content and content.strip():
                    print("Qwen3-VL-2B is ready for Tprior compression.", flush=True)
                    return
                last_error = RuntimeError("Qwen3-VL-2B returned an empty reply")
            else:
                last_error = RuntimeError(f"HTTP {response.status_code}")
        except Exception as error:
            last_error = error
        time.sleep(2)

    raise RuntimeError(
        f"Qwen3-VL-2B is not usable at {base_url} within {timeout:g}s. "
        f"Last error: {last_error}. Start/repair the Qwen3-VL-2B service before "
        "running Tprior-enabled experiments."
    ) from last_error


def _experiment_signature(experiment):
    """Prevent results from another model or prompt from being resumed."""
    enabled_tools = []
    if experiment.enable_tcrop_a:
        enabled_tools.append("tcrop_a")
    if experiment.enable_tcrop_ex:
        enabled_tools.append("tcrop_ex")
    if experiment.enable_tprior:
        enabled_tools.append("tprior")
    eval_settings = evaluation_agent_settings()
    payload_data = {
        "model": experiment.model_name,
        "experiment_code_version": EXPERIMENT_CODE_VERSION,
        "agent_framework": "langchain-create-agent-v2",
        "temperature": 0,
        "system_prompt": SYSTEM_PROMPT,
        "name": experiment.name,
        "evaluation_split": experiment.evaluation_split,
        "enabled_tools": enabled_tools,
        "tcrop_a_tool_description": (
            TCROP_A_TOOL_DESCRIPTION if experiment.enable_tcrop_a else None
        ),
        "tcrop_workflow": (
            "independent_tcrop_a_ex_v13"
            if experiment.enable_tcrop_ex
            else ("independent_tcrop_a_v1" if experiment.has_crop_tools else None)
        ),
        "agent_flow": {
            "eval_mode": eval_mode(),
            "tool_budget": eval_settings["max_tool_calls"],
            "tcrop_ex_budget": eval_settings["max_tcrop_ex_calls"],
            "recent_tcrop_a_images": eval_settings["recent_tcrop_a_images"],
            "recursion_limit": agent_recursion_limit(),
            "sampling": {
                key: eval_settings.get(key)
                for key in (
                    "validation_temperature",
                    "top_p",
                    "top_k",
                    "presence_penalty",
                    "max_completion_tokens",
                    "logprobs",
                )
            },
        },
        "prompt": experiment.prompt,
    }
    if experiment.adapter_sha256 is not None:
        payload_data["adapter_sha256"] = experiment.adapter_sha256
    if experiment.enable_tprior:
        payload_data["tprior_tool_description"] = TPRIOR_TOOL_DESCRIPTION
    if experiment.enable_tcrop_ex:
        payload_data["tcrop_ex"] = {
            "tool_description": TCROP_EX_TOOL_DESCRIPTION,
            "seed": TCROP_EX_SEED,
            "max_tool_calls": TCROP_EX_MAX_CALLS,
            "candidate_config": vars(TIPS_CROP_CONFIG),
        }
    payload = json.dumps(
        payload_data,
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _restore_checkpoint(experiment, samples, metrics):
    path = _checkpoint_path(experiment)
    signature = _experiment_signature(experiment)
    accepted_signatures = {signature}
    items_by_id = dict(samples)
    saved = {}
    malformed_lines = 0
    retryable_skipped = 0

    if path.is_file():
        with path.open("rb") as file:
            for line in file:
                try:
                    record = json.loads(line.decode("utf-8"))
                    sample_id = record["sample_id"]
                    if (
                        record["signature"] in accepted_signatures
                        and sample_id in items_by_id
                        and isinstance(record["result"], dict)
                    ):
                        saved[sample_id] = record["result"]
                except (
                    KeyError,
                    TypeError,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                ):
                    malformed_lines += 1

    restored = {}
    for sample_id, result in saved.items():
        item = items_by_id[sample_id]
        result["sample_id"] = sample_id
        if result.get("status") == "skipped":
            retryable_skipped += 1
            continue
        try:
            original_size = tuple(result["original_size"])
            pred_label = metrics.update(
                dataset=item["dataset"],
                label=item["label"],
                score=result["score"],
                gt_bboxes=item["bbox"],
                pred_boxes=[
                    region["bbox_xyxy_original"] for region in result["regions"]
                ],
                original_size=original_size,
            )
            result["pred_label"] = pred_label
            restored[sample_id] = result
        except (KeyError, TypeError, ValueError):
            malformed_lines += 1

    if restored:
        print(f"Resumed {len(restored)}/{len(samples)} samples from {path}")
    if malformed_lines:
        print(f"Ignored {malformed_lines} invalid checkpoint line(s)")
    if retryable_skipped:
        print(f"Retrying {retryable_skipped} previously skipped sample(s)")
    return restored, path, signature


def _prepare_checkpoint_for_append(path):
    """Separate a power-loss-truncated tail from the next valid JSONL record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.stat().st_size == 0:
        return
    with path.open("rb+") as file:
        file.seek(-1, os.SEEK_END)
        if file.read(1) != b"\n":
            file.seek(0, os.SEEK_END)
            file.write(b"\n")
            file.flush()
            os.fsync(file.fileno())


def _save_checkpoint(file, signature, sample_id, result):
    record = {
        "signature": signature,
        "sample_id": sample_id,
        "result": result,
    }
    file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    file.flush()
    os.fsync(file.fileno())


def _sample_retry_delay(attempt):
    """Return bounded exponential backoff after a failed sample attempt."""
    return min(
        SAMPLE_RETRY_BASE_SECONDS * (2 ** max(0, attempt - 1)),
        SAMPLE_RETRY_MAX_SECONDS,
    )


def _is_nonretryable_image_error(error):
    message = f"{type(error).__name__}: {error}".lower()
    return any(
        marker in message
        for marker in (
            "data_inspection_failed",
            "inappropriate content",
            "content policy",
            "content_filter",
            "image length and width do not meet",
            "must be larger than 10",
        )
    )


def run_experiment(
    experiment,
    data,
    tips_model,
    prompt_learner,
    tips_device,
    inference_lock,
    baseline_results=None,
):
    print(
        f"\nRunning {experiment.name} (model={experiment.model_name}, "
        f"api={experiment.base_url}) with {experiment.threads} API threads "
        f"(request_timeout={TEST_API_TIMEOUT_SECONDS}s, "
        f"client_retries={TEST_API_MAX_RETRIES}) ...",
        flush=True,
    )
    metrics = MetricsAccumulator(prediction_threshold=0.5)
    samples = _indexed_samples(data)
    restored, checkpoint_path, signature = _restore_checkpoint(
        experiment, samples, metrics
    )
    results = list(restored.values())
    tasks = queue.Queue()
    for sample_id, item in samples:
        if sample_id not in restored:
            tasks.put((sample_id, item, 1))

    result_lock = threading.Lock()
    # sample_id -> list of {"attempt", "error_type", "error_message"} for failed
    # attempts that were retried. Included in the final checkpoint record so the
    # exact retry cause can be inspected after the run.
    retry_errors = {}
    progress = tqdm(total=len(data), initial=len(restored), desc=experiment.name)
    shared_agent = (
        None
        if experiment.has_tools
        else build_langchain_agent(
            model_name=experiment.model_name,
            base_url=experiment.base_url,
            api_key=experiment.api_key,
            timeout=TEST_API_TIMEOUT_SECONDS,
            max_retries=TEST_API_MAX_RETRIES,
            settings=evaluation_agent_settings(),
        )
    )
    fallback_agent = (
        build_langchain_agent(
            model_name=experiment.model_name,
            base_url=experiment.base_url,
            api_key=experiment.api_key,
            timeout=TEST_API_TIMEOUT_SECONDS,
            max_retries=TEST_API_MAX_RETRIES,
            settings=evaluation_agent_settings(),
        )
        if experiment.has_tools
        else None
    )

    def worker(worker_id, checkpoint_file):
        while True:
            try:
                sample_id, item, attempt = tasks.get_nowait()
            except queue.Empty:
                break
            image_path = item["image_path"]
            raw_image = None
            finalized = False
            tcrop_a_stats = {"call_count": 0, "image_count": 0}
            tcrop_ex_stats = {
                "call_count": 0,
                "image_count": 0,
                "candidate_count": 0,
            }
            tprior_stats = {"call_count": 0}
            try:
                with Image.open(image_path) as image:
                    raw_image = image.convert("RGB")
                original_size = raw_image.size
                fallback_reason = None
                try:
                    try:
                        if experiment.has_tools:
                            agent_tools = []
                            if experiment.enable_tcrop_a:
                                agent_tools.append(
                                    build_tcrop_a_tool(
                                        Path(image_path),
                                        tcrop_a_stats,
                                    )
                                )
                            if experiment.enable_tcrop_ex:
                                agent_tools.append(
                                    build_tcrop_ex_tool(
                                        Path(image_path),
                                        tcrop_ex_stats,
                                    )
                                )
                            if experiment.enable_tprior:
                                agent_tools.append(
                                    build_tprior_tool(
                                        tprior_stats,
                                        model_name=experiment.model_name,
                                        base_url=experiment.base_url,
                                        api_key=experiment.api_key,
                                    )
                                )
                            active_agent = build_langchain_agent(
                                agent_tools,
                                model_name=experiment.model_name,
                                base_url=experiment.base_url,
                                api_key=experiment.api_key,
                                timeout=TEST_API_TIMEOUT_SECONDS,
                                max_retries=TEST_API_MAX_RETRIES,
                                settings=evaluation_agent_settings(),
                            )
                        else:
                            active_agent = shared_agent
                        answer = run_langchain_agent(
                            active_agent,
                            [raw_image],
                            prompt=experiment.prompt,
                            product_name=str(item.get("category") or "unknown"),
                        )
                    except Exception as primary_error:
                        if (
                            not _is_nonretryable_image_error(primary_error)
                            or not experiment.has_tools
                        ):
                            raise
                        tqdm.write(
                            f"[{experiment.name}-{worker_id}] Tool image rejected "
                            "by the API; retrying with the original-only agent."
                        )
                        answer = run_langchain_agent(
                            fallback_agent,
                            [raw_image],
                            prompt=experiment.prompt,
                            product_name=str(item.get("category") or "unknown"),
                        )
                        fallback_reason = "tool_image_rejected"
                finally:
                    if raw_image is not None:
                        raw_image.close()
                        raw_image = None

                score, regions, parsed_answer = _normalize_agent_output(
                    answer,
                    original_size,
                )
                # Integrated optimal post-processing: fuse agent regions with TIPS
                # candidates for anomaly-predicted samples only (agent-gated NMS).
                if int(score >= metrics.prediction_threshold) == 1:
                    tips_payload = request_tips_payload_safe(image_path)
                    if tips_payload is not None:
                        regions = fuse_regions_with_tips(
                            regions,
                            tips_payload,
                            original_size,
                        )
                with result_lock:
                    pred_label = metrics.update(
                        dataset=item["dataset"],
                        label=item["label"],
                        score=score,
                        gt_bboxes=item["bbox"],
                        pred_boxes=[region["bbox_xyxy_original"] for region in regions],
                        original_size=original_size,
                    )
                    result = {
                        "sample_id": sample_id,
                        "image": image_path,
                        "dataset": item["dataset"],
                        "category": item["category"],
                        "label": item["label"],
                        "score": score,
                        "pred_label": pred_label,
                        "original_size": list(original_size),
                        "regions": regions,
                        "agent_answer": parsed_answer,
                        "attempts": attempt,
                        "retry_errors": retry_errors.get(sample_id, []),
                    }
                    if fallback_reason:
                        result["inference_fallback"] = fallback_reason
                    if experiment.has_crop_tools:
                        result["tcrop_a_call_count"] = tcrop_a_stats["call_count"]
                        result["tcrop_a_image_count"] = tcrop_a_stats["image_count"]
                        result["tcrop_ex_call_count"] = tcrop_ex_stats["call_count"]
                        result["tcrop_ex_image_count"] = tcrop_ex_stats["image_count"]
                        result["tcrop_ex_candidate_count"] = tcrop_ex_stats[
                            "candidate_count"
                        ]
                    if experiment.enable_tprior:
                        result["tprior_call_count"] = tprior_stats["call_count"]
                    results.append(result)
                    _save_checkpoint(checkpoint_file, signature, sample_id, result)
                    finalized = True
            except Exception as error:
                if raw_image is not None:
                    raw_image.close()
                invalid_output = isinstance(error, InvalidAgentOutputError)
                image_rejection = _is_nonretryable_image_error(error)
                if attempt < SAMPLE_MAX_ATTEMPTS:
                    delay = _sample_retry_delay(attempt)
                    error_record = {
                        "attempt": attempt,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    }
                    with result_lock:
                        retry_errors.setdefault(sample_id, []).append(error_record)
                    tqdm.write(
                        f"[{experiment.name}-{worker_id}] Attempt "
                        f"{attempt}/{SAMPLE_MAX_ATTEMPTS} failed for {image_path}: "
                        f"{type(error).__name__}: {error}. Retrying in {delay:.1f}s."
                    )
                    time.sleep(delay)
                    tasks.put((sample_id, item, attempt + 1))
                else:
                    skip_reason = (
                        "invalid_agent_output"
                        if invalid_output
                        else (
                            "api_image_rejection"
                            if image_rejection
                            else "retry_exhausted"
                        )
                    )
                    skipped = {
                        "sample_id": sample_id,
                        "image": image_path,
                        "dataset": item["dataset"],
                        "category": item["category"],
                        "label": item["label"],
                        "status": "skipped",
                        "skip_reason": skip_reason,
                        "attempts": attempt,
                        "error": str(error),
                    }
                    with result_lock:
                        results.append(skipped)
                        _save_checkpoint(checkpoint_file, signature, sample_id, skipped)
                        finalized = True
                    tqdm.write(
                        f"[{experiment.name}-{worker_id}] SKIPPED {image_path} after "
                        f"{attempt} attempts: {skip_reason}."
                    )
            finally:
                if finalized:
                    progress.update(1)

    remaining = tasks.qsize()
    thread_count = min(experiment.threads, remaining)
    _prepare_checkpoint_for_append(checkpoint_path)
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint_file:
        threads = [
            threading.Thread(
                target=worker,
                args=(
                    index + 1,
                    checkpoint_file,
                ),
                daemon=True,
            )
            for index in range(thread_count)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    progress.close()

    if len(results) != len(data):
        print(
            f"{experiment.name} incomplete: {len(results)}/{len(data)} samples saved. "
            f"Run the script again to resume from {checkpoint_path}"
        )
        return None

    extra_summary = {
        "evaluation_split": experiment.evaluation_split,
        "agent": _agent_stats(experiment, results),
        "post_processing": {
            "enabled": True,
            "method": "agent_gated_tips_nms",
            "note": (
                "Localization boxes are fused with TIPS candidates (agent-gated "
                f"NMS, agent score {FUSION_AGENT_SCORE}, NMS IoU {FUSION_NMS_IOU}, "
                f"max {FUSION_MAX_REGIONS} regions)."
            ),
        },
    }
    if experiment.adapter_sha256 is not None:
        extra_summary["adapter_sha256"] = experiment.adapter_sha256
    if experiment.has_crop_tools and baseline_results is not None:
        extra_summary["paired_comparison"] = _paired_comparison(
            baseline_results,
            results,
            data,
        )
    metrics.finalize(
        experiment.output_path,
        extra_summary=extra_summary,
    )
    return results


class TipsLocalizationMetricsAccumulator:
    """Evaluate the standalone TIPS experiment with its original metrics."""

    def __init__(self):
        self.records = []

    def update(
        self,
        *,
        dataset,
        label,
        score,
        gt_bboxes,
        pred_boxes,
        original_size,
    ):
        label = int(label)
        score = float(score)
        best_iou = None
        if label == 1:
            width, height = original_size
            best_iou = max(
                (
                    bbox_iou(
                        norm_bbox_to_xyxy(gt_bbox, width, height),
                        pred_box,
                    )
                    for gt_bbox in gt_bboxes
                    for pred_box in pred_boxes
                ),
                default=0.0,
            )
        self.records.append(
            {
                "dataset": dataset,
                "label": label,
                "score": score,
                "pred_label": int(score >= TIPS_CLASSIFICATION_THRESHOLD),
                "best_iou": best_iou,
                "candidate_count": len(pred_boxes),
            }
        )

    @staticmethod
    def _summarize(records):
        defect_ious = np.asarray(
            [record["best_iou"] for record in records if record["label"] == 1],
            dtype=np.float64,
        )
        normal_records = [record for record in records if record["label"] == 0]
        result = {
            "samples": len(records),
            "defect_images": int(defect_ious.size),
            "normal_images": len(normal_records),
        }
        if defect_ious.size:
            result.update(
                {
                    "mean_iou": round(float(defect_ious.mean()), 4),
                    "iou_0.1": round(float(np.mean(defect_ious > 0.1)), 4),
                    "iou_0.3": round(float(np.mean(defect_ious > 0.3)), 4),
                }
            )
        if normal_records:
            empty_rate = np.mean(
                [record["candidate_count"] == 0 for record in normal_records]
            )
            result.update(
                {
                    "normal_empty_candidate_rate": round(float(empty_rate), 4),
                    "normal_false_candidate_rate": round(float(1.0 - empty_rate), 4),
                }
            )
        return result

    @staticmethod
    def _classification_metrics(records):
        labels = [record["label"] for record in records]
        predictions = [record["pred_label"] for record in records]
        return {
            "balanced_accuracy": round(
                float(balanced_accuracy_score(labels, predictions)), 4
            ),
            "anomaly_recall": round(
                float(
                    recall_score(
                        labels,
                        predictions,
                        pos_label=1,
                        zero_division=0,
                    )
                ),
                4,
            ),
            "f1_score": round(float(f1_score(labels, predictions, zero_division=0)), 4),
        }

    def finalize(self, output_path, extra_summary=None):
        if not self.records:
            raise ValueError("No successfully evaluated TIPS samples")
        grouped = defaultdict(list)
        for record in self.records:
            grouped[record["dataset"]].append(record)

        per_dataset = {}
        classification_results = []
        for dataset, records in sorted(grouped.items()):
            classification = self._classification_metrics(records)
            classification_results.append(classification)
            per_dataset[dataset] = {
                **self._summarize(records),
                **classification,
            }

        labels = [record["label"] for record in self.records]
        scores = [record["score"] for record in self.records]
        summary = {
            "per_dataset": per_dataset,
            "macro_average": {
                name: round(
                    float(np.mean([result[name] for result in classification_results])),
                    4,
                )
                for name in ("balanced_accuracy", "anomaly_recall", "f1_score")
            },
            "global_auroc": (
                round(float(roc_auc_score(labels, scores)), 4)
                if len(set(labels)) == 2
                else None
            ),
            "classification_diagnostics": {
                "score": TIPS_CLASSIFICATION_SCORE,
                "threshold": TIPS_CLASSIFICATION_THRESHOLD,
                "used_for_best_checkpoint_selection": False,
            },
            "localization": self._summarize(self.records),
        }
        if extra_summary:
            summary.update(extra_summary)

        print("\nTIPS classification diagnostics (not used for best.pth selection)")
        for name, value in summary["macro_average"].items():
            print(f"  {name}: {value}")
        if summary["global_auroc"] is not None:
            print(f"  global_auroc: {summary['global_auroc']}")
        print("\nTIPS localization")
        for name, value in summary["localization"].items():
            print(f"  {name}: {value}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved: {output_path}")
        return summary


def _evaluation_dataset(split):
    normalized = str(split).strip().lower()
    if normalized == "validation":
        return normalized, VAL_JSON
    if normalized == "test":
        return normalized, TEST_JSON
    raise ValueError("evaluation_split must be 'validation' or 'test'")


def _experiments_for_split(experiments, split):
    if split == "validation":
        return tuple(experiments)
    return tuple(
        replace(
            experiment,
            evaluation_split=split,
            output_path=experiment.output_path.with_name(
                f"{experiment.output_path.stem}_test{experiment.output_path.suffix}"
            ),
        )
        for experiment in experiments
    )


def tips_ide_config(evaluation_split=EVALUATION_SPLIT):
    """Build the standalone TIPS experiment configuration."""
    split, dataset_path = _evaluation_dataset(evaluation_split)
    return SimpleNamespace(
        test_json=dataset_path,
        evaluation_split=split,
        output=SUMMARY_DIR
        / ("tips_summary.json" if split == "validation" else "tips_summary_test.json"),
        zero_shot_config=None,
        checkpoint=TIPS_CHECKPOINT,
        max_samples=TIPS_BENCHMARK_MAX_SAMPLES,
    )


def _load_tips_benchmark_config(args):
    metadata = request_tips_metadata()
    args.remote_metadata = metadata
    args.checkpoint = metadata["checkpoint"]
    args.model_path = metadata["model_path"]
    args.seed = int(metadata.get("seed", 0))
    args.zero_shot_config = metadata.get("config")
    args.zero_shot_config_sha256 = metadata.get("config_sha256")
    args.zero_shot_metadata = {
        "selected_epoch": metadata.get("selected_epoch"),
        "step": metadata.get("checkpoint_step"),
        "source_split": metadata.get("source_split", {}),
    }
    args.evaluation_protocol = metadata["protocol"]
    args.crop_config = tips.CandidateCropConfig(**metadata["candidate_crop_config"])
    return args


def _tips_checkpoint_path(output_path, signature):
    return CHECKPOINT_DIR / f"{output_path.stem}_checkpoint_{signature[:12]}.jsonl"


def _tips_evaluation_signature(args, samples, crop_config):
    sample_ids = [sample_id for sample_id, _ in samples]
    sample_set_hash = hashlib.sha256(
        json.dumps(sample_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload = {
        "model": "TIPS",
        "checkpoint_sha256": args.remote_metadata["checkpoint_sha256"],
        "test_file": str(args.test_json.resolve()),
        "sample_set_hash": sample_set_hash,
        "seed": args.seed,
        "image_size": args.remote_metadata["image_size"],
        "classification_score": TIPS_CLASSIFICATION_SCORE,
        "classification_threshold": TIPS_CLASSIFICATION_THRESHOLD,
        "candidate_crop_config": vars(crop_config),
        "zero_shot_config_sha256": args.zero_shot_config_sha256,
        "service_protocol": args.remote_metadata["protocol"],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _restore_tips_checkpoint(path, signature, samples, metrics):
    items_by_id = dict(samples)
    restored = {}
    invalid_lines = 0
    if not path.is_file():
        return restored

    with path.open("rb") as file:
        for line in file:
            try:
                record = json.loads(line.decode("utf-8"))
                sample_id = record["sample_id"]
                result = record["result"]
                if (
                    record["signature"] != signature
                    or sample_id not in items_by_id
                    or not isinstance(result, dict)
                ):
                    continue
                item = items_by_id[sample_id]
                metrics.update(
                    dataset=item["dataset"],
                    label=item["label"],
                    score=result["score"],
                    gt_bboxes=item["bbox"],
                    pred_boxes=result["pred_boxes"],
                    original_size=result["original_size"],
                )
                restored[sample_id] = result
            except (
                KeyError,
                TypeError,
                ValueError,
                UnicodeDecodeError,
                json.JSONDecodeError,
            ):
                invalid_lines += 1
    if restored:
        print(f"Resumed {len(restored)}/{len(samples)} TIPS samples from {path}")
    if invalid_lines:
        print(f"Ignored {invalid_lines} invalid TIPS checkpoint line(s)")
    return restored


def _tips_sample_seed(base_seed, sample_id):
    suffix = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16)
    return (base_seed + suffix) % (2**31)


def _evaluate_tips_sample(
    item,
    sample_id,
    model,
    prompt_learner,
    device,
    seed,
    crop_config,
):
    image_path = Path(item["image_path"])
    if not image_path.is_file():
        raise FileNotFoundError(f"Validation image not found: {image_path}")

    sample_seed = _tips_sample_seed(seed, sample_id)
    payload = request_tips_analysis(
        image_path,
        seed=sample_seed,
        derive_path_seed=False,
    )
    candidates = payload["candidates"]
    score = float(payload["score"])
    return {
        "image": str(image_path),
        "dataset": item["dataset"],
        "category": item["category"],
        "label": int(item["label"]),
        "score": score,
        "score_name": TIPS_CLASSIFICATION_SCORE,
        "pred_label": int(score >= TIPS_CLASSIFICATION_THRESHOLD),
        "original_size": list(payload["original_size"]),
        "pred_boxes": [candidate["bbox_xyxy_original"] for candidate in candidates],
        "candidate_regions": candidates,
    }


def run_tips_experiment(
    args=None,
    *,
    model=None,
    prompt_learner=None,
    loaded_device=None,
):
    """Run the former Test_tips.py experiment from the unified entry point."""
    args = _load_tips_benchmark_config(args or tips_ide_config())
    if args.max_samples is not None and args.max_samples < 1:
        raise ValueError("TIPS_BENCHMARK_MAX_SAMPLES must be at least 1")
    if not args.test_json.is_file():
        raise FileNotFoundError(f"Test JSON not found: {args.test_json}")
    with args.test_json.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list) or not data:
        raise ValueError("Test JSON must contain a non-empty list")
    if args.max_samples is not None:
        data = data[: args.max_samples]

    metrics = TipsLocalizationMetricsAccumulator()
    samples = _indexed_samples(data)
    signature = _tips_evaluation_signature(args, samples, args.crop_config)
    checkpoint_path = _tips_checkpoint_path(args.output, signature)
    restored = _restore_tips_checkpoint(
        checkpoint_path,
        signature,
        samples,
        metrics,
    )
    _prepare_checkpoint_for_append(checkpoint_path)

    with checkpoint_path.open("a", encoding="utf-8") as checkpoint_file:
        for sample_id, item in tqdm(samples, desc="tips"):
            if sample_id in restored:
                continue
            result = _evaluate_tips_sample(
                item,
                sample_id,
                model,
                prompt_learner,
                None,
                args.seed,
                args.crop_config,
            )
            metrics.update(
                dataset=item["dataset"],
                label=item["label"],
                score=result["score"],
                gt_bboxes=item["bbox"],
                pred_boxes=result["pred_boxes"],
                original_size=result["original_size"],
            )
            _save_checkpoint(checkpoint_file, signature, sample_id, result)

    return metrics.finalize(
        args.output,
        extra_summary={
            "evaluation_split": getattr(args, "evaluation_split", "validation"),
            "zero_shot_protocol": {
                "name": args.evaluation_protocol,
                "config": (
                    str(args.zero_shot_config) if args.zero_shot_config else None
                ),
                "config_sha256": args.zero_shot_config_sha256,
                "selected_source_epoch": args.zero_shot_metadata["selected_epoch"],
                "checkpoint_step": args.zero_shot_metadata.get("step"),
                "source_dataset": args.zero_shot_metadata.get("source_split", {}).get(
                    "source_dataset"
                ),
                "target_samples": len(data),
            },
        },
    )


def main(
    experiments=EXPERIMENTS,
    run_tips=True,
    evaluation_split=EVALUATION_SPLIT,
):
    evaluation_split, evaluation_json = _evaluation_dataset(evaluation_split)
    experiments = _experiments_for_split(experiments, evaluation_split)
    for experiment in experiments:
        if not experiment.api_key or not experiment.base_url:
            raise RuntimeError(
                f"Missing API configuration for experiment '{experiment.name}' "
                f"(model={experiment.model_name}); check Utils/API_Agent (WSL2.txt) "
                "for the remote Ali API or the LOCAL_API_* settings."
            )
    if NUM_ALI_THREADS < 1 or LOCAL_NUM_THREADS < 1:
        raise ValueError("NUM_ALI_THREADS and LOCAL_NUM_THREADS must be at least 1")

    with evaluation_json.open(encoding="utf-8") as file:
        data = json.load(file)
    print(
        f"Evaluation split: {evaluation_split}; samples={len(data)}; "
        f"dataset={evaluation_json}"
    )
    print("Experiments:")
    for experiment in experiments:
        tool_names = []
        if experiment.enable_tcrop_a:
            tool_names.append("tcrop_a")
        if experiment.enable_tcrop_ex:
            tool_names.append("tcrop_ex")
        if experiment.enable_tprior:
            tool_names.append("tprior")
        tools = ",".join(tool_names) if tool_names else "none"
        print(
            f"  - {experiment.name}: model={experiment.model_name}, "
            f"tools={tools}, api={experiment.base_url}"
        )

    checked_endpoints = set()
    for experiment in experiments:
        endpoint_model = (experiment.base_url, experiment.model_name)
        if endpoint_model in checked_endpoints:
            continue
        checked_endpoints.add(endpoint_model)
        _check_api_endpoint(
            experiment.base_url,
            experiment.api_key,
            experiment.model_name,
        )

    if any(experiment.enable_tprior for experiment in experiments):
        _check_qwen2b_ready()

    needs_tips = any(experiment.enable_tcrop_ex for experiment in experiments)
    if needs_tips:
        _configure_tips()
    tips_model, prompt_learner, tips_device = None, None, None
    inference_lock = threading.Lock()
    baseline_results = None
    all_agent_experiments_completed = True
    for experiment in experiments:
        results = run_experiment(
            experiment,
            data,
            tips_model,
            prompt_learner,
            tips_device,
            inference_lock,
            baseline_results=baseline_results,
        )
        if results is None:
            all_agent_experiments_completed = False
            break
        if not experiment.has_tools:
            baseline_results = results

    if run_tips and all_agent_experiments_completed:
        run_tips_experiment(
            args=tips_ide_config(evaluation_split),
            model=tips_model,
            prompt_learner=prompt_learner,
            loaded_device=tips_device,
        )


if __name__ == "__main__":
    main()
