#!/usr/bin/env python3
"""Collect teacher-agent inspection trajectories for the SFT warm-start stage.

Pipeline stage 0 (before GRPO RL in ``Train/LangChain_Agent_RL.py``):
run this script with the teacher model (default ``qwen3.8-max`` through the
Ali OpenAI-compatible API) over a class-balanced subset of the training pool
and store one trajectory per sample under ``Train/sft_data/``.

Balanced sampling (round-robin by bucket)
-----------------------------------------
* NG samples are bucketed by ``(category, tuple(sorted(defect_type)))``;
  OK samples form one ``(category, ("OK",))`` bucket per product.
* One *round* takes exactly one sample from every non-empty bucket (the user
  rule: a device with defect counts 2,3,3,4,5 first samples the count-2
  defect once, then one sample of every other defect — one round = one per
  defect type). Buckets are visited in ascending *remaining* count so the
  least represented class is always sampled first.
* Because every class is visited once per round, the class distribution stays
  balanced at *any* interruption point (quota / Ctrl-C).

Quota / error discipline
------------------------
* Samples in each balanced round are collected concurrently. ``--workers``
  controls the number of in-flight episodes (default from config: 50).
* Before any teacher request, require a non-empty Tprior retrieval, the
  configured Qwen3-VL-2B model in ``/models``, and a real 16-token compressor
  reply. A broken tool service aborts before new trajectories are collected.
* Stop gracefully (exit code 0, summary written) when:
    - ``--limit`` / ``--max-rounds`` samples are done,
    - the API reports a quota / balance / token-exhaustion error
      (``quota``/``balance``/``insufficient``/``exhausted``/``额度``/``余额``...).
* Transient errors (429 rate-limit, 5xx, timeouts, connection resets) are
  retried with exponential backoff; a sample that still fails is marked
  ``failed`` and the run continues. Nothing is ever retried after a quota
  stop. ``fatal`` errors (401/403/404/400, e.g. wrong model name) abort with
  exit code 2 so no tokens are wasted on a broken configuration.

Resume / crash safety
---------------------
* Per-sample trajectory JSON + images are written atomically immediately
  after collection; ``done.jsonl`` records finished sample ids and
  ``progress.json`` carries counters. Restarting with ``--resume`` skips
  finished ids and replays the identical deterministic plan.
* A sample that was popped by the plan but crashed before being saved is
  simply re-planned on resume (the plan is derived from the done set, no
  in-memory state is trusted).

Teacher
-------
The remote Ali endpoint is resolved from ``WSL2.txt`` (ali-url / ali-api),
and the model name comes from ``sft_config.json`` (``qwen3.8-max``).

Output layout (under ``Train/sft_data/``)
-----------------------------------------
``trajectories/<sample_id>.json``   one teacher episode per sample
``images/<sample_id>/*.png``        tcrop_a/tcrop_ex crop images re-saved
``done.jsonl`` / ``failed.jsonl``   finished / permanently-failed sample ids
``progress.json``                   rounds, stop reason, coverage, tool stats

Usage examples
--------------
    # Collect/resume all teacher trajectories:
    python Train/SFT_data.py

    # Optional concurrency / sample / round limits:
    python Train/SFT_data.py --workers 20
    python Train/SFT_data.py --limit 300
    python Train/SFT_data.py --max-rounds 20
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

SCRIPT_PATH = Path(__file__).resolve()
TRAIN_DIR = SCRIPT_PATH.parent
PROJECT_ROOT = TRAIN_DIR.parent
TOOLS_DIR = PROJECT_ROOT / "Tools"
TCROP_DIR = TOOLS_DIR / "Tcrop"
TIPS_DIR = TCROP_DIR / "TipsV2-ZALD"
TPRIOR_DIR = TOOLS_DIR / "Tprior"
DEFAULT_CONFIG = TRAIN_DIR / "sft_config.json"
DEFAULT_SFT_DATA_DIR = TRAIN_DIR / "sft_data"

QUOTA_MARKERS = (
    "quota",
    "balance",
    "insufficient",
    "exhausted",
    "billing",
    "arrearage",
    "overdue",
    "allocationquota",
    "usage limit",
    "无余额",
    "余额不足",
    "额度",
    "额度不足",
    "token 不足",
    "tokens不足",
)
TOOL_PREFLIGHT_TIMEOUT_SECONDS = 120.0

EXIT_OK = 0  # graceful stop (completed / quota / ctrl-c)
EXIT_HARD_ERROR = 1  # unexpected internal error
EXIT_CONFIG_ERROR = 2  # broken configuration (wrong model name, auth, ...)


@dataclass(frozen=True)
class PoolSample:
    image_path: str
    dataset: str
    category: str
    label: int
    defect_type: tuple[str, ...]
    bbox: tuple[Any, ...]
    group_id: str

    @property
    def sample_id(self) -> str:
        return self.image_path

    @property
    def bucket_key(self) -> tuple[str, tuple[str, ...]]:
        """NG: (category, sorted defect types); OK: (category, ("OK",))."""
        if self.label == 0:
            return (self.category, ("OK",))
        return (self.category, tuple(sorted(self.defect_type)))


def load_pool(path: Path) -> list[PoolSample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"pool must be a JSON list: {path}")
    samples: list[PoolSample] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"pool item {index} is not an object: {path}")
        defect = item.get("defect_type") or []
        bbox = item.get("bbox") or []
        samples.append(
            PoolSample(
                image_path=str(item["image_path"]),
                dataset=str(item.get("dataset", "")),
                category=str(item.get("category", "unknown")),
                label=int(item.get("label", -1)),
                defect_type=tuple(str(value) for value in defect),
                bbox=tuple(bbox),
                group_id=str(item.get("group_id", "")),
            )
        )
    return samples


def resolve_image_path(raw: str, image_root: str | None) -> str | None:
    """Resolve a pool image path (absolute or relative to project root)."""
    path = Path(raw)
    if path.is_absolute():
        return raw if path.is_file() else None
    for base in (image_root, str(PROJECT_ROOT)):
        if not base:
            continue
        candidate = Path(base) / path
        if candidate.is_file():
            return str(candidate)
    return None


def build_buckets(
    samples: Iterable[PoolSample], include_ok: bool
) -> dict[tuple[str, tuple[str, ...]], list[PoolSample]]:
    """Deterministically bucket samples; OK samples are one bucket per product."""
    buckets: dict[tuple[str, tuple[str, ...]], list[PoolSample]] = {}
    for sample in samples:
        if sample.label == 0 and not include_ok:
            continue
        key = sample.bucket_key
        bucket = buckets.setdefault(key, [])
        bucket.append(sample)
    for bucket in buckets.values():
        bucket.sort(key=lambda s: (s.group_id, s.image_path))
    return buckets


def rounds_plan(
    buckets: dict[tuple[str, tuple[str, ...]], list[PoolSample]],
    done_ids: set[str],
    failed_ids: set[str],
) -> Iterable[list[PoolSample]]:
    """Yield one round at a time: exactly one sample per non-empty bucket.

    Buckets are visited by ascending remaining count (tie: category, class),
    so the least represented class is sampled first, per the user rule. The
    plan is derived purely from the done/failed sets, which makes interruption
    and resume exact: a crashed-in-the-middle sample is re-planned on resume.
    """
    # Keep the plan self-contained instead of mutating caller-owned state.
    pending = {
        key: [
            sample
            for sample in bucket
            if sample.sample_id not in done_ids and sample.sample_id not in failed_ids
        ]
        for key, bucket in buckets.items()
    }
    pending = {key: samples for key, samples in pending.items() if samples}
    heads = {key: 0 for key in pending}
    while heads:
        plan: list[PoolSample] = []
        for key in sorted(
            heads,
            key=lambda k: (len(pending[k]) - heads[k], k[0], k[1]),
        ):
            plan.append(pending[key][heads[key]])
        yield plan
        # A yielded plan is a snapshot and advances independently of caller
        # side effects.  Newly completed ids are still recorded for resume,
        # while this invocation remains finite for dry-run/test consumers.
        for key in list(heads):
            heads[key] += 1
            if heads[key] >= len(pending[key]):
                del heads[key]


def _sample_bucket(sample: PoolSample) -> str:
    category, cls = sample.bucket_key
    return f"{category}/{'+'.join(cls)}"


# ---------------------------------------------------------------------------
# Trajectory serialization (LangChain state -> portable JSON)
# ---------------------------------------------------------------------------


def _save_image_data_url(
    url: str, images_dir: Path, message_index: int, block_index: int, image_class
) -> str | None:
    """Decode a ``data:image/...;base64,...`` block and persist it as PNG."""
    if not isinstance(url, str) or "base64," not in url:
        return None
    try:
        payload = url.split("base64,", 1)[1]
        raw = base64.b64decode(payload)
    except (ValueError, TypeError):
        return None
    digest = hashlib.sha1(raw).hexdigest()[:10]
    relative = Path("images") / images_dir.name / f"{message_index:02d}_{digest}.png"
    path = images_dir / f"{message_index:02d}_{digest}.png"
    try:
        if not path.is_file():
            image = image_class.open(io.BytesIO(raw))
            image.convert("RGB").save(path, format="PNG")
    except Exception:
        return None
    return str(relative)


def serialize_messages(
    state,
    prompt: str,
    input_image_path: str,
    input_image_url: str,
    images_dir: Path,
    image_class,
) -> list[dict[str, Any]]:
    """Convert the LangGraph final state messages into portable JSON blocks.

    Crop images (tcrop_a / tcrop_ex tool results) are decoded and re-saved as
    PNG files under ``Train/sft_data/images/<sample_id>/``; the input image is
    referenced by its original path instead of being duplicated.
    """
    from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

    messages: list[dict[str, Any]] = []
    for message_index, message in enumerate(state.get("messages", [])):
        if isinstance(message, SystemMessage):
            continue
        if isinstance(message, AIMessage):
            tool_calls = getattr(message, "tool_calls", None) or []
            content, _ = _serialize_content(
                getattr(message, "content", ""),
                images_dir,
                message_index,
                input_image_url,
                input_image_path,
                image_class,
            )
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "type": "tool_call",
                        "content": content,
                        "tool_calls": [
                            {
                                "name": str(call.get("name", "")),
                                "arguments": call.get("args", {}),
                            }
                            for call in tool_calls
                        ],
                    }
                )
            else:
                messages.append(
                    {"role": "assistant", "type": "final", "content": content}
                )
            continue
        if isinstance(message, ToolMessage):
            content, _ = _serialize_content(
                getattr(message, "content", ""),
                images_dir,
                message_index,
                input_image_url,
                input_image_path,
                image_class,
            )
            messages.append(
                {
                    "role": "tool",
                    "name": str(getattr(message, "name", "") or ""),
                    "content": content,
                }
            )
            continue
        # HumanMessage (the initial inspection request).
        content, _ = _serialize_content(
            getattr(message, "content", ""),
            images_dir,
            message_index,
            input_image_url,
            input_image_path,
            image_class,
        )
        messages.append({"role": "user", "content": content})
    return messages


def _serialize_content(
    content,
    images_dir: Path,
    message_index: int,
    input_image_url: str,
    input_image_path: str,
    image_class,
):
    """Serialize one message content into text/image blocks."""
    blocks: list[dict[str, Any]] = []
    if isinstance(content, str):
        return [{"type": "text", "text": content}], blocks
    if not isinstance(content, list):
        return [{"type": "text", "text": str(content)}], blocks
    for block_index, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text" and "text" in block:
            blocks.append({"type": "text", "text": str(block["text"])})
            continue
        url = None
        if block_type == "image_url":
            image_url = block.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else None
        elif block_type in {"image", "input_image"}:
            url = block.get("url") or block.get("image_url") or block.get("image")
            if isinstance(url, dict):
                url = url.get("url")
        if url:
            if url == input_image_url:
                blocks.append(
                    {"type": "image", "kind": "input", "file": input_image_path}
                )
            else:
                saved = _save_image_data_url(
                    str(url), images_dir, message_index, block_index, image_class
                )
                if saved:
                    blocks.append({"type": "image", "kind": "tool", "file": saved})
                else:
                    blocks.append(
                        {"type": "text", "text": "[image could not be saved]"}
                    )
        else:
            blocks.append(
                {"type": "text", "text": f"[unsupported block type {block_type!r}]"}
            )
    return blocks, blocks


# ---------------------------------------------------------------------------
# Agent construction and collection
# ---------------------------------------------------------------------------


def tool_symbols():
    """Lazily import project agent/tool symbols (mirrors Train/LangChain_Agent_RL)."""
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(TOOLS_DIR))
    sys.path.insert(0, str(TRAIN_DIR))
    sys.path.insert(0, str(TCROP_DIR))
    sys.path.insert(0, str(TIPS_DIR))
    sys.path.insert(0, str(TPRIOR_DIR))
    from PIL import Image  # noqa: F401
    from Tcrop import build_tcrop_a_tool  # noqa: F401
    from Tcrop_ex import build_tcrop_ex_tool  # noqa: F401
    from Tprior import build_tprior_tool  # noqa: F401

    from Utils.API_Agent import get_ali_config  # noqa: F401
    from Utils.config import AGENT_DEFAULTS, tool_settings  # noqa: F401
    from Utils.Langchain_Agent import (  # noqa: F401
        SYSTEM_PROMPT,
        USER_PROMPT,
        InspectionAnswer,
        agent_recursion_limit,
        build_langchain_agent,
        image_to_data_url,
    )

    return {
        "build_tcrop_a_tool": build_tcrop_a_tool,
        "build_tcrop_ex_tool": build_tcrop_ex_tool,
        "build_tprior_tool": build_tprior_tool,
        "get_ali_config": get_ali_config,
        "InspectionAnswer": InspectionAnswer,
        "SYSTEM_PROMPT": SYSTEM_PROMPT,
        "USER_PROMPT": USER_PROMPT,
        "agent_recursion_limit": agent_recursion_limit,
        "build_langchain_agent": build_langchain_agent,
        "image_to_data_url": image_to_data_url,
        "AGENT_DEFAULTS": AGENT_DEFAULTS,
        "tool_settings": tool_settings,
        "Image": Image,
    }


def build_teacher_agent(symbols, sample_path: str, mode_config: dict[str, Any]):
    """Mirror the RL rollout agent: tcrop_a + tcrop_ex + tprior, same limits."""
    tool_settings = symbols["AGENT_DEFAULTS"]
    max_tool_calls = int(tool_settings.get("max_tool_calls", 5))
    max_tcrop_ex_calls = int(tool_settings.get("max_tcrop_ex_calls", 1))
    tcrop_a_stats = {"call_count": 0, "image_count": 0}
    tcrop_ex_stats = {"call_count": 0, "image_count": 0, "candidate_count": 0}
    tprior_stats = {"call_count": 0}
    tools = [
        symbols["build_tcrop_a_tool"](
            sample_path, stats=tcrop_a_stats, max_calls=max_tool_calls
        ),
        symbols["build_tcrop_ex_tool"](
            sample_path, stats=tcrop_ex_stats, max_calls=max_tcrop_ex_calls
        ),
        symbols["build_tprior_tool"](tprior_stats),
    ]
    # Only emit decoding keys the remote Ali API is known to accept: the
    # explicit temperature/max_tokens overrides below; none of
    # presence_penalty/top_k/etc. are passed. The agent-flow keys
    # (max_tool_calls / max_tcrop_ex_calls / recent_tcrop_a_images) are NOT
    # sent to the API — they drive the same middleware/tool limits and the
    # tcrop_a image window that the RL rollout uses, so teacher context
    # matches the student's rollout context.
    agent = symbols["build_langchain_agent"](
        tools,
        model_name=str(mode_config["model"]),
        base_url=str(mode_config["base_url"]),
        api_key=str(mode_config["api_key"]),
        temperature=float(mode_config.get("temperature", 0.9)),
        max_tokens=int(mode_config.get("max_completion_tokens", 1024)),
        settings={
            "timeout": float(mode_config.get("timeout", 300.0)),
            "max_tool_calls": int(tool_settings.get("max_tool_calls", 5)),
            "max_tcrop_ex_calls": int(tool_settings.get("max_tcrop_ex_calls", 1)),
            "recent_tcrop_a_images": int(tool_settings.get("recent_tcrop_a_images", 6)),
        },
        max_retries=0,  # retries are handled here with explicit backoff/classification
    )
    from langchain_core.utils.function_calling import convert_to_openai_tool

    tool_schemas = [convert_to_openai_tool(tool) for tool in tools]
    tool_schemas.append(convert_to_openai_tool(symbols["InspectionAnswer"]))
    return (
        agent,
        {
            "tcrop_a": tcrop_a_stats,
            "tcrop_ex": tcrop_ex_stats,
            "tprior": tprior_stats,
        },
        tool_schemas,
    )


def classify_error(error: BaseException) -> str:
    """Classify an exception as retryable / quota / fatal."""
    text = f"{type(error).__name__}: {error}".lower()
    if any(marker in text for marker in QUOTA_MARKERS):
        return "quota"
    status_code = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if isinstance(status_code, int):
        if status_code == 429:
            return "retryable"
        if status_code in {500, 502, 503, 504, 408}:
            return "retryable"
        if status_code in {400, 401, 403, 404, 405}:
            return "fatal"
    if code in {"rate_limit_exceeded", "throttling"}:
        return "retryable"
    lowered_type = type(error).__name__.lower()
    if any(
        token in lowered_type
        for token in ("timeout", "connection", "apiconnection", "apistatus")
    ):
        return "retryable"
    if "timeout" in text or "connection" in text or "try again" in text:
        return "retryable"
    return "retryable"  # unknown: retry, then mark the sample failed


def check_tool_services(
    settings: dict[str, Any], timeout: float = TOOL_PREFLIGHT_TIMEOUT_SECONDS
) -> None:
    """Fail before teacher collection unless Tprior retrieval/compression works."""
    service_url = str(
        settings.get("RECOG_SERVICE_URL", "http://127.0.0.1:8001")
    ).rstrip("/")
    retrieve_url = str(settings.get("TPRIOR_URL") or f"{service_url}/retrieve")
    qwen_url = str(
        settings.get("QWEN3_VL_2B_SERVICE_URL", "http://127.0.0.1:8002/v1")
    ).rstrip("/")
    qwen_key = str(settings.get("QWEN3_VL_2B_API_KEY", "EMPTY"))
    qwen_model = str(
        settings.get("QWEN3_VL_2B_MODEL_NAME", "Qwen3-VL-2B-Instruct")
    )
    deadline = time.monotonic() + timeout

    print(f"checking Tprior retrieval: {retrieve_url}", flush=True)
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        try:
            response = requests.post(
                retrieve_url,
                json={
                    "query": "button_battery: common defects and visual signatures"
                },
                timeout=min(10.0, max(1.0, timeout)),
            )
            response.raise_for_status()
            payload = response.json()
            data = payload.get("data") if isinstance(payload, dict) else None
            if isinstance(data, str) and data.strip():
                break
            last_error = RuntimeError("knowledge service returned no non-empty data")
        except Exception as error:  # noqa: BLE001 - retried until deadline
            last_error = error
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    else:
        raise _FatalConfigError(
            f"Tprior retrieval is not usable at {retrieve_url}: {last_error}"
        ) from last_error

    print(
        f"checking Tprior compressor: {qwen_url} (model={qwen_model})",
        flush=True,
    )
    headers = {"Authorization": f"Bearer {qwen_key}"}
    last_error = None
    while time.monotonic() < deadline:
        try:
            response = requests.get(
                f"{qwen_url}/models", headers=headers, timeout=5.0
            )
            response.raise_for_status()
            model_payload = response.json()
            model_ids = {
                item.get("id")
                for item in (model_payload.get("data") or [])
                if isinstance(item, dict)
            }
            if qwen_model not in model_ids:
                raise RuntimeError(
                    f"served models {sorted(str(value) for value in model_ids)} "
                    f"do not include {qwen_model}"
                )
            response = requests.post(
                f"{qwen_url}/chat/completions",
                headers=headers,
                json={
                    "model": qwen_model,
                    "messages": [
                        {"role": "user", "content": "Reply with exactly: OK"}
                    ],
                    "max_tokens": 16,
                    "temperature": 0,
                },
                timeout=min(20.0, max(1.0, timeout)),
            )
            response.raise_for_status()
            payload = response.json()
            content = (
                payload.get("choices", [{}])[0].get("message", {}).get("content", "")
                if isinstance(payload, dict)
                else ""
            )
            if isinstance(content, str) and content.strip():
                print("tool-service preflight OK", flush=True)
                return
            last_error = RuntimeError("Qwen3-VL-2B returned an empty reply")
        except Exception as error:  # noqa: BLE001 - retried until deadline
            last_error = error
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    raise _FatalConfigError(
        f"Tprior compressor is not usable at {qwen_url}: {last_error}"
    ) from last_error


def collect_sample(
    symbols,
    agent_factory,
    sample: PoolSample,
    resolved_path: str,
    mode_config: dict[str, Any],
    sft_dir: Path,
    max_retries: int,
    retry_base: float,
    retry_max: float,
) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    """Run one teacher episode and persist the trajectory JSON atomically."""
    sample_dir = sft_dir / "images" / _slug(sample.sample_id)
    sample_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = sft_dir / "trajectories" / f"{_slug(sample.sample_id)}.json"

    prompt = symbols["USER_PROMPT"]
    if "{product_name}" in prompt:
        prompt = prompt.replace("{product_name}", sample.category)
    with symbols["Image"].open(resolved_path) as opened:
        image = opened.convert("RGB")
    input_image_url = symbols["image_to_data_url"](image)
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": input_image_url}},
    ]

    last_error: BaseException | None = None
    attempt = 0
    while True:
        try:
            # Tools contain per-episode nonlocal call counters.  Rebuild them
            # for every retry so a failed request cannot consume the next
            # attempt's tool budget or contaminate its statistics.
            agent, tool_stats, tool_schemas = agent_factory()
            state = agent.invoke(
                {"messages": [{"role": "user", "content": content}]},
                config={
                    "configurable": {"thread_id": str(uuid.uuid4())},
                    "recursion_limit": symbols["agent_recursion_limit"](),
                },
            )
            answer = state.get("structured_response")
            schema_valid = answer is not None
            if not schema_valid:
                raise RuntimeError("no structured_response returned by the agent")
            break
        except BaseException as error:  # noqa: BLE001 - deliberate: classify below
            if isinstance(error, KeyboardInterrupt):
                raise
            last_error = error
            category = classify_error(error)
            if category == "quota":
                raise _QuotaExhausted(str(error)) from error
            if category == "fatal":
                raise _FatalConfigError(str(error)) from error
            attempt += 1
            if attempt > max_retries:
                raise
            delay = min(retry_base * (2 ** (attempt - 1)), retry_max)
            print(
                f"  retry {attempt}/{max_retries} after {delay:.1f}s "
                f"({type(error).__name__})",
                flush=True,
            )
            time.sleep(delay)

    messages = serialize_messages(
        state,
        prompt,
        resolved_path,
        input_image_url,
        sample_dir,
        symbols["Image"],
    )
    answer_payload = _answer_dict(answer)
    predicted_anomaly = (
        answer_payload.get("is_anomaly") if isinstance(answer_payload, dict) else None
    )
    label_match = isinstance(predicted_anomaly, bool) and predicted_anomaly == (
        sample.label != 0
    )
    trajectory = {
        "sample_id": sample.sample_id,
        "image_path": resolved_path,
        "pool_image_path": sample.image_path,
        "dataset": sample.dataset,
        "category": sample.category,
        "label": sample.label,
        "defect_type": list(sample.defect_type),
        "bbox": [
            dict(item) if isinstance(item, dict) else item for item in sample.bbox
        ],
        "group_id": sample.group_id,
        "bucket": _sample_bucket(sample),
        "teacher_model": mode_config["model"],
        "mode": "teacher",
        "prompt": prompt,
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool_stats": {name: dict(stats) for name, stats in tool_stats.items()},
        "tools": tool_schemas,
        "messages": messages,
        "answer": answer_payload,
        "schema_valid": bool(schema_valid),
        "label_match": bool(label_match),
        # SFT must not imitate a confidently wrong teacher.  ``valid`` is the
        # default training quality gate; --include-invalid remains available
        # for mechanical pipeline debugging only.
        "valid": bool(schema_valid and label_match),
        "error": str(last_error) if last_error is not None else None,
    }
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(trajectory_path, trajectory)
    return trajectory, tool_stats


def _answer_dict(answer) -> dict[str, Any] | None:
    if answer is None:
        return None
    if isinstance(answer, dict):
        return answer
    dump = getattr(answer, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    return {"raw": str(answer)}


def _slug(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class _QuotaExhausted(RuntimeError):
    pass


class _FatalConfigError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"config must be a JSON object: {path}")
    return payload


def resolve_teacher_config(config: dict[str, Any]) -> dict[str, Any]:
    symbols = tool_symbols()
    section = dict(config.get("teacher") or {})
    if section.get("base_url") in (None, "", "remote"):
        api_key, api_host = symbols["get_ali_config"]()
        if not api_key or not api_host:
            raise _FatalConfigError(
                "WSL2.txt does not provide ali-api/ali-url; cannot use remote teacher"
            )
        section["base_url"] = api_host
        section["api_key"] = api_key
    else:
        section["api_key"] = section.get("api_key", "")
        api_key_path = section.get("api_key_path")
        if api_key_path:
            key_path = PROJECT_ROOT.parent / str(api_key_path)
            if key_path.is_file():
                content = key_path.read_text(encoding="utf-8")
                if "ali-api=" in content:
                    section["api_key"] = (
                        content.split("ali-api=", 1)[1].splitlines()[0].strip()
                    )
    return section


def print_bucket_stats(buckets) -> None:
    print(f"buckets: {len(buckets)}")
    for key in sorted(buckets, key=lambda k: (len(buckets[k]), k[0], k[1])):
        print(f"  {len(buckets[key]):5d}  {key[0]}/{'+'.join(key[1])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect teacher-agent trajectories for SFT warm start.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--pool", default=None, help="override sft_config pool")
    parser.add_argument(
        "--image-root", default=None, help="prefix for relative image paths"
    )
    parser.add_argument("--limit", type=int, default=None, help="max samples")
    parser.add_argument("--max-rounds", type=int, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="concurrent collection episodes (default: from config)",
    )
    parser.add_argument("--no-ok", action="store_true", help="exclude OK images")
    parser.add_argument("--output", default=None, help="sft_data directory")
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=None,
        help="resume from done.jsonl (default: from config)",
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="ignore done.jsonl and start from round 0",
    )
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    collection = config.get("data_collection") or {}
    pool_path = Path(
        args.pool or collection.get("pool") or "industrial_jsons/train_pool.json"
    )
    if not pool_path.is_absolute():
        pool_path = PROJECT_ROOT / pool_path
    include_ok = bool(collection.get("include_ok", True))
    if args.no_ok:
        include_ok = False

    mode_config = resolve_teacher_config(config)
    symbols = tool_symbols()
    try:
        check_tool_services(symbols["tool_settings"]())
    except _FatalConfigError as error:
        print(f"FATAL tool-service preflight: {error}", file=sys.stderr, flush=True)
        return EXIT_CONFIG_ERROR
    samples = load_pool(pool_path)
    buckets = build_buckets(samples, include_ok)
    print(f"teacher model: {mode_config['model']}")
    print_bucket_stats(buckets)

    sft_dir = Path(
        args.output or collection.get("sft_data_dir") or DEFAULT_SFT_DATA_DIR
    )
    if not sft_dir.is_absolute():
        sft_dir = PROJECT_ROOT / sft_dir
    trajectories_dir = sft_dir / "trajectories"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    images_root = sft_dir / "images"
    images_root.mkdir(parents=True, exist_ok=True)
    progress_path = sft_dir / "progress.json"
    done_path = sft_dir / "done.jsonl"
    failed_path = sft_dir / "failed.jsonl"

    resume = (
        args.resume if args.resume is not None else bool(collection.get("resume", True))
    )
    done_ids: set[str] = set()
    failed_ids: set[str] = set()
    if resume:
        if done_path.is_file():
            done_ids = {
                line.strip()
                for line in done_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        if failed_path.is_file():
            failed_ids = {
                line.strip()
                for line in failed_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
    limit = args.limit if args.limit is not None else collection.get("max_samples")
    max_rounds = (
        args.max_rounds if args.max_rounds is not None else collection.get("max_rounds")
    )
    workers = int(
        args.workers if args.workers is not None else collection.get("workers", 50)
    )
    if workers < 1:
        raise ValueError("workers must be at least 1")
    image_root = (
        args.image_root if args.image_root is not None else collection.get("image_root")
    )
    print(
        f"resume: {resume}  already done: {len(done_ids)}  "
        f"failed: {len(failed_ids)}  workers: {workers}"
    )

    samples_total = 0
    rounds_completed = 0
    stop_reason = "completed_all"
    tool_total_stats = {
        "tcrop_a": {"call_count": 0, "image_count": 0},
        "tcrop_ex": {"call_count": 0, "image_count": 0, "candidate_count": 0},
        "tprior": {"call_count": 0},
    }

    # Reconstruct cumulative tool statistics from durable trajectories instead
    # of trusting a possibly stale progress.json written just before a crash.
    if resume:
        for sample_id in done_ids:
            path = trajectories_dir / f"{_slug(sample_id)}.json"
            if not path.is_file():
                continue
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for name, stats in (old.get("tool_stats") or {}).items():
                target = tool_total_stats.setdefault(name, {})
                for stat_name, value in stats.items():
                    target[stat_name] = target.get(stat_name, 0) + int(value)

    def _persist_progress(reason: str) -> None:
        payload = {
            "stop_reason": reason,
            "rounds_completed": rounds_completed,
            "samples_total": samples_total,
            "workers": workers,
            "done": len(done_ids),
            "failed": len(failed_ids),
            "tool_stats": tool_total_stats,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _atomic_write_json(progress_path, payload)

    def _collect_one(sample: PoolSample, resolved: str):
        def agent_factory():
            return build_teacher_agent(symbols, resolved, mode_config)

        return collect_sample(
            symbols,
            agent_factory,
            sample,
            resolved,
            mode_config,
            sft_dir,
            max_retries=int(mode_config.get("max_retries", 5)),
            retry_base=float(mode_config.get("retry_base_seconds", 2.0)),
            retry_max=float(mode_config.get("retry_max_seconds", 30.0)),
        )

    try:
        _persist_progress("running")
        for round_no, plan in enumerate(rounds_plan(buckets, done_ids, failed_ids)):
            if max_rounds is not None and round_no >= max_rounds:
                stop_reason = "max_rounds"
                break
            if limit is not None:
                remaining = limit - samples_total
                if remaining <= 0:
                    stop_reason = "max_samples"
                    break
                plan = plan[:remaining]
            print(
                f"round {round_no}: {len(plan)} samples, "
                f"up to {min(workers, len(plan))} concurrent",
                flush=True,
            )

            work_items: list[tuple[PoolSample, str]] = []
            for sample in plan:
                if sample.sample_id in done_ids or sample.sample_id in failed_ids:
                    continue
                resolved = resolve_image_path(sample.image_path, image_root)
                if resolved is None:
                    print(f"  SKIP (image missing): {sample.image_path}", flush=True)
                    failed_ids.add(sample.sample_id)
                    with failed_path.open("a", encoding="utf-8") as handle:
                        handle.write(sample.sample_id + "\n")
                    continue
                work_items.append((sample, resolved))
                print(
                    f"  queue [{samples_total + len(work_items)}] "
                    f"{_sample_bucket(sample)} "
                    f"({sample.sample_id.split('/')[-1]})",
                    flush=True,
                )

            aborted = False
            fatal_error = False
            item_iter = iter(work_items)
            pending: dict[concurrent.futures.Future, tuple[PoolSample, str]] = {}
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(workers, max(1, len(work_items))),
                thread_name_prefix="sft-collector",
            ) as executor:

                def _submit_next() -> bool:
                    try:
                        item = next(item_iter)
                    except StopIteration:
                        return False
                    pending[executor.submit(_collect_one, *item)] = item
                    return True

                for _ in range(min(workers, len(work_items))):
                    _submit_next()

                while pending:
                    completed, _ = concurrent.futures.wait(
                        pending,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for future in completed:
                        sample, _ = pending.pop(future)
                        try:
                            trajectory, tool_stats = future.result()
                            for name, stats in tool_stats.items():
                                target = tool_total_stats.setdefault(name, {})
                                for stat_name, value in stats.items():
                                    target[stat_name] = target.get(stat_name, 0) + int(
                                        value
                                    )
                            done_ids.add(sample.sample_id)
                            with done_path.open("a", encoding="utf-8") as handle:
                                handle.write(sample.sample_id + "\n")
                            samples_total += 1
                            print(
                                f"    ok [{samples_total}] {_sample_bucket(sample)} "
                                "(teacher)",
                                flush=True,
                            )
                        except concurrent.futures.CancelledError:
                            pass
                        except _QuotaExhausted as error:
                            if not aborted:
                                print(
                                    f"  STOP (quota/balance exhausted): {error}",
                                    flush=True,
                                )
                            stop_reason = "quota"
                            aborted = True
                        except _FatalConfigError as error:
                            if not fatal_error:
                                print(f"  FATAL config error: {error}", flush=True)
                            stop_reason = "fatal_config_error"
                            aborted = True
                            fatal_error = True
                        except Exception as error:  # noqa: BLE001
                            print(
                                "  sample failed after retries: "
                                f"{type(error).__name__}: {error}",
                                flush=True,
                            )
                            failed_ids.add(sample.sample_id)
                            with failed_path.open("a", encoding="utf-8") as handle:
                                handle.write(sample.sample_id + "\n")
                        _persist_progress("running")

                    if aborted:
                        # Running requests cannot be forcibly interrupted. Do not
                        # submit more work; cancel anything that has not started and
                        # drain in-flight results so successful trajectories are kept.
                        for future in pending:
                            future.cancel()
                    else:
                        for _ in completed:
                            _submit_next()

            if fatal_error:
                return EXIT_CONFIG_ERROR
            if aborted:
                break
            rounds_completed = round_no + 1
            _persist_progress("running")
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("\ninterrupted; progress persisted", flush=True)
    finally:
        _persist_progress(stop_reason)

    covered = len(done_ids | failed_ids)
    print("\ncollection finished")
    print(f"  stop reason : {stop_reason}")
    print(f"  rounds      : {rounds_completed}")
    print(
        f"  samples     : {samples_total} (done={len(done_ids)} failed={len(failed_ids)})"
    )
    print(f"  coverage    : {covered}/{len(samples)} pool samples")
    print(f"  trajectories: {trajectories_dir}")
    return EXIT_OK


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001
        print(f"SFT_data hard error: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(EXIT_HARD_ERROR)
