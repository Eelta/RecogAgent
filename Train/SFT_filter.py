#!/usr/bin/env python3
"""Filter teacher trajectories with a second OpenAI-compatible vision model.

The source trajectory is never modified. Locally invalid trajectories are
rejected without an API call; eligible trajectories are scored from the
original image, saved tool crops, tool transcript, teacher answer, and ground
truth. Accepted JSON files are copied to ``trajectories_sup`` and per-sample
audit records are written to ``filter_scores``.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
import mimetypes
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

SCRIPT_PATH = Path(__file__).resolve()
TRAIN_DIR = SCRIPT_PATH.parent
PROJECT_ROOT = TRAIN_DIR.parent
DEFAULT_SFT_DIR = TRAIN_DIR / "sft_data"
PROMPT_VERSION = 1

# The filter uses the free OpenAI-compatible endpoint first, then permanently
# falls back to Ali only after the free endpoint reports exhausted quota.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from Utils.API_Agent import KEY_PATH, get_ali_config  # noqa: E402


def _get_named_config(name: str, key_path: Path = KEY_PATH) -> tuple[str, str]:
    """Read one ``<name>-api``/``<name>-url`` pair without exposing secrets."""
    if not key_path.is_file():
        return "", ""
    try:
        values: dict[str, str] = {}
        for line in key_path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator:
                values[key.strip()] = value.strip()
        return values.get(f"{name}-api", ""), values.get(f"{name}-url", "")
    except OSError:
        return "", ""


FREE_API_KEY, FREE_API_URL = _get_named_config("free")
ALI_API_KEY, ALI_API_URL = get_ali_config()
if FREE_API_KEY and FREE_API_URL:
    DEFAULT_API_KEY, DEFAULT_API_URL = FREE_API_KEY, FREE_API_URL
else:
    DEFAULT_API_KEY, DEFAULT_API_URL = ALI_API_KEY, ALI_API_URL
DEFAULT_MODEL = "qwen3.8-max"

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
)

JUDGE_SYSTEM_PROMPT = """You are a strict quality auditor for industrial visual-agent SFT trajectories.
Use the supplied original image and tool crop images as the primary evidence. The dataset ground truth is authoritative for anomaly/normal classification, but you must visually judge whether the teacher's defect type, regions, confidence, and tool-use trajectory are supported and suitable for imitation.

Score each dimension from 0 to 100:
- classification_score: final anomaly decision agrees with ground truth and visible evidence.
- evidence_score: defect type, confidence, descriptions, and normalized 0-1000 boxes are visually supported; normal answers do not invent defects.
- tool_use_score: tool calls are relevant, efficient, correctly interpreted, and do not contradict their results.
- imitation_score: the full action sequence is coherent, non-hallucinatory, and worth teaching to a smaller model.
- overall_score: conservative holistic score; do not average away a serious flaw.

Set verdict="keep" only for a genuinely high-quality trajectory with no critical issue. Return one JSON object only, with exactly these keys:
{"classification_score":0,"evidence_score":0,"tool_use_score":0,"imitation_score":0,"overall_score":0,"verdict":"keep|reject","reasons":["concise reason"]}
"""


class QuotaExhausted(RuntimeError):
    pass


class ApiRoute:
    """Thread-safe free-first route with Ali used only after quota exhaustion."""

    def __init__(
        self,
        primary_name: str,
        primary_key: str,
        primary_url: str,
        fallback_key: str,
        fallback_url: str,
        timeout: float,
    ) -> None:
        self.primary = (primary_name, primary_key, primary_url.rstrip("/"))
        self.fallback = ("ali", fallback_key, fallback_url.rstrip("/"))
        self.timeout = timeout
        self.primary_exhausted = threading.Event()
        self._switch_lock = threading.Lock()
        self._thread_state = threading.local()

    def _client(self, name: str, key: str, url: str) -> OpenAI:
        clients = getattr(self._thread_state, "clients", None)
        if clients is None:
            clients = {}
            self._thread_state.clients = clients
        identity = (name, url)
        if identity not in clients:
            clients[identity] = OpenAI(
                api_key=key,
                base_url=url,
                timeout=self.timeout,
            )
        return clients[identity]

    def _mark_primary_exhausted(self, error: BaseException) -> None:
        with self._switch_lock:
            if not self.primary_exhausted.is_set():
                self.primary_exhausted.set()
                print(
                    "SWITCH free -> ali: free quota/balance exhausted "
                    f"({type(error).__name__})",
                    flush=True,
                )

    def score(
        self,
        model: str,
        content: list[dict[str, Any]],
        timeout: float,
        max_retries: int,
    ) -> tuple[dict[str, Any], str]:
        endpoints = []
        if not self.primary_exhausted.is_set():
            endpoints.append(self.primary)
        if (
            self.fallback[1]
            and self.fallback[2]
            and self.fallback[1:] != self.primary[1:]
        ):
            endpoints.append(self.fallback)
        if not endpoints:
            raise RuntimeError("no usable SFT filter API endpoint is configured")

        for name, key, url in endpoints:
            try:
                score = _score_with_api(
                    self._client(name, key, url),
                    model,
                    content,
                    timeout,
                    max_retries,
                )
                return score, name
            except QuotaExhausted as error:
                if (
                    name == "free"
                    and self.fallback[1]
                    and self.fallback[2]
                    and self.fallback[1:] != self.primary[1:]
                ):
                    self._mark_primary_exhausted(error)
                    continue
                raise
        raise AssertionError("unreachable")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_image(file_ref: Any, sft_dir: Path) -> Path | None:
    if not isinstance(file_ref, str) or not file_ref:
        return None
    path = Path(file_ref)
    candidates = (path,) if path.is_absolute() else (sft_dir / path, PROJECT_ROOT / path)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def trajectory_images(
    trajectory: dict[str, Any], sft_dir: Path, max_images: int
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Return unique original/tool images in message order and missing refs.

    ``max_images=0`` means unlimited.  This is the default for judging so the
    auditor sees the same complete visual trajectory that SFT will consume.
    """
    found: list[tuple[str, Path]] = []
    missing: list[str] = []
    seen: set[str] = set()
    for message_index, message in enumerate(trajectory.get("messages") or []):
        for block in message.get("content") or []:
            if not isinstance(block, dict) or block.get("type") != "image":
                continue
            ref = block.get("file")
            resolved = _resolve_image(ref, sft_dir)
            if resolved is None:
                missing.append(str(ref))
                continue
            identity = str(resolved.resolve())
            if identity in seen:
                continue
            seen.add(identity)
            kind = str(block.get("kind") or "image")
            found.append((f"message {message_index} {kind}", resolved))
            if max_images > 0 and len(found) >= max_images:
                return found, missing
    return found, missing


def local_quality_issues(
    trajectory: dict[str, Any], sft_dir: Path, max_images: int = 0
) -> list[str]:
    """Find hard failures that make an API review wasteful or SFT unsafe."""
    issues: list[str] = []
    answer = trajectory.get("answer")
    label = trajectory.get("label")
    if not trajectory.get("schema_valid", answer is not None):
        issues.append("schema_invalid")
    if not isinstance(answer, dict) or not isinstance(answer.get("is_anomaly"), bool):
        issues.append("answer_missing_or_invalid")
    elif label in (0, 1) and answer["is_anomaly"] != (label == 1):
        issues.append("classification_mismatches_ground_truth")
    if isinstance(answer, dict):
        confidence = answer.get("confidence")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            issues.append("confidence_out_of_range")
        regions = answer.get("regions")
        if answer.get("is_anomaly") and not regions:
            issues.append("anomaly_without_region")
        if answer.get("is_anomaly") is False and regions:
            issues.append("normal_answer_with_regions")
        for region in regions or []:
            bbox = region.get("bbox") if isinstance(region, dict) else None
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or not all(isinstance(value, (int, float)) for value in bbox)
                or not (0 <= bbox[0] < bbox[2] <= 1000)
                or not (0 <= bbox[1] < bbox[3] <= 1000)
            ):
                issues.append("invalid_normalized_bbox")
                break

    messages = trajectory.get("messages")
    if not isinstance(messages, list) or not messages:
        issues.append("messages_missing")
    else:
        final_answer_call: dict[str, Any] | None = None
        for index, message in enumerate(messages):
            if message.get("role") == "assistant" and message.get("type") == "tool_call":
                calls = message.get("tool_calls") or []
                if index + 1 >= len(messages) or messages[index + 1].get("role") != "tool":
                    issues.append("tool_call_without_following_result")
                    break
                call = calls[0] if len(calls) == 1 and isinstance(calls[0], dict) else None
                expected = call.get("name") if call is not None else None
                if expected != messages[index + 1].get("name"):
                    issues.append("tool_call_result_name_mismatch")
                    break
                if expected == "InspectionAnswer" and call is not None:
                    final_answer_call = call.get("arguments")
        if final_answer_call is None:
            issues.append("final_inspection_answer_call_missing")
        elif final_answer_call != answer:
            issues.append("final_call_and_answer_mismatch")

    images, missing = trajectory_images(trajectory, sft_dir, max_images)
    if not images or images[0][0] != "message 0 input":
        issues.append("original_image_missing")
    if missing:
        issues.append(f"missing_image_refs:{len(missing)}")
    return issues


def _compact_transcript(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    transcript: list[dict[str, Any]] = []
    for message in trajectory.get("messages") or []:
        item: dict[str, Any] = {"role": message.get("role")}
        if message.get("name"):
            item["name"] = message["name"]
        if message.get("tool_calls"):
            item["tool_calls"] = message["tool_calls"]
        texts = [
            str(block.get("text"))
            for block in message.get("content") or []
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        ]
        if texts:
            item["text"] = "\n".join(texts)[:4000]
        transcript.append(item)
    return transcript


def _image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_judge_content(
    trajectory: dict[str, Any], sft_dir: Path, max_images: int
) -> list[dict[str, Any]]:
    images, _ = trajectory_images(trajectory, sft_dir, max_images)
    audit_payload = {
        "sample_id": trajectory.get("sample_id"),
        "category": trajectory.get("category"),
        "ground_truth": {
            "label": trajectory.get("label"),
            "defect_type": trajectory.get("defect_type"),
            "bbox": trajectory.get("bbox"),
        },
        "teacher_answer": trajectory.get("answer"),
        "tool_stats": trajectory.get("tool_stats"),
        "transcript": _compact_transcript(trajectory),
    }
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": "Audit this trajectory:\n"
            + json.dumps(audit_payload, ensure_ascii=False),
        }
    ]
    for index, (description, path) in enumerate(images, start=1):
        content.append({"type": "text", "text": f"Image {index}: {description}"})
        content.append(
            {"type": "image_url", "image_url": {"url": _image_data_url(path)}}
        )
    return content


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("judge response did not contain a JSON object") from None
        payload = json.loads(cleaned[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("judge response must be a JSON object")
    return payload


def normalize_score(payload: dict[str, Any]) -> dict[str, Any]:
    score_keys = (
        "classification_score",
        "evidence_score",
        "tool_use_score",
        "imitation_score",
        "overall_score",
    )
    normalized: dict[str, Any] = {}
    for key in score_keys:
        value = payload.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"judge response has invalid {key}")
        normalized[key] = max(0.0, min(100.0, float(value)))
    verdict = str(payload.get("verdict") or "").strip().lower()
    if verdict not in {"keep", "reject"}:
        raise ValueError("judge response verdict must be keep or reject")
    reasons = payload.get("reasons")
    if not isinstance(reasons, list):
        reasons = [str(reasons or "no reason supplied")]
    normalized["verdict"] = verdict
    normalized["reasons"] = [str(reason) for reason in reasons][:8]
    return normalized


def apply_stratified_percentile_selection(
    results: dict[Path, dict[str, Any]], keep_percent: float
) -> set[Path]:
    """Select the top percentage inside each source bucket, deterministically."""
    groups: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for path, result in results.items():
        result["keep"] = False
        result.pop("selection", None)
        if result.get("status") != "scored":
            continue
        group = str(result.get("bucket") or "unknown")
        groups.setdefault(group, []).append((path, result))

    selected: set[Path] = set()
    for group, items in sorted(groups.items()):
        quota = math.ceil(len(items) * keep_percent / 100.0)
        ranked = sorted(
            items,
            key=lambda item: (
                -float(item[1]["score"]["overall_score"]),
                -float(item[1]["score"]["imitation_score"]),
                -float(item[1]["score"]["evidence_score"]),
                -float(item[1]["score"]["tool_use_score"]),
                -float(item[1]["score"]["classification_score"]),
                item[0].name,
            ),
        )
        eligible = [item for item in ranked if item[1]["score"]["verdict"] == "keep"]
        group_selected = {path for path, _ in eligible[:quota]}
        selected.update(group_selected)
        rank_by_path = {path: rank for rank, (path, _) in enumerate(ranked, start=1)}
        for path, result in items:
            keep = path in group_selected
            result["keep"] = keep
            result["selection"] = {
                "method": "bucket_percentile",
                "bucket": group,
                "keep_percent": float(keep_percent),
                "rank": rank_by_path[path],
                "group_scored": len(items),
                "group_quota": quota,
                "judge_verdict": result["score"]["verdict"],
                "reason": (
                    "selected_by_rank"
                    if keep
                    else (
                        "judge_rejected"
                        if result["score"]["verdict"] != "keep"
                        else "below_bucket_percentile"
                    )
                ),
            }
    return selected


def _is_quota_error(error: BaseException) -> bool:
    text = f"{type(error).__name__}: {error}".lower()
    return any(marker in text for marker in QUOTA_MARKERS)


def _score_with_api(
    client: OpenAI,
    model: str,
    content: list[dict[str, Any]],
    timeout: float,
    max_retries: int,
) -> dict[str, Any]:
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": content},
                ],
                temperature=0.0,
                max_tokens=800,
                timeout=timeout,
            )
            return normalize_score(_parse_json_object(response.choices[0].message.content or ""))
        except BaseException as error:  # noqa: BLE001
            if _is_quota_error(error):
                raise QuotaExhausted(str(error)) from error
            status = getattr(error, "status_code", None)
            if status in {400, 401, 403, 404, 405}:
                raise
            if attempt >= max_retries:
                raise
            time.sleep(min(2**attempt * 2.0, 30.0))
    raise AssertionError("unreachable")


def _api_key(args: argparse.Namespace) -> str:
    if args.api_key:
        return args.api_key
    if args.api_key_file:
        return Path(args.api_key_file).read_text(encoding="utf-8").strip()
    return DEFAULT_API_KEY.strip()


def _cache_signature_matches(
    cached_signature: Any,
    current_signature: dict[str, Any],
    image_count: int,
    missing_images: bool,
) -> bool:
    """Reuse an older limited-image score only when it saw every image.

    This permits migration from the former 12-image default to unlimited
    review without paying to rescore trajectories that contain at most 12
    images.  A trajectory that was genuinely truncated is rescored.
    """
    if not isinstance(cached_signature, dict):
        return False
    if cached_signature == current_signature:
        return True
    # Provider routing is operational rather than semantic. Scores produced by
    # the same judge model/prompt remain reusable when free and Ali endpoints
    # are reordered, avoiding an expensive full rescore after this migration.
    for key in ("prompt_version", "model"):
        if cached_signature.get(key) != current_signature.get(key):
            return False
    if missing_images:
        return False

    def visible_count(limit: Any) -> int:
        try:
            numeric_limit = int(limit)
        except (TypeError, ValueError):
            return -1
        return image_count if numeric_limit <= 0 else min(image_count, numeric_limit)

    return visible_count(cached_signature.get("max_images")) == visible_count(
        current_signature.get("max_images")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score and filter SFT trajectories.")
    parser.add_argument("--api-url", "--apiurl", default=DEFAULT_API_URL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-file", default=None)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sft-dir", default=str(DEFAULT_SFT_DIR))
    parser.add_argument("--input-subdir", default="trajectories")
    parser.add_argument("--output-subdir", default="trajectories_sup")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument(
        "--keep-percent",
        type=float,
        default=70.0,
        help="top percentage retained independently inside each trajectory bucket",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="maximum images sent to the judge; 0 (default) sends all images",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    api_key = _api_key(args)
    if not api_key or not args.api_url:
        parser.error(
            "WSL2.txt must provide free-api/free-url or ali-api/ali-url, "
            "or override the primary endpoint with "
            "--api-key/--api-key-file and --api-url"
        )
    fallback_key = ALI_API_KEY.strip()
    fallback_url = ALI_API_URL.strip()
    primary_name = (
        "free"
        if FREE_API_KEY
        and FREE_API_URL
        and api_key == FREE_API_KEY
        and args.api_url.rstrip("/") == FREE_API_URL.rstrip("/")
        else "primary"
    )
    route = ApiRoute(
        primary_name,
        api_key,
        args.api_url,
        fallback_key,
        fallback_url,
        args.timeout,
    )
    if args.workers < 1 or args.max_images < 0:
        parser.error("--workers must be at least 1 and --max-images cannot be negative")
    if not 0 < args.keep_percent <= 100:
        parser.error("--keep-percent must be in (0, 100]")

    sft_dir = Path(args.sft_dir)
    if not sft_dir.is_absolute():
        sft_dir = PROJECT_ROOT / sft_dir
    input_dir = sft_dir / args.input_subdir
    output_dir = sft_dir / args.output_subdir
    scores_dir = sft_dir / "filter_scores"
    if not input_dir.is_dir():
        raise FileNotFoundError(f"trajectory input directory not found: {input_dir}")
    progress_path = sft_dir / "progress.json"
    if args.input_subdir == "trajectories" and progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("stop_reason") == "running":
            raise RuntimeError(
                "SFT_data.py is still collecting trajectories; wait for it to finish "
                "before percentile filtering"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(input_dir.glob("*.json"))
    input_snapshot_names = {path.name for path in paths}
    if args.limit is not None:
        paths = paths[: args.limit]
    signature = {
        "prompt_version": PROMPT_VERSION,
        "api_url": args.api_url.rstrip("/"),
        "fallback_api_url": fallback_url.rstrip("/"),
        "api_policy": "free_then_ali_on_quota",
        "model": args.model,
        "max_images": args.max_images,
    }

    def score_trajectory(path: Path) -> dict[str, Any]:
        source_sha256 = _sha256(path)
        audit_path = scores_dir / path.name
        trajectory = json.loads(path.read_text(encoding="utf-8"))
        if audit_path.is_file() and not args.overwrite:
            cached = json.loads(audit_path.read_text(encoding="utf-8"))
            all_images, missing_images = trajectory_images(trajectory, sft_dir, 0)
            if (
                cached.get("source_sha256") == source_sha256
                and _cache_signature_matches(
                    cached.get("filter_signature"),
                    signature,
                    len(all_images),
                    bool(missing_images),
                )
            ):
                cached["_cache_hit"] = True
                return cached
        issues = local_quality_issues(trajectory, sft_dir, args.max_images)
        result: dict[str, Any] = {
            "source_file": path.name,
            "sample_id": trajectory.get("sample_id"),
            "source_sha256": source_sha256,
            "filter_signature": signature,
            "bucket": trajectory.get("bucket"),
            "category": trajectory.get("category"),
            "label": trajectory.get("label"),
            "local_issues": issues,
            "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "_cache_hit": False,
        }
        if issues:
            result.update(
                {
                    "status": "local_reject",
                    "keep": False,
                    "reasons": issues,
                }
            )
            return result
        score, api_provider = route.score(
            args.model,
            build_judge_content(trajectory, sft_dir, args.max_images),
            args.timeout,
            args.max_retries,
        )
        result.update(
            {"status": "scored", "score": score, "api_provider": api_provider}
        )
        return result

    cached_count = errors = 0
    stopped_for_quota = False
    completed_results: dict[Path, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(args.workers, max(1, len(paths))),
        thread_name_prefix="sft-filter",
    ) as executor:
        path_iter = iter(paths)
        pending: dict[concurrent.futures.Future, Path] = {}

        def submit_next() -> bool:
            try:
                path = next(path_iter)
            except StopIteration:
                return False
            pending[executor.submit(score_trajectory, path)] = path
            return True

        for _ in range(min(args.workers, len(paths))):
            submit_next()
        completed_count = 0
        while pending:
            completed, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in completed:
                path = pending.pop(future)
                try:
                    result = future.result()
                    cache_hit = bool(result.pop("_cache_hit", False))
                    audit_path = scores_dir / path.name
                    _atomic_write_json(audit_path, result)
                    completed_results[path] = result
                    cached_count += int(cache_hit)
                    completed_count += 1
                    print(
                        f"[{completed_count}/{len(paths)}] "
                        f"{result['status'].upper()} {path.name}",
                        flush=True,
                    )
                except concurrent.futures.CancelledError:
                    pass
                except QuotaExhausted as error:
                    if not stopped_for_quota:
                        print(f"STOP (quota/balance exhausted): {error}", flush=True)
                    stopped_for_quota = True
                except Exception as error:  # noqa: BLE001
                    errors += 1
                    print(
                        f"ERROR {path.name}: {type(error).__name__}: {error}",
                        flush=True,
                    )
            if stopped_for_quota:
                for future in pending:
                    future.cancel()
            else:
                for _ in completed:
                    submit_next()

    current_input_names = {path.name for path in input_dir.glob("*.json")}
    snapshot_stable = current_input_names == input_snapshot_names
    complete_snapshot = (
        len(completed_results) == len(paths) and not stopped_for_quota and errors == 0
        and snapshot_stable
    )
    kept = rejected = 0
    if complete_snapshot:
        selected = apply_stratified_percentile_selection(
            completed_results, args.keep_percent
        )
        for path, result in completed_results.items():
            _atomic_write_json(scores_dir / path.name, result)
            destination = output_dir / path.name
            if path in selected:
                temporary = destination.with_suffix(destination.suffix + ".tmp")
                shutil.copy2(path, temporary)
                os.replace(temporary, destination)
                kept += 1
            else:
                destination.unlink(missing_ok=True)
                rejected += 1
        selected_names = {path.name for path in selected}
        if args.limit is None:
            for stale in output_dir.glob("*.json"):
                if stale.name not in selected_names:
                    stale.unlink()
    else:
        print(
            "filter snapshot incomplete; cached completed scores, but left "
            "trajectories_sup unchanged",
            flush=True,
        )

    summary = {
        "input_snapshot": len(paths),
        "scored_or_local_rejected": len(completed_results),
        "complete_snapshot": complete_snapshot,
        "snapshot_stable": snapshot_stable,
        "selection_method": "bucket_percentile",
        "keep_percent": float(args.keep_percent),
        "kept": kept,
        "rejected": rejected,
        "errors": errors,
        "cached": cached_count,
        "stopped_for_quota": stopped_for_quota,
        "free_quota_exhausted": route.primary_exhausted.is_set(),
        "api_policy": "free_then_ali_on_quota",
        "output_dir": str(output_dir),
        "scores_dir": str(scores_dir),
        "filter_signature": signature,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _atomic_write_json(sft_dir / "filter_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    return 0 if complete_snapshot or stopped_for_quota else 1


if __name__ == "__main__":
    raise SystemExit(main())
