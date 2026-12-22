#!/usr/bin/env python3
"""Delete all Stage-2 artifacts. Use --dry-run to preview without deleting.

Run before starting the revised Stage-2. SFT data, SFT weights, the Stage-1
summary/state/export and its complete checkpoint are retained. All Stage-2
checkpoints, stage2_* state files, exports, runtime dumps and shared-log rows
are removed. No training or model services are started by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Train/.art/recogagent-qwen3-vl/models/qwen3-vl-8b-agent-grpo"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cleanup_plan() -> tuple[Path, list[Path]]:
    summary = json.loads((MODEL_DIR / "stage1_summary.json").read_text())
    keep = MODEL_DIR / "checkpoints" / f"{int(summary['checkpoint_step']):04d}"
    for name in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt"):
        if not (keep / name).is_file():
            raise RuntimeError(f"Stage-1 complete checkpoint is missing {name}: {keep}")
    exported = ROOT / "exported_adapters/local/stage1/adapter_model.safetensors"
    if sha256(keep / "adapter_model.safetensors") != sha256(exported):
        raise RuntimeError("Stage-1 checkpoint and exported weights differ; refusing cleanup")
    state_path = MODEL_DIR / "stage2_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if int(state.get("stage1_checkpoint_step", summary["checkpoint_step"])) != int(summary["checkpoint_step"]):
            raise RuntimeError("Stage-2 state references a different Stage-1 checkpoint; refusing cleanup")
    cutoff = int(summary["checkpoint_step"])
    finished_at = datetime.fromisoformat(summary["created_at"]).timestamp() if summary.get("created_at") else keep.stat().st_mtime
    targets = []
    for path in (MODEL_DIR / "checkpoints").iterdir():
        match = re.fullmatch(r"(?:\.(?:promote|prune)-)?(\d+)(?:-[a-f0-9]+)?", path.name)
        if match and int(match[1]) > cutoff:
            targets.append(path)
    targets.extend(
        path for path in MODEL_DIR.iterdir()
        if path.name.startswith(("stage2_", ".stage2_"))
    )
    targets.append(ROOT / "exported_adapters/local/stage2")
    # Runtime dumps and LangGraph traces have no step ID. Only files created
    # or updated after Stage-1 finished belong to this Stage-2 cleanup.
    for folder in (MODEL_DIR / "logs", MODEL_DIR / "tensors", ROOT / ".art/langgraph"):
        if folder.is_symlink():
            raise RuntimeError(f"Unsafe cleanup target: {folder}")
        if folder.is_dir():
            targets.extend(path for path in folder.iterdir() if path.stat().st_mtime >= finished_at)
    pack = MODEL_DIR / "last_training_pack.json"
    if pack.is_file() and pack.stat().st_mtime >= finished_at:
        targets.append(pack)
    targets = sorted(path for path in targets if path.exists())
    # Validate every resolved path before deleting anything. Symlinks and
    # paths containing the protected checkpoint are never cleanup targets.
    protected = keep.resolve(strict=True)
    for path in targets:
        resolved = path.resolve(strict=True)
        if path.is_symlink() or not resolved.is_relative_to(ROOT):
            raise RuntimeError(f"Unsafe cleanup target: {path}")
        if resolved == ROOT or protected == resolved or protected.is_relative_to(resolved):
            raise RuntimeError(f"Cleanup would remove the Stage-1 checkpoint: {path}")
    return keep, targets


def history_rewrites(keep: Path) -> dict[Path, str]:
    """Remove Stage-2 rows from shared logs, retaining Stage-1 history."""
    cutoff = int(keep.name)
    summary = json.loads((MODEL_DIR / "stage1_summary.json").read_text())
    finished_at = datetime.fromisoformat(summary["created_at"]).timestamp() if summary.get("created_at") else float("inf")

    def stage2_record(row):
        if row.get("stage") == 1:
            return False
        if row.get("stage") == 2:
            return True
        if int(row.get("checkpoint_step", row.get("step", -1))) > cutoff:
            return True
        timestamp = row.get("timestamp")
        return bool(timestamp and datetime.fromisoformat(timestamp).timestamp() > finished_at)

    rewrites = {}
    history = None
    for name in ("training_metrics.jsonl", "pareto_history.jsonl"):
        path = MODEL_DIR / name
        if not path.is_file():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise RuntimeError(f"Unsafe history path: {path}")
        lines = path.read_text().splitlines(keepends=True)
        kept = [line for line in lines if not line.strip() or not stage2_record(json.loads(line))]
        if kept != lines:
            rewrites[path] = "".join(kept)
        if name == "pareto_history.jsonl":
            history = [json.loads(line) for line in kept if line.strip()]
    frontier_path = MODEL_DIR / "pareto_frontier.json"
    if frontier_path.is_file():
        if frontier_path.is_symlink() or not frontier_path.resolve().is_relative_to(ROOT):
            raise RuntimeError(f"Unsafe history path: {frontier_path}")
        frontier = json.loads(frontier_path.read_text())
        points = history if history is not None else [p for p in frontier.get("points", []) if not stage2_record(p)]
        config_path = ROOT / "Train/train.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        max_invalid = config.get("train", {}).get("validation_max_invalid_rollout_rate", .25)
        eligible = [p for p in points if float(p.get("invalid_rollout_rate", 0)) <= max_invalid]

        def dominates(a, b):
            accuracy_a, accuracy_b = a["classification_accuracy"], b["classification_accuracy"]
            calls_a, calls_b = a["mean_tool_calls"], b["mean_tool_calls"]
            return accuracy_a >= accuracy_b and calls_a <= calls_b and (accuracy_a > accuracy_b or calls_a < calls_b)

        frontier["points"] = [p for p in eligible if not any(dominates(q, p) for q in eligible)]
        frontier["updated_at"] = summary.get("created_at", frontier.get("updated_at"))
        rewrites[frontier_path] = json.dumps(frontier, indent=2, ensure_ascii=False) + "\n"
    return rewrites


def ensure_training_stopped() -> None:
    proc = Path("/proc")
    if not proc.is_dir():
        raise RuntimeError("Run this cleanup script inside WSL/Linux")
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if b"LangChain_Agent_RL.py" in command:
            raise RuntimeError(f"Training process {entry.name} is still running; stop it first")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="preview the cleanup without changing files")
    parser.add_argument("--apply", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    ensure_training_stopped()
    keep, targets = cleanup_plan()
    rewrites = history_rewrites(keep)
    print(f"KEEP complete Stage-1 checkpoint: {keep}")
    for path in targets:
        print(f"{'WOULD DELETE' if args.dry_run else 'DELETE'} {path.relative_to(ROOT)}")
    for path in rewrites:
        print(f"REMOVE Stage-2 records from {path.relative_to(ROOT)}")
    if args.dry_run:
        print("Preview only. No files were changed.")
        return
    ensure_training_stopped()
    # Parse and validate all shared logs before any destructive action. Each
    # rewrite is atomic; an interrupted cleanup can safely be run again.
    for path, content in rewrites.items():
        temporary = path.with_name(f".{path.name}.stage2-cleanup-{uuid.uuid4().hex}.tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(content)
        temporary.replace(path)
    for path in targets:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    print(f"Removed {len(targets)} Stage-2 artifact paths; cleaned {len(rewrites)} shared logs. Training was not started.")


if __name__ == "__main__":
    main()
