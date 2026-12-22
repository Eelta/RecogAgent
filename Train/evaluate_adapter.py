#!/usr/bin/env python3
"""Evaluate SFT adapters locally (loss) or through the served agent (agent).

    python Train/evaluate_adapter.py loss --adapter Train/sft_output/best_adapter
    python Train/evaluate_adapter.py agent --workers 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TRAIN_DIR.parent
TOOLS_DIR = PROJECT_ROOT / "Tools"
DEFAULT_CONFIG = TRAIN_DIR / "sft_config.json"
DEFAULT_PREPARED = TRAIN_DIR / "sft_data/prepared/sft_dataset.jsonl"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "hugging_face_cache/Qwen3-VL-8B-Instruct"
ADAPTER_DIR = TRAIN_DIR / "sft_output/best_adapter"
DEFAULT_WORKERS = int(os.environ.get("RECOGAGENT_SFT_TEST_WORKERS", "50"))
DEFAULT_VLLM_BASE_URL = os.environ.get("RECOGAGENT_SFT_VLLM_URL", "http://127.0.0.1:8000/v1")
DEFAULT_VLLM_API_KEY = os.environ.get("RECOGAGENT_SFT_VLLM_API_KEY", os.environ.get("VLLM_API_KEY", "EMPTY"))
DEFAULT_VLLM_MODEL = os.environ.get("RECOGAGENT_SFT_VLLM_MODEL", "Qwen3-VL-8B-Instruct-SFT")


def _agent_benchmark():
    # Loss evaluation and --help do not need the API/tool benchmark dependencies.
    for path in (PROJECT_ROOT, TOOLS_DIR):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import Test_agent
    return Test_agent


def _adapter_sha256(adapter_dir: Path) -> str:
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
        raise FileNotFoundError(
            f"SFT adapter is incomplete: {adapter_dir}; expected "
            "adapter_config.json and adapter_model.safetensors/bin"
        )

    digest = hashlib.sha256()
    for path in (config_path, weight_path):
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _sft_name(base_name: str) -> str:
    if base_name == "qwen3_base":
        return "qwen3_sft"
    if base_name == "qwen3_tprior_tcrop_a_ex":
        return "qwen3_sft_full_tools"
    raise ValueError(f"Unexpected local Qwen experiment name: {base_name}")


def _sft_experiments(
    *,
    model_name: str,
    base_url: str,
    api_key: str,
    workers: int,
    adapter_sha256: str,
) -> tuple:
    benchmark = _agent_benchmark()
    selected_names = {"qwen3_base", "qwen3_tprior_tcrop_a_ex"}
    experiments = []
    for base in benchmark.EXPERIMENTS:
        if (
            base.model_name != benchmark.MODEL_NAME_ALI
            or base.name not in selected_names
        ):
            continue
        name = _sft_name(base.name)
        experiments.append(
            replace(
                base,
                name=name,
                output_path=base.output_path.with_name(f"{name}_summary.json"),
                model_name=model_name,
                api_key=api_key,
                base_url=base_url,
                threads=workers,
                adapter_sha256=adapter_sha256,
            )
        )
    return tuple(experiments)


def evaluate_loss(args: argparse.Namespace) -> int:
    adapter_dir = Path(args.adapter)
    prepared_path = Path(args.prepared)
    model_dir = Path(args.model_dir)
    config_path = Path(args.config)
    for path, label in (
        (adapter_dir, "adapter"),
        (prepared_path, "prepared dataset"),
        (model_dir, "model"),
        (config_path, "config"),
    ):
        if not path.exists():
            print(f"{label} not found: {path}", file=sys.stderr)
            return 2

    sft_config = json.loads(config_path.read_text(encoding="utf-8"))
    sft_section = sft_config.get("sft") or {}
    rows = [
        json.loads(line)
        for line in prepared_path.read_text(encoding="utf-8").splitlines()
    ]
    if not rows:
        print("prepared dataset is empty", file=sys.stderr)
        return 2

    sys.path.insert(0, str(PROJECT_ROOT))
    import importlib  # noqa: PLC0415

    sft_module = importlib.import_module("Train.SFT_agent")

    symbols = sft_module._unsloth_symbols()
    FastVisionModel = symbols["FastVisionModel"]

    seed = int(sft_section.get("seed", 3407))
    validation_fraction = float(sft_section.get("validation_fraction", 0.10))
    _, validation_rows = sft_module.stratified_train_validation_split(
        rows, validation_fraction, seed
    )
    if args.max_samples > 0:
        validation_rows = validation_rows[: args.max_samples]

    max_seq_length = int(sft_section.get("max_seq_length", 8192))
    load_in_4bit = bool(sft_section.get("load_in_4bit", True))
    use_bf16 = bool(sft_section.get("bf16", True))
    use_fp16 = bool(sft_section.get("fp16", not use_bf16))

    print(
        f"loading base model: {model_dir} (4bit={load_in_4bit}) "
        f"adapter={adapter_dir} validation_rows={len(validation_rows)}",
        flush=True,
    )
    model, tokenizer = FastVisionModel.from_pretrained(
        str(model_dir),
        load_in_4bit=load_in_4bit,
        max_seq_length=max_seq_length,
        device_map=str(sft_section.get("device_map", "sequential")),
        local_files_only=True,
    )
    from peft import PeftModel  # noqa: PLC0415

    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.config.use_cache = False

    from datasets import Dataset  # noqa: PLC0415

    dataset = Dataset.from_dict(
        {
            "messages_json": [
                json.dumps(
                    sft_module._messages_with_pixel_limits(
                        row["messages"],
                        int(sft_section.get("min_pixels", 4096)),
                        int(sft_section.get("max_pixels", 786432)),
                    ),
                    ensure_ascii=False,
                )
                for row in validation_rows
            ]
        }
    )
    image_resize = sft_section.get("image_resize", "max")
    if isinstance(image_resize, str) and image_resize.isdigit():
        image_resize = int(image_resize)
    collator = sft_module.make_assistant_only_vision_collator(
        symbols["UnslothVisionDataCollator"],
        model,
        tokenizer,
        max_seq_length=max_seq_length,
        formatting_func=lambda example: {
            "messages": json.loads(example["messages_json"])
        },
        train_on_responses_only=False,
        resize=image_resize,
    )

    eval_batch = int(sft_section.get("per_device_eval_batch_size", 1))
    with tempfile.TemporaryDirectory(prefix="eval-adapter-") as tmp:
        training_args = symbols["UnslothTrainingArguments"](
            output_dir=tmp,
            per_device_eval_batch_size=eval_batch,
            bf16=use_bf16,
            fp16=use_fp16,
            report_to="none",
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=max_seq_length,
            prediction_loss_only=True,
            seed=seed,
        )
        trainer = symbols["UnslothTrainer"](
            model=model,
            tokenizer=tokenizer,
            # UnslothTrainer requires a non-empty train_dataset for its
            # zero-loss calibration; evaluating never consumes it.
            train_dataset=dataset,
            eval_dataset=dataset,
            data_collator=collator,
            args=training_args,
            max_seq_length=max_seq_length,
        )
        metrics = trainer.evaluate()

    summary = {
        "adapter": str(adapter_dir),
        "prepared": str(prepared_path),
        "validation_rows": len(validation_rows),
        "eval_batch": eval_batch,
        "eval_loss": metrics.get("eval_loss"),
        "eval_runtime_s": metrics.get("eval_runtime"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def evaluate_agent(args: argparse.Namespace) -> int:
    benchmark = _agent_benchmark()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")

    adapter_sha256 = _adapter_sha256(ADAPTER_DIR)
    experiments = _sft_experiments(
        model_name=args.model,
        base_url=args.base_url.rstrip("/"),
        api_key=args.api_key,
        workers=args.workers,
        adapter_sha256=adapter_sha256,
    )
    print(f"SFT adapter: {ADAPTER_DIR}")
    print(f"SFT adapter SHA-256: {adapter_sha256}")
    benchmark.main(
        experiments=experiments,
        run_tips=False,
        evaluation_split=benchmark.EVALUATION_SPLIT,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    loss = commands.add_parser("loss", help="evaluate local SFT validation loss")
    loss.add_argument("--adapter", required=True, help="adapter directory with adapter_model.*")
    loss.add_argument("--prepared", default=str(DEFAULT_PREPARED))
    loss.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    loss.add_argument("--config", default=str(DEFAULT_CONFIG))
    loss.add_argument(
        "--max-samples", type=int, default=0, help="eval only the first N validation "
        "samples (0 = all); for a quick smoke test"
    )
    agent = commands.add_parser("agent", help="evaluate the served SFT agent")
    agent.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="concurrent API workers (default: %(default)s)",
    )
    agent.add_argument(
        "--base-url",
        default=DEFAULT_VLLM_BASE_URL,
        help="OpenAI-compatible vLLM URL (default: %(default)s)",
    )
    agent.add_argument(
        "--api-key",
        default=DEFAULT_VLLM_API_KEY,
        help="vLLM API key",
    )
    agent.add_argument(
        "--model",
        default=DEFAULT_VLLM_MODEL,
        help="served LoRA model name (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    return evaluate_loss(args) if args.command == "loss" else evaluate_agent(args)


if __name__ == "__main__":
    raise SystemExit(main())
