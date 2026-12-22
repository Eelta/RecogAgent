from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "train_config.json"
_PATH_KEYS = {
    "train_data_path",
    "model_path",
    "save_path",
    "feature_cache_path",
}
_COMMON_KEYS = {
    "train_data_path",
    "model_path",
    "device",
    "image_size",
    "batch_size",
    "num_workers",
    "seed",
    "precision",
    "allow_tf32",
    "cudnn_benchmark",
    "fused_adam",
    "cache_frozen_features",
    "feature_cache_path",
    "feature_cache_dtype",
    "feature_cache_checkpoint_interval",
    "source_val_ratio",
    "source_split_seed",
    "source_val_batch_size",
    "source_val_max_samples",
}
_SECTION_KEYS = {
    "direct_prototype": {
        "save_path",
        "epochs",
        "max_steps",
        "checkpoint_interval_steps",
        "learning_rate",
        "patch_loss_weight",
        "resume",
        "early_stopping_patience",
        "early_stopping_min_delta",
    },
}


def _validated_section(payload: dict, name: str, expected: set[str]) -> dict:
    section = payload.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"train_config.json must contain an object named {name!r}")
    missing = expected - section.keys()
    unknown = section.keys() - expected
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing={sorted(missing)}")
        if unknown:
            details.append(f"unknown={sorted(unknown)}")
        raise ValueError(f"Invalid {name!r} training config: {', '.join(details)}")
    return section


def _resolve_path(value: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return str(path.resolve())


def load_training_config(section_name: str) -> SimpleNamespace:
    if section_name not in _SECTION_KEYS:
        raise ValueError(f"Unknown training config section: {section_name}")
    try:
        payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Training config not found: {CONFIG_PATH}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {CONFIG_PATH}: {error}") from error

    expected_sections = {"common", *list(_SECTION_KEYS)}
    unknown_sections = payload.keys() - expected_sections
    if unknown_sections:
        raise ValueError(
            f"Unknown top-level training config sections: {sorted(unknown_sections)}"
        )
    common = _validated_section(payload, "common", _COMMON_KEYS)
    specific = _validated_section(payload, section_name, _SECTION_KEYS[section_name])
    values = {**common, **specific}
    for key in _PATH_KEYS & values.keys():
        values[key] = _resolve_path(values[key])
    resume = values.get("resume")
    if resume not in (None, "auto"):
        values["resume"] = _resolve_path(resume)
    return SimpleNamespace(**values)
