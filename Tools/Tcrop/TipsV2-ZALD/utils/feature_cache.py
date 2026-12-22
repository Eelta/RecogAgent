from __future__ import annotations

import hashlib
import json
import os
import shutil
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

_ARRAY_FILES = {
    "patch_features": "patch_features.bin",
    "masks": "masks.bin",
}
_PROGRESS_FILE = "progress.json"


def _model_signature(model_path: str | Path) -> dict:
    model_path = Path(model_path).expanduser().resolve()
    weights = model_path / "model.safetensors"
    stat = weights.stat()
    return {
        "path": str(model_path),
        "weights_size": stat.st_size,
        "weights_mtime_ns": stat.st_mtime_ns,
    }


def cache_fingerprint(
    *,
    train_split_sha256: str,
    model_path: str | Path,
    image_size: int,
    cache_dtype: str,
) -> tuple[str, dict]:
    identity = {
        "format_version": 2,
        "train_split_sha256": train_split_sha256,
        "model": _model_signature(model_path),
        "image_size": int(image_size),
        "cache_dtype": cache_dtype,
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], identity


def _numpy_dtype(name: str):
    if name == "float16":
        return np.float16
    if name == "float32":
        return np.float32
    raise ValueError(f"Unsupported feature cache dtype: {name}")


def _autocast(device: torch.device, amp_dtype: torch.dtype | None):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def _expected_array_bytes(metadata: dict) -> dict[str, int]:
    count = metadata["samples"]
    feature_bytes = np.dtype(_numpy_dtype(metadata["cache_dtype"])).itemsize
    return {
        "patch_features": (
            count * metadata["patch_tokens"] * metadata["embedding_dim"] * feature_bytes
        ),
        "masks": count * metadata["image_size"] * metadata["image_size"],
    }


def _same_identity_after_model_move(actual: dict, expected: dict) -> bool:
    if actual == expected:
        return True
    actual = dict(actual)
    expected = dict(expected)
    actual_model = dict(actual.pop("model", {}))
    expected_model = dict(expected.pop("model", {}))
    actual_model.pop("path", None)
    expected_model.pop("path", None)
    return actual == expected and actual_model == expected_model


def _valid_cache(
    cache_dir: Path,
    expected_identity: dict,
    *,
    allow_model_move: bool = False,
) -> dict | None:
    metadata_path = cache_dir / "metadata.json"
    if not metadata_path.is_file():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    identity = metadata.get("identity", {})
    identity_matches = identity == expected_identity or (
        allow_model_move
        and _same_identity_after_model_move(identity, expected_identity)
    )
    if not identity_matches:
        return None
    for name, size in _expected_array_bytes(metadata).items():
        path = cache_dir / _ARRAY_FILES[name]
        if not path.is_file() or path.stat().st_size != size:
            return None
    return metadata


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_json_atomic(path: Path, payload: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _valid_progress(cache_dir: Path, expected_identity: dict) -> dict | None:
    progress = _read_json(cache_dir / _PROGRESS_FILE)
    if progress is None or progress.get("identity") != expected_identity:
        return None
    required = {
        "samples",
        "image_size",
        "embedding_dim",
        "patch_tokens",
        "cache_dtype",
        "completed_samples",
    }
    if not required.issubset(progress):
        return None
    completed = progress["completed_samples"]
    if not 0 <= completed <= progress["samples"]:
        return None
    for name, size in _expected_array_bytes(progress).items():
        path = cache_dir / _ARRAY_FILES[name]
        if not path.is_file() or path.stat().st_size != size:
            return None
    return progress


def _array_specs(layout: dict):
    feature_dtype = np.dtype(_numpy_dtype(layout["cache_dtype"]))
    return {
        "patch_features": (
            feature_dtype,
            (layout["patch_tokens"], layout["embedding_dim"]),
        ),
        "masks": (
            np.dtype(np.uint8),
            (layout["image_size"], layout["image_size"]),
        ),
    }


def _sample_bytes(dtype: np.dtype, shape: tuple[int, ...]) -> int:
    return dtype.itemsize * int(np.prod(shape, dtype=np.int64))


def _write_all(fd: int, data: memoryview, offset: int):
    written = 0
    while written < len(data):
        count = os.pwrite(fd, data[written:], offset + written)
        if count <= 0:
            raise OSError("Failed to write frozen feature cache")
        written += count


def _read_exact(fd: int, size: int, offset: int) -> bytearray:
    result = bytearray()
    while len(result) < size:
        chunk = os.pread(fd, size - len(result), offset + len(result))
        if not chunk:
            raise OSError(
                f"Unexpected end of frozen feature cache at byte {offset + len(result)}"
            )
        result.extend(chunk)
    return result


class _DiskArrayWriter:
    def __init__(self, cache_dir: Path, layout: dict, *, truncate: bool):
        self.layout = layout
        self.specs = _array_specs(layout)
        self.fds = {}
        try:
            for name, (dtype, shape) in self.specs.items():
                path = cache_dir / _ARRAY_FILES[name]
                fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
                expected_size = layout["samples"] * _sample_bytes(dtype, shape)
                if truncate:
                    os.ftruncate(fd, expected_size)
                elif os.fstat(fd).st_size != expected_size:
                    os.close(fd)
                    raise OSError(f"Invalid frozen feature cache file size: {path}")
                self.fds[name] = fd
        except BaseException:
            self.close()
            raise

    def write(self, name: str, start: int, values):
        dtype, shape = self.specs[name]
        array = np.ascontiguousarray(values, dtype=dtype)
        expected_shape = (array.shape[0], *shape) if shape else (array.shape[0],)
        if array.shape != expected_shape:
            raise ValueError(
                f"Invalid {name} batch shape: {array.shape}, expected {expected_shape}"
            )
        bytes_per_sample = _sample_bytes(dtype, shape)
        _write_all(
            self.fds[name],
            memoryview(array).cast("B"),
            start * bytes_per_sample,
        )

    def flush(self):
        for fd in self.fds.values():
            os.fsync(fd)

    def close(self):
        for fd in getattr(self, "fds", {}).values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = {}


def _flush_progress(
    cache_dir: Path,
    writer: _DiskArrayWriter,
    layout: dict,
    completed: int,
):
    writer.flush()
    _write_json_atomic(
        cache_dir / _PROGRESS_FILE,
        {**layout, "completed_samples": completed},
    )


def _check_remaining_disk_space(cache_dir: Path, layout: dict, completed: int):
    feature_bytes = np.dtype(_numpy_dtype(layout["cache_dtype"])).itemsize
    bytes_per_sample = (
        layout["patch_tokens"] * layout["embedding_dim"] * feature_bytes
        + layout["image_size"] * layout["image_size"]
    )
    remaining_bytes = (layout["samples"] - completed) * bytes_per_sample
    free_bytes = shutil.disk_usage(cache_dir).free
    if remaining_bytes > free_bytes * 0.95:
        remaining_gib = remaining_bytes / 1024**3
        free_gib = free_bytes / 1024**3
        raise RuntimeError(
            "Insufficient disk space for the remaining frozen feature cache: "
            f"about {remaining_gib:.1f} GiB remains, {free_gib:.1f} GiB is free"
        )


def build_or_reuse_feature_cache(
    *,
    subset,
    model,
    model_path: str | Path,
    cache_root: str | Path,
    train_split_sha256: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    cache_dtype: str,
    checkpoint_interval: int,
    cache_name: str = "frozen",
):
    if checkpoint_interval < 1:
        raise ValueError("feature cache checkpoint interval must be positive")
    fingerprint, identity = cache_fingerprint(
        train_split_sha256=train_split_sha256,
        model_path=model_path,
        image_size=image_size,
        cache_dtype=cache_dtype,
    )
    cache_root = Path(cache_root).expanduser().resolve()

    direct_cache = cache_root if (cache_root / "metadata.json").is_file() else None
    search_root = cache_root.parent if direct_cache is not None else cache_root
    cache_dir = search_root / fingerprint
    candidates = [candidate for candidate in (direct_cache, cache_dir) if candidate]
    if search_root.is_dir():
        candidates.extend(
            path
            for path in search_root.iterdir()
            if path.is_dir() and path not in candidates
        )
    for candidate in candidates:
        metadata = _valid_cache(
            candidate,
            identity,
            allow_model_move=True,
        )
        if metadata is not None:
            if candidate != cache_dir:
                print(
                    f"Reusing compatible {cache_name} feature cache from a legacy "
                    f"fingerprint directory: {candidate}"
                )
            else:
                print(f"Reusing {cache_name} feature cache: {candidate}")
            return FrozenFeatureDataset(candidate)

    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata = _valid_cache(cache_dir, identity)
    if metadata is not None:
        print(f"Reusing {cache_name} feature cache: {cache_dir}")
        return FrozenFeatureDataset(cache_dir)

    count = len(subset)
    progress = _valid_progress(cache_dir, identity)
    writer = None
    if progress is None:
        layout = None
        offset = 0
        print(
            f"Building {cache_name} feature cache. This is a one-time image-tower pass; "
            f"destination: {cache_dir}"
        )
    else:
        layout = {
            key: value for key, value in progress.items() if key != "completed_samples"
        }
        offset = int(progress["completed_samples"])
        _check_remaining_disk_space(cache_dir, layout, offset)
        writer = _DiskArrayWriter(cache_dir, layout, truncate=False)
        print(f"Resuming {cache_name} feature cache: {offset}/{count} samples")

    if offset == count:
        _write_json_atomic(cache_dir / "metadata.json", layout)
        (cache_dir / _PROGRESS_FILE).unlink(missing_ok=True)
        if writer is not None:
            writer.close()
        print(f"{cache_name.capitalize()} feature cache ready: {cache_dir}")
        return FrozenFeatureDataset(cache_dir)

    remaining_subset = Subset(subset, range(offset, count))
    loader = DataLoader(
        remaining_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    last_checkpoint = offset
    progress_bar = tqdm(
        desc=f"{cache_name} feature cache",
        initial=offset,
        total=count,
        unit="sample",
    )
    try:
        for items in loader:
            images = items["img"].to(device, non_blocking=True)
            with _autocast(device, amp_dtype):
                patch_feature_list = model.encode_image(images)
            if len(patch_feature_list) != 1:
                raise RuntimeError(
                    "Feature cache currently requires exactly one patch feature level"
                )
            patch_features = patch_feature_list[0]
            if writer is None:
                layout = {
                    "identity": identity,
                    "samples": count,
                    "image_size": image_size,
                    "embedding_dim": int(patch_features.shape[-1]),
                    "patch_tokens": int(patch_features.shape[1]),
                    "cache_dtype": cache_dtype,
                }
                _check_remaining_disk_space(cache_dir, layout, offset)
                writer = _DiskArrayWriter(cache_dir, layout, truncate=True)
                _flush_progress(cache_dir, writer, layout, offset)

            batch_count = patch_features.shape[0]
            writer.write(
                "patch_features",
                offset,
                patch_features.detach().float().cpu().numpy(),
            )
            writer.write(
                "masks",
                offset,
                (items["img_mask"].squeeze(1) > 0.5).numpy(),
            )
            offset += batch_count
            progress_bar.update(batch_count)

            if (
                offset == count
                or offset - last_checkpoint >= checkpoint_interval * batch_size
            ):
                _flush_progress(cache_dir, writer, layout, offset)
                last_checkpoint = offset
    except BaseException:
        if writer is not None:
            try:
                _flush_progress(cache_dir, writer, layout, offset)
                print(
                    f"{cache_name.capitalize()} feature cache progress saved: "
                    f"{offset}/{count} samples"
                )
            finally:
                writer.close()
        raise
    finally:
        progress_bar.close()

    if writer is None or offset != count:
        raise RuntimeError(f"Incomplete feature cache: wrote {offset}/{count} samples")
    _flush_progress(cache_dir, writer, layout, offset)
    _write_json_atomic(cache_dir / "metadata.json", layout)
    (cache_dir / _PROGRESS_FILE).unlink(missing_ok=True)
    writer.close()
    print(f"{cache_name.capitalize()} feature cache ready: {cache_dir}")
    return FrozenFeatureDataset(cache_dir)


class FrozenFeatureDataset(Dataset):
    def __init__(self, cache_dir: str | Path):
        self._fds = None
        self.cache_dir = Path(cache_dir)
        self.metadata = json.loads(
            (self.cache_dir / "metadata.json").read_text(encoding="utf-8")
        )
        self._specs = _array_specs(self.metadata)

    def __len__(self):
        return self.metadata["samples"]

    def _open(self):
        if self._fds is not None:
            return
        self._fds = {
            name: os.open(self.cache_dir / filename, os.O_RDONLY)
            for name, filename in _ARRAY_FILES.items()
        }

    def _read_tensor(self, name: str, index: int):
        dtype, shape = self._specs[name]
        bytes_per_sample = _sample_bytes(dtype, shape)
        buffer = _read_exact(
            self._fds[name],
            bytes_per_sample,
            index * bytes_per_sample,
        )
        array = np.frombuffer(buffer, dtype=dtype)
        if shape:
            array = array.reshape(shape)
        return torch.from_numpy(array)

    def close(self):
        for fd in (getattr(self, "_fds", None) or {}).values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds = None

    def __del__(self):
        self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_fds"] = None
        return state

    def __getitem__(self, index):
        self._open()
        return {
            "patch_features": self._read_tensor("patch_features", index),
            "img_mask": self._read_tensor("masks", index).unsqueeze(0),
        }
