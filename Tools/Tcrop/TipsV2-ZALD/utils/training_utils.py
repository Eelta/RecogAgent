import hashlib
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_transforms(image_size):
    image_transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
        ]
    )
    mask_transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.NEAREST,
            ),
            transforms.ToTensor(),
        ]
    )
    return image_transform, mask_transform


def resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def resolve_amp_dtype(device, precision):
    if precision == "fp32" or device.type != "cuda":
        return None
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 was requested but is not supported by this GPU")
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"Unsupported precision: {precision}")


def autocast_context(device, amp_dtype):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def configure_runtime(args, device):
    if device.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.allow_tf32 = args.allow_tf32
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    if args.cudnn_benchmark:
        torch.backends.cudnn.deterministic = False
    torch.set_float32_matmul_precision("high" if args.allow_tf32 else "highest")


def split_hash(subset) -> str:
    digest = hashlib.sha256()
    indices = list(subset.indices)
    dataset = subset.dataset
    while isinstance(dataset, torch.utils.data.Subset):
        indices = [dataset.indices[index] for index in indices]
        dataset = dataset.dataset
    for index in sorted(indices):
        sample = dataset.samples[index]
        identity = sample if isinstance(sample, dict) else str(sample)
        digest.update(
            json.dumps(
                identity, sort_keys=True, ensure_ascii=False, default=str
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_torch_save(payload, path: str | Path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, eps=1e-6):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(self, probabilities, target):
        target = target.long()
        probabilities = probabilities.clamp(self.eps, 1.0 - self.eps)
        selected = probabilities.gather(1, target.unsqueeze(1)).squeeze(1)
        return (-((1.0 - selected) ** self.gamma) * selected.log()).mean()


class BinaryDiceLoss(nn.Module):
    def forward(self, prediction, target):
        prediction = prediction.flatten(1)
        target = target.flatten(1)
        intersection = (prediction * target).sum(dim=1)
        score = (2.0 * intersection + 1.0) / (
            prediction.sum(dim=1) + target.sum(dim=1) + 1.0
        )
        return 1.0 - score.mean()
