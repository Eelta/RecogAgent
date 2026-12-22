import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F


class FrozenTIPSv2(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.embed_dim = model.config.embed_dim

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()

    @property
    def dtype(self) -> torch.dtype:
        return self.model.text_encoder.token_embedding.weight.dtype

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor):
        output = self.model.encode_image(images)
        return [output.patch_tokens]

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        return self


def load(device: torch.device, model_path: str) -> FrozenTIPSv2:
    path = Path(model_path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"TIPSv2 model directory not found: {path}")
    required = ("config.json", "model.safetensors", "tokenizer.model")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete TIPSv2 model directory {path}; missing: {missing}"
        )

    print(f"TIPSv2 backbone: {path}")

    os.environ["XFORMERS_DISABLED"] = "1"
    config_class, model_class = _load_local_classes(path)
    config = config_class.from_pretrained(path, local_files_only=True)
    model = model_class.from_pretrained(
        path,
        config=config,
        local_files_only=True,
    )
    _replace_vision_attention_with_sdpa(model.vision_encoder)
    return FrozenTIPSv2(model).to(device).eval()


def _load_local_classes(path: Path):
    digest = hashlib.sha1(str(path).encode(), usedforsecurity=False).hexdigest()[:12]
    package_name = f"_tips_tipsv2_{digest}"
    package = sys.modules.get(package_name)
    if package is None:
        package = types.ModuleType(package_name)
        package.__path__ = [str(path)]
        package.__package__ = package_name
        sys.modules[package_name] = package

    def import_module(module_name):
        qualified = f"{package_name}.{module_name}"
        if qualified in sys.modules:
            return sys.modules[qualified]
        source = path / f"{module_name}.py"
        spec = importlib.util.spec_from_file_location(qualified, source)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import TIPSv2 module: {source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified] = module
        spec.loader.exec_module(module)
        return module

    configuration = import_module("configuration_tips")
    modeling = import_module("modeling_tips")
    return configuration.TIPSv2Config, modeling.TIPSv2Model


def _replace_vision_attention_with_sdpa(vision_encoder):
    for module in vision_encoder.modules():
        if not all(hasattr(module, name) for name in ("qkv", "proj", "num_heads")):
            continue
        module.forward = types.MethodType(_sdpa_attention_forward, module)


def _sdpa_attention_forward(self, x: torch.Tensor, attn_bias=None):
    if attn_bias is not None:
        raise ValueError("TIPSv2 SDPA adapter does not support nested attention")

    batch, tokens, channels = x.shape
    qkv = self.qkv(x).reshape(
        batch,
        tokens,
        3,
        self.num_heads,
        channels // self.num_heads,
    )
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    dropout = self.attn_drop.p if self.training else 0.0
    x = F.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=dropout,
        scale=self.scale,
    )
    x = x.transpose(1, 2).reshape(batch, tokens, channels)
    return self.proj_drop(self.proj(x))
