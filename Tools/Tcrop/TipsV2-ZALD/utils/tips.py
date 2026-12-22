import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptLearner(nn.Module):
    def __init__(self, model):
        super().__init__()
        dimension = int(model.embed_dim)
        dtype = model.dtype
        self.normal_prototype = nn.Parameter(torch.empty(dimension, dtype=dtype))
        self.defect_prototype = nn.Parameter(torch.empty(dimension, dtype=dtype))
        nn.init.normal_(self.normal_prototype, std=0.02)
        nn.init.normal_(self.defect_prototype, std=0.02)

    @property
    def prototypes(self) -> torch.Tensor:
        return F.normalize(
            torch.stack([self.normal_prototype, self.defect_prototype]),
            dim=-1,
        )

    def forward(
        self,
        patch_features: torch.Tensor,
        temperature: float = 0.07,
    ) -> torch.Tensor:
        if patch_features.ndim != 3:
            raise ValueError("patch_features must have shape [B, N, C]")
        if patch_features.shape[-1] != self.normal_prototype.numel():
            raise ValueError("Patch feature and prototype dimensions do not match")
        features = F.normalize(patch_features.float(), dim=-1)
        prototypes = self.prototypes.float()
        return features @ prototypes.transpose(0, 1) / temperature

    def defect_probabilities(self, patch_features: torch.Tensor) -> torch.Tensor:
        return self(patch_features).softmax(dim=-1)[..., 1]

    def probability_map(
        self,
        patch_features: torch.Tensor,
        image_size: int | tuple[int, int],
    ) -> torch.Tensor:
        probabilities = self(patch_features).softmax(dim=-1)
        side = int(probabilities.shape[1] ** 0.5)
        if side * side != probabilities.shape[1]:
            raise ValueError("The number of TIPSv2 patch tokens must be square")
        maps = probabilities.reshape(probabilities.shape[0], side, side, 2).permute(
            0, 3, 1, 2
        )
        return F.interpolate(
            maps.float(), size=image_size, mode="bilinear", align_corners=False
        )

    def defect_heatmap(
        self,
        patch_features: torch.Tensor,
        image_size: int | tuple[int, int],
    ) -> torch.Tensor:
        return self.probability_map(patch_features, image_size)[:, 1]
