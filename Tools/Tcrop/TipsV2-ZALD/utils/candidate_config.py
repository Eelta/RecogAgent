from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateCropConfig:
    relative_localization_threshold: float = 0.5
    gaussian_sigma: float = 4.0
    min_area_ratio: float = 0.0005
    morph_kernel_size: int = 7
    open_iterations: int = 1
    close_iterations: int = 2
    localization_scale: float = 1.0
    localization_expand_ratio: float = 0.04
    expand_ratio: float = 0.15
    min_crop_ratio: float = 0.04
    max_regions: int = 5
    nms_iou_threshold: float = 0.7
