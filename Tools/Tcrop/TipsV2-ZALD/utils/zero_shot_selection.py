from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Subset
from tqdm import tqdm


class PixelMetricAccumulator:
    def __init__(self, bins: int = 4096, threshold: float = 0.5):
        self.bins = bins
        self.threshold = threshold
        self.positive_hist = np.zeros(bins, dtype=np.int64)
        self.negative_hist = np.zeros(bins, dtype=np.int64)
        self.true_positive = 0
        self.false_positive = 0
        self.false_negative = 0

    def update(self, probabilities: torch.Tensor, targets: torch.Tensor):
        values = probabilities.detach().float().clamp(0, 1).cpu().numpy()
        labels = targets.detach().bool().cpu().numpy()
        indices = np.minimum(
            (values * (self.bins - 1)).astype(np.int64),
            self.bins - 1,
        )
        self.positive_hist += np.bincount(indices[labels], minlength=self.bins)
        self.negative_hist += np.bincount(indices[~labels], minlength=self.bins)
        predictions = values >= self.threshold
        self.true_positive += int(np.logical_and(predictions, labels).sum())
        self.false_positive += int(np.logical_and(predictions, ~labels).sum())
        self.false_negative += int(np.logical_and(~predictions, labels).sum())

    def compute(self) -> dict[str, float | int]:
        positives = int(self.positive_hist.sum())
        negatives = int(self.negative_hist.sum())
        if positives == 0 or negatives == 0:
            raise ValueError("Pixel metrics require both normal and defect pixels")

        true_positives = np.cumsum(self.positive_hist[::-1], dtype=np.float64)
        false_positives = np.cumsum(self.negative_hist[::-1], dtype=np.float64)
        true_positive_rate = np.concatenate(([0.0], true_positives / positives))
        false_positive_rate = np.concatenate(([0.0], false_positives / negatives))
        precision = true_positives / np.maximum(true_positives + false_positives, 1.0)
        recall_increment = self.positive_hist[::-1] / positives
        dice_denominator = (
            2 * self.true_positive + self.false_positive + self.false_negative
        )
        iou_denominator = self.true_positive + self.false_positive + self.false_negative
        return {
            "pixel_ap": float(np.sum(precision * recall_increment)),
            "pixel_auroc": float(np.trapezoid(true_positive_rate, false_positive_rate)),
            "pixel_dice_at_0.5": (2 * self.true_positive / max(dice_denominator, 1)),
            "pixel_iou_at_0.5": (self.true_positive / max(iou_denominator, 1)),
            "positive_pixels": positives,
            "negative_pixels": negatives,
            "histogram_bins": self.bins,
        }


def _dataset_labels(dataset) -> np.ndarray:
    if not hasattr(dataset, "samples") or not dataset.samples:
        raise ValueError("Dataset does not expose samples for a deterministic split")
    return np.asarray(
        [int(sample["anomaly"]) for sample in dataset.samples],
        dtype=np.int64,
    )


def stratified_source_split(dataset, validation_ratio: float, seed: int):
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("source validation ratio must be in (0, 1)")
    labels = _dataset_labels(dataset)
    generator = np.random.default_rng(seed)
    train_indices = []
    validation_indices = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        generator.shuffle(indices)
        validation_count = max(1, int(round(indices.size * validation_ratio)))
        if validation_count >= indices.size:
            raise ValueError(f"Not enough label={label} samples for source split")
        validation_indices.extend(indices[:validation_count].tolist())
        train_indices.extend(indices[validation_count:].tolist())
    generator.shuffle(train_indices)
    generator.shuffle(validation_indices)
    return Subset(dataset, train_indices), Subset(dataset, validation_indices)


def limit_validation_subset(subset: Subset, max_samples: int, seed: int):
    if max_samples <= 0 or len(subset) <= max_samples:
        return subset
    parent_labels = _dataset_labels(subset.dataset)
    labels = parent_labels[np.asarray(subset.indices)]
    generator = np.random.default_rng(seed)
    selected = []
    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        generator.shuffle(positions)
        count = max(1, round(max_samples * positions.size / len(labels)))
        selected.extend(positions[:count].tolist())
    return Subset(subset, selected[:max_samples])


@torch.inference_mode()
def validate_and_select(
    *,
    model,
    prompt_learner,
    loader,
    device,
    args,
    epoch: int,
):
    torch.manual_seed(args.source_split_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.source_split_seed)
    model.eval()
    prompt_learner.eval()
    accumulator = PixelMetricAccumulator()

    for items in tqdm(loader, desc="source validation"):
        masks = items["img_mask"].squeeze(1) > 0.5
        if "patch_features" in items:
            patch_features = [items["patch_features"].to(device, non_blocking=True)]
        else:
            images = items["img"].to(device, non_blocking=True)
            patch_features = model.encode_image(images)
        heatmaps = [
            prompt_learner.defect_heatmap(features, args.image_size)
            for features in patch_features
        ]
        accumulator.update(torch.stack(heatmaps).mean(dim=0), masks)

    prompt_learner.train()
    pixel_metrics = accumulator.compute()
    return {
        "epoch": epoch,
        "selection_score": pixel_metrics["pixel_ap"],
        "checkpoint_selection_metric": "raw_pixel_average_precision",
        "pixel_metrics": pixel_metrics,
        "source_validation_samples": len(loader.dataset),
    }
