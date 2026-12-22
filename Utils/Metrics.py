import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)


def bbox_iou(box1, box2):
    """Calculate IoU for two [xmin, ymin, xmax, ymax] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0


def norm_bbox_to_xyxy(bbox, width, height):
    """Convert a normalized 0-1000 bbox dictionary to original pixels."""
    return [
        bbox["xmin"] / 1000 * width,
        bbox["ymin"] / 1000 * height,
        bbox["xmax"] / 1000 * width,
        bbox["ymax"] / 1000 * height,
    ]


class MetricsAccumulator:
    """Accumulate and report the shared T-Crop evaluation metrics."""

    def __init__(self, prediction_threshold=0.5):
        self.prediction_threshold = prediction_threshold
        self.records = []
        self.ious = []
        self.region_hits_01 = 0
        self.region_hits_03 = 0
        self.defect_total = 0

    def update(
        self,
        *,
        dataset,
        label,
        score,
        gt_bboxes,
        pred_boxes,
        original_size,
    ):
        """Add one successfully evaluated sample and return its predicted label."""
        score = float(score)
        pred_label = int(score >= self.prediction_threshold)
        self.records.append(
            {
                "dataset": dataset,
                "label": int(label),
                "score": score,
                "pred_label": pred_label,
            }
        )

        if label == 1:
            self.defect_total += 1
            width, height = original_size
            best_iou = 0.0
            if pred_boxes:
                for gt_bbox in gt_bboxes:
                    gt_xyxy = norm_bbox_to_xyxy(gt_bbox, width, height)
                    for pred_box in pred_boxes:
                        best_iou = max(best_iou, bbox_iou(gt_xyxy, pred_box))

            self.ious.append(best_iou)
            if best_iou > 0.1:
                self.region_hits_01 += 1
            if best_iou > 0.3:
                self.region_hits_03 += 1

        return pred_label

    def compute(self):
        """Compute per-dataset, macro, global, and localization metrics."""
        if not self.records:
            raise ValueError("No successfully evaluated samples")

        dataset_results = defaultdict(lambda: {"y_true": [], "y_pred": []})
        for record in self.records:
            values = dataset_results[record["dataset"]]
            values["y_true"].append(record["label"])
            values["y_pred"].append(record["pred_label"])

        balanced_accs = []
        anomaly_recalls = []
        f1_scores = []
        per_dataset = {}

        for dataset, values in dataset_results.items():
            y_true = values["y_true"]
            y_pred = values["y_pred"]
            balanced_acc = balanced_accuracy_score(y_true, y_pred)
            anomaly_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            balanced_accs.append(balanced_acc)
            anomaly_recalls.append(anomaly_recall)
            f1_scores.append(f1)
            per_dataset[dataset] = {
                "balanced_accuracy": round(float(balanced_acc), 4),
                "anomaly_recall": round(float(anomaly_recall), 4),
                "f1_score": round(float(f1), 4),
            }

        summary = {
            "per_dataset": per_dataset,
            "macro_average": {
                "balanced_accuracy": round(float(np.mean(balanced_accs)), 4),
                "anomaly_recall": round(float(np.mean(anomaly_recalls)), 4),
                "f1_score": round(float(np.mean(f1_scores)), 4),
            },
            "global_auroc": round(
                float(
                    roc_auc_score(
                        [record["label"] for record in self.records],
                        [record["score"] for record in self.records],
                    )
                ),
                4,
            ),
        }

        if self.ious:
            summary["localization"] = {
                "mean_iou": round(float(np.mean(self.ious)), 4),
                "iou_0.1": round(self.region_hits_01 / self.defect_total, 4),
                "iou_0.3": round(self.region_hits_03 / self.defect_total, 4),
            }

        return summary

    @staticmethod
    def print_summary(summary):
        print("\n====================")
        print("Per Dataset Metrics")
        print("====================")
        for dataset, values in summary["per_dataset"].items():
            print(f"\n{dataset}")
            print(f"  Balanced Accuracy: {values['balanced_accuracy']:.4f}")
            print(f"  Anomaly Recall:    {values['anomaly_recall']:.4f}")
            print(f"  F1-score:          {values['f1_score']:.4f}")

        macro = summary["macro_average"]
        print("\n====================")
        print("Macro Average")
        print("====================")
        print(f"Balanced Accuracy: {macro['balanced_accuracy']:.4f}")
        print(f"Anomaly Recall:    {macro['anomaly_recall']:.4f}")
        print(f"F1-score:          {macro['f1_score']:.4f}")

        print("\n====================")
        print("Global AUROC")
        print("====================")
        print(f"AUROC: {summary['global_auroc']:.4f}")

        print("\n====================")
        print("Localization")
        print("====================")
        localization = summary.get("localization")
        if localization:
            print(f"Mean IoU:  {localization['mean_iou']:.4f}")
            print(f"IoU@0.1:   {localization['iou_0.1']:.4f}")
            print(f"IoU@0.3:   {localization['iou_0.3']:.4f}")
        else:
            print("No defect localization")

    def finalize(self, output_path, extra_summary=None):
        """Compute, print, optionally extend, and save the metric summary."""
        summary = self.compute()
        self.print_summary(summary)
        if extra_summary:
            summary.update(extra_summary)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
        print("\nSaved:", output_path)
        return summary
