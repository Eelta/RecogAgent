"""Agent-gated TIPS fusion post-processing (frozen hyper-parameters).

This module owns the fixed NMS-based fusion of agent detection boxes with TIPS
candidate boxes. ``Test_agent.py`` consumes it as a black box so the fusion
pipeline stays a single, frozen owner.

Frozen hyper-parameters
-----------------------
These were selected once on a development split and are intentionally kept
fixed: do NOT re-tune them per experiment/run to avoid selection bias on the
evaluation set. Any intended change is a deliberate pipeline decision, not a
per-run sweep.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
for _path in (_SCRIPT_DIR, _SCRIPT_DIR / "Tcrop"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from Tcrop_ex import request_tips_analysis

FUSION_AGENT_SCORE = 0.8  # score assigned to agent regions in NMS pool
FUSION_NMS_IOU = 0.7  # NMS suppression IoU threshold
FUSION_MAX_REGIONS = 5  # max boxes kept after NMS
FUSION_TIPS_TIMEOUT_SECONDS = 30  # timeout for the post-processing TIPS call


def box_iou(box1, box2):
    """IoU between two [xmin, ymin, xmax, ymax] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0


def nms_fuse_boxes(
    boxes_scores, nms_iou=FUSION_NMS_IOU, max_regions=FUSION_MAX_REGIONS
):
    """Greedy NMS on (box, score) pairs."""
    items = sorted(boxes_scores, key=lambda x: x[1], reverse=True)
    kept = []
    for box, score in items:
        if any(box_iou(box, kept_box) >= nms_iou for kept_box, _ in kept):
            continue
        kept.append((box, score))
        if len(kept) >= max_regions:
            break
    return [box for box, _ in kept]


def request_tips_payload_safe(image_path):
    """Return TIPS payload or None on failure; used only for post-processing."""
    try:
        return request_tips_analysis(
            image_path,
            timeout=FUSION_TIPS_TIMEOUT_SECONDS,
        )
    except Exception:
        return None


def fuse_regions_with_tips(regions, tips_payload, image_size):
    """Fuse agent regions with TIPS candidates using agent-gated NMS.

    This is the frozen post-processing (see FUSION_* constants):
      - agent regions get score ``FUSION_AGENT_SCORE``
      - all TIPS candidates get their location_confidence
      - NMS with ``FUSION_NMS_IOU``, keep at most ``FUSION_MAX_REGIONS`` boxes
    """
    width, height = image_size
    agent_boxes = [region["bbox_xyxy_original"] for region in regions]
    tips_candidates = (tips_payload or {}).get("candidates", [])
    detections = [(box, FUSION_AGENT_SCORE) for box in agent_boxes]
    detections += [
        (
            candidate["bbox_xyxy_original"],
            float(candidate.get("location_confidence", 0.0)),
        )
        for candidate in tips_candidates
    ]
    fused_boxes = nms_fuse_boxes(
        detections,
        nms_iou=FUSION_NMS_IOU,
        max_regions=FUSION_MAX_REGIONS,
    )

    fused_regions = []
    for region_id, box in enumerate(fused_boxes):
        bbox_norm = {
            "xmin": round(box[0] / width * 1000),
            "ymin": round(box[1] / height * 1000),
            "xmax": round(box[2] / width * 1000),
            "ymax": round(box[3] / height * 1000),
        }
        fused_regions.append(
            {
                "region_id": region_id,
                "bbox_xyxy_original": [float(value) for value in box],
                "bbox_norm_1000": bbox_norm,
                "description": "fused agent+tips region",
            }
        )
    return fused_regions
