import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms
from utils import load
from utils.candidate_config import CandidateCropConfig
from utils.tips import PromptLearner

PROJECT_DIR = Path(__file__).resolve().parent
RECOG_AGENT_DIR = PROJECT_DIR.parents[2]


IMAGE_PATH = PROJECT_DIR / "hard.png"


ZERO_SHOT_CONFIG_PATH = PROJECT_DIR / "weights/best_zero_shot_config.json"

CHECKPOINT_PATH = PROJECT_DIR / "weights/best.pth"
FALLBACK_CHECKPOINT_PATH = PROJECT_DIR / "weights/latest.pth"
MODEL_PATH = RECOG_AGENT_DIR / "hugging_face_cache/tipsv2-l14"

OUTPUT_DIR = PROJECT_DIR / "results/single_image"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


CLASSIFICATION_THRESHOLD = 0.5


IMAGE_SIZE = 448


def configure_strict_zero_shot(
    config_path: str | Path,
) -> tuple[dict, CandidateCropConfig]:
    global CHECKPOINT_PATH
    global MODEL_PATH
    global IMAGE_SIZE

    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen zero-shot config not found: {path}. Run train.py first."
        )
    raw = path.read_bytes()
    config = json.loads(raw.decode("utf-8"))
    supported_protocols = {
        "strict_zero_shot_v1",
        "strict_zero_shot_v2_fixed_classification",
        "strict_localization_v3_raw_pixel_ap",
        "strict_localization_v4_gated_relative_boxes",
        "strict_localization_v5_optuna_gated_relative",
        "strict_localization_v6_optuna_full_postprocessing",
        "strict_localization_v7_fixed_postprocessing",
    }
    if config.get("protocol") not in supported_protocols:
        raise ValueError("Unsupported or non-strict zero-shot configuration")
    if config.get("backbone") != "tipsv2-l14":
        raise ValueError("Strict inference requires TIPSv2-L/14")

    checkpoint = Path(config["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = path.parent / checkpoint
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Frozen TIPS checkpoint not found: {checkpoint}")
    checkpoint_hash = hashlib.sha256()
    with checkpoint.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            checkpoint_hash.update(chunk)
    if checkpoint_hash.hexdigest() != config["checkpoint_sha256"]:
        raise RuntimeError(
            "Frozen checkpoint hash does not match best_zero_shot_config.json"
        )

    image_size = int(config["image_size"])
    if image_size != 448:
        raise ValueError("TIPSv2-L/14 strict protocol requires image_size=448")
    CHECKPOINT_PATH = checkpoint
    configured_model_path = Path(config["model_path"]).expanduser()
    if not configured_model_path.is_absolute():
        configured_model_path = PROJECT_DIR / configured_model_path
    configured_model_path = configured_model_path.resolve()
    if configured_model_path.is_dir():
        MODEL_PATH = configured_model_path
    elif MODEL_PATH.is_dir():
        print(
            "Configured TIPSv2 path no longer exists; using relocated model: "
            f"{MODEL_PATH}"
        )
    else:
        raise FileNotFoundError(
            "Neither the configured nor relocated TIPSv2 directory exists: "
            f"{configured_model_path}, {MODEL_PATH}"
        )
    IMAGE_SIZE = image_size

    crop_config = CandidateCropConfig()
    config["_stored_protocol"] = config["protocol"]
    config["protocol"] = "strict_localization_v7_fixed_postprocessing"
    config["candidate_crop_config"] = asdict(crop_config)
    _validate_crop_config(crop_config)
    config["_resolved_config_path"] = str(path)
    config["_config_sha256"] = hashlib.sha256(raw).hexdigest()
    config["_resolved_checkpoint"] = str(checkpoint)
    return config, crop_config


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def normalize_map(array: np.ndarray) -> np.ndarray:
    low, high = float(array.min()), float(array.max())
    return (array - low) / max(high - low, 1e-8)


def _validate_crop_config(config: CandidateCropConfig) -> None:
    if not 0.0 < config.relative_localization_threshold <= 1.0:
        raise ValueError("Candidate relative_localization_threshold must be in (0, 1].")
    if config.gaussian_sigma < 0.0:
        raise ValueError("Candidate gaussian_sigma cannot be negative.")
    if not 0.0 <= config.min_area_ratio <= 1.0:
        raise ValueError("Candidate min_area_ratio must be in [0, 1].")
    if config.morph_kernel_size < 1:
        raise ValueError("Candidate morph_kernel_size must be positive.")
    if config.open_iterations < 0 or config.close_iterations < 0:
        raise ValueError("Morphology iteration counts cannot be negative.")
    if config.localization_scale <= 0.0:
        raise ValueError("Candidate localization_scale must be positive.")
    if (
        config.localization_expand_ratio < 0.0
        or config.expand_ratio < 0.0
        or config.min_crop_ratio < 0.0
    ):
        raise ValueError("Crop expansion and minimum size ratios cannot be negative.")
    if config.max_regions < 1:
        raise ValueError("Candidate max_regions must be at least 1.")
    if not 0.0 <= config.nms_iou_threshold <= 1.0:
        raise ValueError("Candidate nms_iou_threshold must be in [0, 1].")


def _expand_box(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    expand_ratio: float,
    min_crop_ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    box_width, box_height = x2 - x1, y2 - y1
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    min_width = max(1.0, image_width * min_crop_ratio)
    min_height = max(1.0, image_height * min_crop_ratio)
    target_width = max(box_width * (1.0 + 2.0 * expand_ratio), min_width)
    target_height = max(box_height * (1.0 + 2.0 * expand_ratio), min_height)

    x1 = max(0, int(np.floor(center_x - target_width / 2.0)))
    y1 = max(0, int(np.floor(center_y - target_height / 2.0)))
    x2 = min(image_width, int(np.ceil(center_x + target_width / 2.0)))
    y2 = min(image_height, int(np.ceil(center_y + target_height / 2.0)))
    return x1, y1, x2, y2


def _scale_box(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    scale: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    target_width = max(1.0, (x2 - x1) * scale)
    target_height = max(1.0, (y2 - y1) * scale)
    return (
        max(0, int(np.floor(center_x - target_width / 2.0))),
        max(0, int(np.floor(center_y - target_height / 2.0))),
        min(image_width, int(np.ceil(center_x + target_width / 2.0))),
        min(image_height, int(np.ceil(center_y + target_height / 2.0))),
    )


def _box_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(first_area + second_area - intersection, 1)


def _normalized_box_1000(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> list[int]:
    x1, y1, x2, y2 = box
    return [
        round(1000 * x1 / image_width),
        round(1000 * y1 / image_height),
        round(1000 * x2 / image_width),
        round(1000 * y2 / image_height),
    ]


def generate_candidate_patches(
    original: Image.Image,
    anomaly_map: np.ndarray,
    config: CandidateCropConfig | None = None,
) -> list[dict]:
    config = config or CandidateCropConfig()
    _validate_crop_config(config)
    if anomaly_map.ndim != 2 or anomaly_map.size == 0:
        raise ValueError("anomaly_map must be a non-empty 2-D array.")
    if not np.isfinite(anomaly_map).all():
        raise ValueError("anomaly_map contains NaN or infinite values.")

    raw_probabilities = np.clip(anomaly_map, 0.0, 1.0).astype(np.float32, copy=False)

    probabilities = (
        gaussian_filter(raw_probabilities, sigma=config.gaussian_sigma)
        if config.gaussian_sigma > 0.0
        else raw_probabilities
    )
    response_low = float(probabilities.min())
    response_high = float(probabilities.max())
    if response_high - response_low < 1e-8:
        return []
    relative_cutoff = response_low + config.relative_localization_threshold * (
        response_high - response_low
    )
    binary = np.uint8(probabilities >= relative_cutoff) * 255
    kernel_size = config.morph_kernel_size
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    if config.open_iterations:
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
            iterations=config.open_iterations,
        )
    if config.close_iterations:
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=config.close_iterations,
        )

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8,
    )
    map_height, map_width = probabilities.shape
    image_width, image_height = original.size
    min_component_area = max(1, round(probabilities.size * config.min_area_ratio))
    candidates = []
    for label in range(1, component_count):
        x, y, width, height, area = stats[label]
        if area < min_component_area:
            continue
        component_scores = probabilities[labels == label]
        mean_score = float(component_scores.mean())
        max_score = float(component_scores.max())
        location_confidence = 0.35 * mean_score + 0.65 * max_score

        map_box = (x, y, x + width, y + height)
        response_box = (
            int(np.floor(map_box[0] * image_width / map_width)),
            int(np.floor(map_box[1] * image_height / map_height)),
            int(np.ceil(map_box[2] * image_width / map_width)),
            int(np.ceil(map_box[3] * image_height / map_height)),
        )
        localization_box = _scale_box(
            response_box,
            image_width,
            image_height,
            config.localization_scale,
        )
        localization_box = _expand_box(
            localization_box,
            image_width,
            image_height,
            config.localization_expand_ratio,
            0.0,
        )
        crop_box = _expand_box(
            response_box,
            image_width,
            image_height,
            config.expand_ratio,
            config.min_crop_ratio,
        )
        candidates.append((location_confidence, area, localization_box, crop_box))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = []
    for candidate in candidates:
        if any(
            _box_iou(candidate[3], kept[3]) > config.nms_iou_threshold
            for kept in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= config.max_regions:
            break

    original_rgb = original if original.mode == "RGB" else original.convert("RGB")
    results = []
    for region_id, (confidence, _, localization_box, crop_box) in enumerate(selected):
        results.append(
            {
                "region_id": region_id,
                "image": original_rgb.crop(crop_box),
                "bbox_xyxy_original": list(localization_box),
                "bbox_norm_1000": _normalized_box_1000(
                    localization_box,
                    image_width,
                    image_height,
                ),
                "crop_bbox_xyxy_original": list(crop_box),
                "crop_bbox_norm_1000": _normalized_box_1000(
                    crop_box,
                    image_width,
                    image_height,
                ),
                "location_confidence": round(confidence, 4),
            }
        )
    if original_rgb is not original:
        original_rgb.close()
    return results


def build_models(device: torch.device):
    model = load(device=device, model_path=str(MODEL_PATH))
    prompt_learner = PromptLearner(model)

    checkpoint = load_checkpoint(CHECKPOINT_PATH, torch.device("cpu"))
    if "prompt_learner" not in checkpoint:
        raise KeyError(f"Invalid TIPS checkpoint: {CHECKPOINT_PATH}")
    if checkpoint.get("backbone") != "tipsv2-l14":
        raise RuntimeError("Checkpoint was not trained with the TIPSv2-L/14 backbone")
    if checkpoint.get("prototype_head") != "dual_patch_prototype_v1":
        raise RuntimeError("Checkpoint does not contain the two-prototype head")
    prompt_learner.load_state_dict(checkpoint["prompt_learner"], strict=True)

    model = model.to(device).eval()
    prompt_learner = prompt_learner.to(device).eval()
    return model, prompt_learner


def preprocess_image(path: Path) -> tuple[Image.Image, torch.Tensor]:
    with Image.open(path) as source:
        image = source.convert("RGB")
    return preprocess_pil_image(image)


def preprocess_pil_image(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    """Preprocess an in-memory image for local or FastAPI-backed inference."""
    image = image.convert("RGB")
    preprocess = transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
        ]
    )
    return image, preprocess(image).unsqueeze(0)


@torch.inference_mode()
def infer_with_patch_max(
    image_tensor: torch.Tensor,
    model: torch.nn.Module,
    prompt_learner: torch.nn.Module,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    image_tensor = image_tensor.to(device)
    patch_features = model.encode_image(image_tensor)

    anomaly_maps = []
    patch_probabilities = []
    for patch_feature in patch_features:
        anomaly_maps.append(prompt_learner.defect_heatmap(patch_feature, IMAGE_SIZE))
        patch_probabilities.append(prompt_learner.defect_probabilities(patch_feature))

    anomaly_map = torch.stack(anomaly_maps).mean(dim=0)[0]
    patch_max = torch.cat(patch_probabilities, dim=1)[0].amax()
    return anomaly_map.cpu().numpy(), float(patch_max.cpu())


def save_visualization(
    original: Image.Image,
    anomaly_map: np.ndarray,
) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    normalized = normalize_map(anomaly_map)
    heatmap = cv2.applyColorMap(
        np.uint8(normalized * 255),
        cv2.COLORMAP_JET,
    )
    original_bgr = cv2.cvtColor(np.asarray(original), cv2.COLOR_RGB2BGR)
    heatmap = cv2.resize(
        heatmap,
        (original_bgr.shape[1], original_bgr.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    overlay = cv2.addWeighted(original_bgr, 0.55, heatmap, 0.45, 0)

    overlay_path = OUTPUT_DIR / "overlay.png"
    cv2.imwrite(str(overlay_path), overlay)
    return overlay_path


def infer_and_crop(
    image_path: str | Path,
    model: torch.nn.Module,
    prompt_learner: torch.nn.Module,
    device: torch.device,
    crop_config: CandidateCropConfig | None = None,
    classification_threshold: float = CLASSIFICATION_THRESHOLD,
) -> dict:
    if not 0.0 <= classification_threshold <= 1.0:
        raise ValueError("classification_threshold must be in [0, 1]")
    original, image_tensor = preprocess_image(Path(image_path))
    anomaly_map, anomaly_score = infer_with_patch_max(
        image_tensor, model, prompt_learner, device
    )
    is_anomaly = anomaly_score >= classification_threshold
    diagnosis = "anomaly" if is_anomaly else "normal"
    crops = generate_candidate_patches(original, anomaly_map, crop_config)
    return {
        "diagnosis": diagnosis,
        "anomaly_score": anomaly_score,
        "threshold": classification_threshold,
        "anomaly_map": anomaly_map,
        "orig_image": original,
        "crops": crops,
        "candidate_regions": [
            {key: value for key, value in crop.items() if key != "image"}
            for crop in crops
        ],
    }


def save_candidate_patches(
    crops: list[dict],
    diagnosis: str | None = None,
    anomaly_score: float | None = None,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> tuple[list[Path], Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    patch_paths = []
    for crop in crops:
        patch_path = OUTPUT_DIR / f"candidate_{crop['region_id']:02d}.png"
        crop["image"].save(patch_path)
        patch_paths.append(patch_path)

    metadata_path = OUTPUT_DIR / "candidate_regions.json"
    metadata = [
        {key: value for key, value in crop.items() if key != "image"} for crop in crops
    ]
    payload = {"candidate_regions": metadata}
    if diagnosis is not None:
        if anomaly_score is None:
            raise ValueError("anomaly_score is required when diagnosis is provided")
        payload = {
            "diagnosis": diagnosis,
            "anomaly_score": anomaly_score,
            "threshold": threshold,
            **payload,
        }
    metadata_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return patch_paths, metadata_path


def main() -> dict:
    global CHECKPOINT_PATH
    if ZERO_SHOT_CONFIG_PATH.is_file():
        frozen_config, crop_config = configure_strict_zero_shot(ZERO_SHOT_CONFIG_PATH)
        evaluation_protocol = frozen_config["protocol"]
    elif CHECKPOINT_PATH.is_file() or FALLBACK_CHECKPOINT_PATH.is_file():
        evaluation_protocol = "checkpoint_fallback_unvalidated"
        if not CHECKPOINT_PATH.is_file():
            CHECKPOINT_PATH = FALLBACK_CHECKPOINT_PATH
        checkpoint = load_checkpoint(CHECKPOINT_PATH, torch.device("cpu"))
        if checkpoint.get("prototype_head") != "dual_patch_prototype_v1":
            raise RuntimeError("Fallback checkpoint is not a TIPS dual-prototype model")
        frozen_config = {
            "seed": 0,
            "selected_epoch": int(checkpoint.get("epoch", 0)),
        }
        crop_config = CandidateCropConfig()
        print(
            f"WARNING: using {CHECKPOINT_PATH.name} with default thresholds because "
            "best_zero_shot_config.json is not available."
        )
    else:
        raise FileNotFoundError(
            "No TIPS inference checkpoint found. Expected either "
            f"{ZERO_SHOT_CONFIG_PATH}, {CHECKPOINT_PATH}, or "
            f"{FALLBACK_CHECKPOINT_PATH}"
        )
    image_path = Path(IMAGE_PATH).expanduser()
    checkpoint_path = Path(CHECKPOINT_PATH).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {image_path}\n"
            "Set IMAGE_PATH at the top of Test_one.py."
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"TIPS checkpoint not found: {checkpoint_path}")

    device = torch.device(DEVICE)
    inference_seed = int(frozen_config["seed"])
    torch.manual_seed(inference_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(inference_seed)

    print(f"Device: {device}")
    print(f"Input: {image_path}")
    print(f"Protocol: {evaluation_protocol}")
    print(
        "Frozen zero-shot config: "
        f"{ZERO_SHOT_CONFIG_PATH if evaluation_protocol.startswith('strict_') else 'not used'}"
    )
    print(f"Selected source epoch: {frozen_config['selected_epoch']}")
    print(f"TIPS checkpoint: {checkpoint_path}")
    print(f"TIPSv2 model directory: {MODEL_PATH}")

    model, prompt_learner = build_models(device)
    result = infer_and_crop(
        image_path,
        model,
        prompt_learner,
        device,
        crop_config,
    )
    overlay_path = save_visualization(
        result["orig_image"],
        result["anomaly_map"],
    )
    patch_paths, metadata_path = save_candidate_patches(
        result["crops"],
        diagnosis=result["diagnosis"],
        anomaly_score=result["anomaly_score"],
        threshold=result["threshold"],
    )

    print(
        f"Diagnosis: {result['diagnosis']} "
        f"(anomaly_score={result['anomaly_score']:.6f}, "
        f"threshold={result['threshold']:.2f})"
    )
    print(f"Overlay saved to: {overlay_path}")
    print(f"Candidate patches: {len(patch_paths)}")
    for patch_path, region in zip(patch_paths, result["candidate_regions"]):
        print(
            f"  {patch_path}: bbox={region['bbox_xyxy_original']}, "
            f"bbox_norm_1000={region['bbox_norm_1000']}, "
            f"confidence={region['location_confidence']:.4f}"
        )
    print(f"Candidate metadata saved to: {metadata_path}")
    return result


if __name__ == "__main__":
    main()
