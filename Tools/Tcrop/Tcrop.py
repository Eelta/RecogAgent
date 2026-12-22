"""Reusable normalized-box cropping tool for multimodal LangChain agents."""

import base64
import io
import math
from pathlib import Path

from langchain.tools import tool
from PIL import Image
from pydantic import BaseModel, Field, model_validator

TCROP_A_TOOL_NAME = "tcrop_a"
TCROP_A_TOOL_DESCRIPTION = (
    "This tool allows you to crop one or more regions from the original image for closer inspection. "
    "Submit the crop boxes as a list of [xmin, ymin, xmax, ymax] coordinates normalized to the "
    "0-1000 range relative to the original image. All requested boxes are converted by the tool back "
    "to pixel coordinates in the original image, cropped from the full-resolution original, and "
    "returned as images in the same order as requested."
    "The cropped results are only magnified views and do not themselves indicate the presence of defects. Determine the exact "
    "defect boundaries in the coordinate system of the original image."
)
TCROP_A_IMAGE_CONTENT_TYPE = "image"
# This tool intentionally returns image blocks only and no textual payload.
TCROP_A_RETURN_TEXT = None
TCROP_A_MAX_CALLS = 5
TCROP_A_MIN_API_SIDE = 12


class TcropAInput(BaseModel):
    boxes: list[list[float]] = Field(
        min_length=1,
        description=(
            "One or more [xmin,ymin,xmax,ymax] boxes, each normalized to 0-1000 "
            "coordinates in the original image"
        ),
    )

    @model_validator(mode="after")
    def validate_boxes(self):
        for index, box in enumerate(self.boxes):
            if len(box) != 4:
                raise ValueError(f"boxes[{index}] must contain exactly four values")
            xmin, ymin, xmax, ymax = box
            if not all(math.isfinite(value) for value in box):
                raise ValueError(f"boxes[{index}] must contain finite values")
            if not (0 <= xmin < xmax <= 1000 and 0 <= ymin < ymax <= 1000):
                raise ValueError(
                    f"boxes[{index}] must be ordered and within normalized 0-1000 coordinates"
                )
        return self


def _image_to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _normalized_crop(original, bbox):
    xmin, ymin, xmax, ymax = bbox
    return original.crop(
        (
            max(0, math.floor(xmin / 1000 * original.width)),
            max(0, math.floor(ymin / 1000 * original.height)),
            min(original.width, math.ceil(xmax / 1000 * original.width)),
            min(original.height, math.ceil(ymax / 1000 * original.height)),
        )
    )


def _api_safe_image(image):
    if min(image.size) >= TCROP_A_MIN_API_SIDE:
        return image
    scale = max(
        TCROP_A_MIN_API_SIDE / image.width,
        TCROP_A_MIN_API_SIDE / image.height,
    )
    return image.resize(
        (math.ceil(image.width * scale), math.ceil(image.height * scale)),
        Image.Resampling.BICUBIC,
    )


def build_tcrop_a_tool(image_path, stats=None, max_calls=TCROP_A_MAX_CALLS):
    """Build a per-image tool that returns full-resolution crops as image blocks."""
    image_path = Path(image_path)
    stats = stats if stats is not None else {"call_count": 0, "image_count": 0}
    call_count = 0

    @tool(
        TCROP_A_TOOL_NAME,
        description=TCROP_A_TOOL_DESCRIPTION,
        args_schema=TcropAInput,
    )
    def tcrop_a(boxes: list[list[float]]):
        nonlocal call_count
        if call_count >= max_calls:
            return []
        call_count += 1
        stats["call_count"] = call_count

        with Image.open(image_path) as image:
            original = image.convert("RGB")
        try:
            results = []
            for bbox in boxes:
                crop = _normalized_crop(original, bbox)
                safe_crop = _api_safe_image(crop)
                try:
                    results.append(
                        {
                            "type": TCROP_A_IMAGE_CONTENT_TYPE,
                            "url": _image_to_data_url(safe_crop),
                        }
                    )
                finally:
                    if safe_crop is not crop:
                        safe_crop.close()
                    crop.close()
            stats["image_count"] += len(results)
            return results
        finally:
            original.close()

    return tcrop_a
