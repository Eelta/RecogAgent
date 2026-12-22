import argparse
import base64
import io
import json
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
COPS_DIR = SCRIPT_DIR / "CoPS"
for path in (SCRIPT_DIR, PROJECT_ROOT, TOOLS_DIR, COPS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from Utils.API_Agent import KEY_PATH, get_ali_config  # noqa: E402

MODEL = "qwen3.8-max"

ALI_API_KEY, ALI_URL = get_ali_config()
NUM_ALI_THREADS = 100
OUTPUT_DIR = PROJECT_ROOT / "industrial_specs"
DEFAULT_REFERENCE_JSON = PROJECT_ROOT / "industrial_jsons" / "md.json"

MASTER_PROMPT_TEMPLATE = """
You are an expert in industrial anomaly detection, manufacturing quality inspection, and industrial knowledge engineering.

Generate a concise **Industrial Inspection Guide** for exactly one product category and one target defect.

The guide will be stored in an industrial knowledge base and retrieved during visual inspection. Write it as an experienced quality-control specialist providing practical inspection knowledge to another inspector or diagnostic agent.

Reference information:

* Product category: `{category_placeholder}`
* Target defect: `{defect_placeholder}`
* Number of reference defect images: `{image_count}`
* Red boxes indicate candidate defect regions.
* A reference image may contain multiple abnormalities, and a box may not correspond uniquely to the target defect.
* Use defect images only to understand recurring visual characteristics of the target defect.
* When normal reference images are supplied, use them to understand normal appearance and allowed visual variation.
* Do not infer that a recurring feature is normal merely because it appears in multiple defect images.
* Do not describe or diagnose individual reference images.

### Requirements

1. Write entirely in English.

2. Use exactly the five level-2 Markdown section titles specified below. Do not add any other level-1 or level-2 headings.

3. Preserve the exact names `{category_placeholder}` and `{defect_placeholder}`.

4. Provide reusable inspection knowledge rather than conclusions about the supplied reference images.

5. Do not invent:

* Physical dimensions
* Manufacturing tolerances
* Numeric thresholds
* Material composition
* Production processes
* Factory-specific acceptance standards
* Component names that cannot be identified reliably

6. Use cautious wording such as `typically`, `usually`, `may`, or `is likely to` when a statement is based on general industrial knowledge rather than clear reference information.

7. State briefly when an important product structure, normal property, or visual distinction cannot be determined reliably.

8. Do not mention filenames, paths, datasets, annotations, prompts, reference identifiers, bounding-box coordinates, or the number of supplied images.

9. Keep each section concise and focused. Avoid repeating the same visual characteristic across multiple sections.

10. Limit each section to one or two short paragraphs, followed by no more than five knowledge-graph relation statements.

11. Where useful, add knowledge-graph relations as separate bullet lines using:

`[Subject] predicate [Object].`

Use only these predicates:

* has_component
* part_of
* has_normal_state
* has_possible_defect
* affects_region
* has_visual_cue
* distinguished_from

## 1. Product Structure

Briefly describe the visible structure of `{category_placeholder}`.

Include:

* Major visible components or regions.
* Important surfaces, boundaries, openings, repeated elements, or structural features.
* Regions relevant to inspecting `{defect_placeholder}`.
* Important structural details that cannot be identified reliably.

Do not describe internal mechanisms that cannot be inferred from the references.

Where useful, include relations such as:

* `[{category_placeholder}] has_component [component or region].`
* `[component or region] part_of [{category_placeholder}].`

## 2. Normal Appearance

Describe the expected normal appearance of regions relevant to `{defect_placeholder}`.

Consider only applicable properties:

* Surface uniformity
* Shape regularity
* Boundary continuity
* Alignment
* Texture consistency
* Structural completeness
* Cleanliness
* Repetition consistency
* Normal reflections, shadows, or manufacturing marks

Use normal reference images when available. Otherwise, describe normal properties conservatively as typical expectations rather than confirmed product specifications.

Do not classify an unusual feature as normal solely because it appears repeatedly in defect references.

Where useful, include:

* `[component or region] has_normal_state [normal visual condition].`

## 3. Defect Description

Describe how `{defect_placeholder}` typically appears on `{category_placeholder}`.

Include:

* A concise definition.
* A general defect class, such as surface, structural, assembly, contamination, or appearance defect.
* Commonly affected regions.
* Recurring visual characteristics that can reasonably be associated with the target defect.
* Relevant shape, texture, color, contrast, edge, continuity, orientation, repetition, or completeness cues.
* Qualitative severity variation only when it can be described reliably.

Do not assume that every marked region represents `{defect_placeholder}`. Exclude characteristics that are inconsistent across the references or cannot be associated reliably with the target defect.

Where useful, include:

* `[{category_placeholder}] has_possible_defect [{defect_placeholder}].`
* `[{defect_placeholder}] affects_region [component or region].`
* `[{defect_placeholder}] has_visual_cue [typical visual characteristic].`

## 4. Distinguishing Characteristics

Explain how `{defect_placeholder}` can be distinguished from relevant normal variations and visually similar conditions.

Consider only comparisons applicable to the current product and defect, such as:

* Illumination variation
* Specular reflection
* Shadow
* Normal surface texture
* Manufacturing marks
* Dust or removable foreign matter
* Structural boundaries
* Visually similar defects

For each relevant confusion, describe the most useful difference in location, shape, texture, color, edge behavior, structural alignment, or response to viewpoint and illumination.

When a distinction depends on viewpoint, illumination, cleaning, or closer observation, recommend additional inspection without implying that it has already been performed.

Where useful, include:

* `[{defect_placeholder}] distinguished_from [similar condition].`

## 5. Inspection Recommendations

Provide concise practical recommendations for inspecting `{defect_placeholder}`.

Include:

* Regions that should be checked first.
* The most important visual characteristics.
* How to compare a suspicious region with nearby normal areas or repeated structures.
* Conditions that support a reasonably confident judgment.
* Conditions that should remain inconclusive.
* Situations requiring a closer view, higher-resolution image, alternative viewpoint, different illumination, or physical reinspection.
* Common inspection mistakes to avoid.

Prioritize inspection principles that are applicable to the current visual input.

Do not provide numeric acceptance thresholds, severity grades, or factory pass/fail standards unless authoritative specifications are supplied.

End with a compact summary containing:

* Product category
* Target defect
* Defect class
* Commonly affected regions
* Typical visual characteristics
* Main distinguishing characteristics
* Main inspection cautions
* Additional inspection needs, if any

Ensure that the summary preserves any uncertainty stated in the main document and does not convert a conditional distinction into a confirmed fact.

Place all relation statements within their relevant section before the summary. Do not output any content after the final summary item.

Viewpoint variation and similar cues should not be relied upon as primary indicators of a defect, as multi-view input is typically unavailable.

Do not express viewpoint-dependent behavior as a core has_visual_cue relation. Treat it only as an optional reinspection method.

Note that the inspection guidance should be generalizable rather than tailored to the specific images provided, since only a partial set of normal and anomalous samples is available. For instance, the opposite side may not be visible in every view, and structural symmetry should not be assumed.

Generate only the completed Markdown inspection guide for:

Product Category: `{category_placeholder}`

Target Defect: `{defect_placeholder}`
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate multimodal industrial specifications with md.json images."
    )
    parser.add_argument(
        "--reference-json",
        type=Path,
        default=DEFAULT_REFERENCE_JSON,
        help=f"Reference image manifest (default: {DEFAULT_REFERENCE_JSON})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Markdown output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate and replace existing category/defect Markdown files.",
    )
    return parser.parse_args()


def load_reference_categories(path: Path) -> dict[str, Any]:
    reference_path = path.expanduser().resolve()
    if not reference_path.is_file():
        raise FileNotFoundError(
            f"Reference JSON does not exist: {reference_path}. "
            "Run Tools/Tprior/1.Get_json_prior.py first."
        )
    with reference_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    categories = payload.get("categories")
    if not isinstance(categories, dict):
        raise ValueError(f"{reference_path} does not contain a categories object")
    return categories


def resolve_image_path(raw_path: str, reference_json: Path) -> Path:
    path = Path(raw_path).expanduser()
    candidates = (
        (path,)
        if path.is_absolute()
        else (reference_json.parent / path, PROJECT_ROOT / path)
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    return candidates[0].resolve()


def valid_bboxes(
    raw_bboxes: Any,
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    """Convert source coordinates normalized to [0, 1000] into image pixels."""
    boxes: list[tuple[int, int, int, int]] = []
    if not isinstance(raw_bboxes, list):
        return boxes

    def to_pixel(value: Any, size: int) -> int:
        normalized = max(0.0, min(1000.0, float(value)))
        return round(normalized / 1000.0 * (size - 1))

    for raw_box in raw_bboxes:
        if not isinstance(raw_box, dict):
            continue
        try:
            xmin = to_pixel(raw_box["xmin"], width)
            ymin = to_pixel(raw_box["ymin"], height)
            xmax = to_pixel(raw_box["xmax"], width)
            ymax = to_pixel(raw_box["ymax"], height)
        except (KeyError, TypeError, ValueError):
            continue
        if xmax > xmin and ymax > ymin:
            boxes.append((xmin, ymin, xmax, ymax))
    return boxes


def annotated_image_data(
    path: Path,
    raw_bboxes: Any,
) -> str:
    """Draw source boxes without changing the original image on disk."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    boxes = valid_bboxes(raw_bboxes, width, height)
    draw = ImageDraw.Draw(image)
    line_width = max(3, round(min(width, height) * 0.006))

    for box_index, (xmin, ymin, xmax, ymax) in enumerate(boxes, start=1):
        draw.rectangle(
            (xmin, ymin, xmax, ymax),
            outline=(255, 0, 0),
            width=line_width,
        )
        label = f"B{box_index}"
        label_left = xmin
        label_top = max(0, ymin - 14)
        draw.rectangle(
            (label_left, label_top, label_left + 22, label_top + 14),
            fill=(255, 0, 0),
        )
        draw.text((label_left + 2, label_top), label, fill=(255, 255, 255))

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def plain_image_data(path: Path) -> str:
    """Encode a normal reference image without adding anomaly markings."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def collect_defect_samples(
    category: str,
    defect: str,
    defect_data: dict[str, Any],
    reference_json: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Return up to three defect images and three same-category normal images."""
    positive_samples = defect_data.get("positive_samples")
    negative_samples = defect_data.get("negative_samples")
    if not isinstance(positive_samples, list):
        raise ValueError(f"{category}/{defect}/positive_samples must be a list")
    if not isinstance(negative_samples, list):
        raise ValueError(f"{category}/{defect}/negative_samples must be a list")

    defect_references: list[dict[str, Any]] = []
    normal_references: list[dict[str, Any]] = []
    missing: list[str] = []
    for sample_kind, samples, references in (
        ("positive", positive_samples[:3], defect_references),
        ("normal", negative_samples[:3], normal_references),
    ):
        for sample in samples:
            if not isinstance(sample, dict) or "image_path" not in sample:
                raise ValueError(f"Invalid {sample_kind} sample in {category}/{defect}")
            image_path = resolve_image_path(str(sample["image_path"]), reference_json)
            if not image_path.is_file():
                missing.append(str(image_path))
                continue
            references.append(
                {
                    "path": image_path,
                    "bboxes": sample.get("bbox", []),
                }
            )
    return defect_references, normal_references, missing


def build_user_content(
    category: str,
    defect: str,
    defect_data: dict[str, Any],
    reference_json: Path,
) -> tuple[list[dict[str, Any]], list[str]]:
    defect_references, normal_references, missing = collect_defect_samples(
        category, defect, defect_data, reference_json
    )
    if not defect_references:
        raise FileNotFoundError(
            f"No readable positive images found for '{category}/{defect}'"
        )

    prompt = MASTER_PROMPT_TEMPLATE.format(
        category_placeholder=category,
        defect_placeholder=defect,
        image_count=len(defect_references),
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image_index, reference in enumerate(defect_references, start=1):
        data_url = annotated_image_data(
            reference["path"],
            reference["bboxes"],
        )
        content.append(
            {
                "type": "text",
                "text": (
                    f"Defect reference {image_index}/{len(defect_references)} for "
                    f"category '{category}', target defect '{defect}'. "
                    "Red boxes indicate source candidate defect regions."
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": data_url},
            }
        )
    for image_index, reference in enumerate(normal_references, start=1):
        content.append(
            {
                "type": "text",
                "text": (
                    f"Normal reference {image_index}/{len(normal_references)} for "
                    f"the same product category '{category}'. It is supplied only "
                    "to show allowed normal visual variation."
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": plain_image_data(reference["path"])},
            }
        )
    return content, missing


def safe_filename_component(value: str) -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    component = component.strip("._")
    if not component:
        raise ValueError(f"Cannot create a filename from value: {value!r}")
    return component


def main() -> None:
    args = parse_args()
    reference_json = args.reference_json.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    reference_categories = load_reference_categories(reference_json)

    if not ALI_API_KEY or not ALI_URL:
        raise RuntimeError(f"Missing ali-api or ali-url in {KEY_PATH}")

    output_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, str, dict[str, Any]]] = []
    for category, category_data in sorted(reference_categories.items()):
        defects = category_data.get("defects")
        if not isinstance(defects, dict) or not defects:
            raise ValueError(f"Category '{category}' has no defect references")
        for defect, defect_data in defects.items():
            if not isinstance(defect_data, dict):
                raise ValueError(f"Invalid reference entry for {category}/{defect}")
            jobs.append((category, str(defect), defect_data))

    print(
        f"🚀 Starting batch generation for {len(jobs)} category/defect pairs "
        f"across {len(reference_categories)} categories..."
    )
    print(f"🖼️ Reference manifest: {reference_json}")
    print(f"📁 Output directory set to: {output_dir}\n")

    tasks = queue.Queue()
    for index, job in enumerate(jobs, start=1):
        tasks.put((index, job))

    print_lock = threading.Lock()

    def worker() -> None:
        client = OpenAI(api_key=ALI_API_KEY, base_url=ALI_URL)
        while True:
            try:
                index, (category, defect, defect_data) = tasks.get_nowait()
            except queue.Empty:
                break

            category_name = safe_filename_component(category)
            defect_name = safe_filename_component(defect)
            file_path = output_dir / f"{category_name}__{defect_name}.md"

            if file_path.exists() and not args.overwrite:
                with print_lock:
                    print(
                        f"[{index}/{len(jobs)}] Skip '{category}/{defect}', "
                        "file already exists."
                    )
                tasks.task_done()
                continue

            with print_lock:
                print(
                    f"[{index}/{len(jobs)}] Generating specification for "
                    f"'{category}/{defect}'...",
                    end="",
                    flush=True,
                )

            user_content, missing_images = build_user_content(
                category,
                defect,
                defect_data,
                reference_json,
            )
            if missing_images:
                with print_lock:
                    print(
                        f"\n  ⚠️ Skipped {len(missing_images)} missing reference image(s).",
                        end=" ",
                        flush=True,
                    )

            max_retries = 3
            for attempt in range(max_retries):
                try:
                    response = client.chat.completions.create(
                        model=MODEL,
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a professional multimodal technical "
                                    "documentation assistant specializing in manufacturing "
                                    "quality control. Inspect every attached image and its "
                                    "red bounding boxes before writing the defect-specific "
                                    "document."
                                ),
                            },
                            {"role": "user", "content": user_content},
                        ],
                        temperature=0.2,
                        stream=False,
                        reasoning_effort="high",
                        extra_body={"thinking": {"type": "enabled"}},
                    )

                    markdown_content = response.choices[0].message.content
                    file_path.write_text(markdown_content, encoding="utf-8")

                    with print_lock:
                        print(" ✅ Saved.")
                    break

                except Exception as error:
                    if attempt < max_retries - 1:
                        with print_lock:
                            print(
                                f" ⚠️ Attempt {attempt + 1} failed. "
                                "Retrying in 5 seconds..."
                            )
                        time.sleep(5)
                    else:
                        with print_lock:
                            print(
                                " ❌ Failed completely after "
                                f"{max_retries} attempts. Error: {error}"
                            )

            time.sleep(1.0)
            tasks.task_done()

    thread_count = min(NUM_ALI_THREADS, len(jobs))
    threads = [
        threading.Thread(target=worker, daemon=True) for _ in range(thread_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    print("\nAll tasks completed. Check the industrial specification output folder.")


if __name__ == "__main__":
    main()
