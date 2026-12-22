import csv
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import List

import cv2
import numpy as np


@contextmanager
def suppress_c_warning():
    null_fd = os.open(os.devnull, os.O_RDWR)
    saved_stderr_fd = os.dup(2)
    os.dup2(null_fd, 2)
    try:
        yield
    finally:
        os.dup2(saved_stderr_fd, 2)
        os.close(null_fd)
        os.close(saved_stderr_fd)


DEFAULT_ROOT = os.environ.get("RECOG_DATA_ROOT", str(Path(__file__).resolve().parents[1] / "datasets"))
DEFAULT_OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "industrial_jsons",
)
DATASETS = ["KolektorSDD", "MPDD", "MVTec-AD", "Real-IAD", "VisA"]
JSON_DIR = DEFAULT_OUT
BBOX_SCALE = 1000


def _read_mask_grayscale(path: str):
    with suppress_c_warning():
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"[WARN] failed to read mask: {path}", file=sys.stderr)
    return image


def extract_normalized_bbox(mask_path: str, min_area: int = 0) -> list[dict[str, int]]:
    image = _read_mask_grayscale(mask_path)
    if image is None:
        return []

    orig_h, orig_w = image.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        print(f"[WARN] invalid mask size: {mask_path}", file=sys.stderr)
        return []

    mask = (image > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    results: list[dict[str, int]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        ymin = int(round((y / orig_h) * BBOX_SCALE))
        xmin = int(round((x / orig_w) * BBOX_SCALE))
        ymax = int(round(((y + height) / orig_h) * BBOX_SCALE))
        xmax = int(round(((x + width) / orig_w) * BBOX_SCALE))

        results.append(
            {
                "ymin": max(0, min(BBOX_SCALE, ymin)),
                "xmin": max(0, min(BBOX_SCALE, xmin)),
                "ymax": max(0, min(BBOX_SCALE, ymax)),
                "xmax": max(0, min(BBOX_SCALE, xmax)),
            }
        )

    return results


def _is_image(fname: str) -> bool:
    return fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))


def _make_record(
    *,
    image_path: str,
    dataset: str,
    category: str,
    label: int,
    defect_type: list[str],
    bbox: list[dict[str, int]],
    group_id: str,
) -> dict:
    return {
        "image_path": image_path,
        "dataset": dataset,
        "category": category,
        "label": label,
        "defect_type": defect_type,
        "bbox": bbox,
        "group_id": group_id,
    }


def _write_json(records: list, dataset: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{dataset}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def _stats(records: list, out_path: str) -> None:
    total = len(records)
    normal = sum(1 for record in records if record["label"] == 0)
    defect = sum(1 for record in records if record["label"] == 1)
    with_bbox = sum(1 for record in records if record["bbox"])
    print(f"-> {out_path}")
    print(
        f"   total: {total}  |  normal: {normal}  |  "
        f"defect: {defect}  |  with bbox: {with_bbox}"
    )


def _process_kolektor(root: str) -> list:
    base = os.path.join(root, "KolektorSDD")
    if not os.path.isdir(base):
        print(f"[ERROR] dataset directory not found: {base}", file=sys.stderr)
        return []

    records: list = []
    skipped_defects_without_bbox = 0

    for sub in sorted(
        directory
        for directory in os.listdir(base)
        if directory.startswith("kos") and os.path.isdir(os.path.join(base, directory))
    ):
        sub_path = os.path.join(base, sub)
        for jpg in sorted(
            filename
            for filename in os.listdir(sub_path)
            if filename.lower().endswith(".jpg")
        ):
            stem = os.path.splitext(jpg)[0]
            mask_path = os.path.join(sub_path, f"{stem}_label.bmp")
            if not os.path.isfile(mask_path):
                print(
                    f"[WARN] mask not found, skipping image: {mask_path}",
                    file=sys.stderr,
                )
                continue

            bboxes = extract_normalized_bbox(mask_path)
            image_path = os.path.join(sub_path, jpg).replace("\\", "/")
            group_id = sub

            if bboxes:
                records.append(
                    _make_record(
                        image_path=image_path,
                        dataset="KolektorSDD",
                        category="commutator",
                        label=1,
                        defect_type=["surface_defects"],
                        bbox=bboxes,
                        group_id=group_id,
                    )
                )
            else:
                records.append(
                    _make_record(
                        image_path=image_path,
                        dataset="KolektorSDD",
                        category="commutator",
                        label=0,
                        defect_type=[],
                        bbox=[],
                        group_id=group_id,
                    )
                )

    if skipped_defects_without_bbox:
        print(
            f"[WARN] KolektorSDD skipped defects without bbox: {skipped_defects_without_bbox}"
        )
    return records


def _process_mpdd(root: str) -> list:
    base = Path(root) / "MPDD"
    if not base.is_dir():
        print(f"[ERROR] dataset directory not found: {base}", file=sys.stderr)
        return []

    def _categories() -> List[Path]:
        categories: List[Path] = []
        for directory in sorted(base.iterdir()):
            if (
                not directory.is_dir()
                or directory.name.startswith(".")
                or directory.name == "Utils"
            ):
                continue
            if (directory / "train").is_dir() or (directory / "test").is_dir():
                categories.append(directory)
        return categories

    def _image_id(stem: str) -> str:
        return stem[:-5] if stem.endswith("_mask") else stem

    entries: list = []
    skipped_defects_without_bbox = 0

    for category_dir in _categories():
        for source_split in ("train", "test"):
            good_dir = category_dir / source_split / "good"
            if not good_dir.is_dir():
                continue
            for image_path in sorted(good_dir.iterdir()):
                if not _is_image(image_path.name):
                    continue
                resolved = str(image_path.resolve())
                entries.append(
                    _make_record(
                        image_path=resolved,
                        dataset="MPDD",
                        category=category_dir.name,
                        label=0,
                        defect_type=[],
                        bbox=[],
                        group_id=resolved,
                    )
                )

        test_dir = category_dir / "test"
        ground_truth_dir = category_dir / "ground_truth"
        if not test_dir.is_dir():
            continue

        for defect_dir in sorted(test_dir.iterdir()):
            if not defect_dir.is_dir() or defect_dir.name == "good":
                continue

            mask_dir = ground_truth_dir / defect_dir.name
            for image_path in sorted(defect_dir.iterdir()):
                if not _is_image(image_path.name):
                    continue

                mask_path = mask_dir / f"{_image_id(image_path.stem)}_mask.png"
                bboxes = (
                    extract_normalized_bbox(str(mask_path))
                    if mask_path.is_file()
                    else []
                )
                if not bboxes:
                    skipped_defects_without_bbox += 1
                    continue

                resolved = str(image_path.resolve())
                entries.append(
                    _make_record(
                        image_path=resolved,
                        dataset="MPDD",
                        category=category_dir.name,
                        label=1,
                        defect_type=[defect_dir.name],
                        bbox=bboxes,
                        group_id=resolved,
                    )
                )

    if skipped_defects_without_bbox:
        print(
            f"[WARN] MPDD skipped defects without bbox: {skipped_defects_without_bbox}"
        )
    return entries


_EXCLUDE = {"license.txt", "readme.txt"}


def _process_mvtec(root: str) -> list:
    base = Path(root) / "MVTec-AD"
    if not base.is_dir():
        print(f"[ERROR] dataset directory not found: {base}", file=sys.stderr)
        return []

    def _to_wsl(path: str) -> str:
        if len(path) >= 2 and path[1] == ":":
            return "/mnt/" + path[0].lower() + path[2:].replace("\\", "/")
        return path.replace("\\", "/")

    categories = sorted(
        directory.name
        for directory in base.iterdir()
        if directory.is_dir() and directory.name not in _EXCLUDE
    )

    records: list = []
    skipped_defects_without_bbox = 0

    for category in categories:
        category_dir = base / category
        test_dir = category_dir / "test"
        ground_truth_dir = category_dir / "ground_truth"
        if not test_dir.is_dir():
            continue

        for defect_dir in sorted(test_dir.iterdir()):
            if not defect_dir.is_dir():
                continue

            defect_name = defect_dir.name
            is_good = defect_name == "good"
            for image_path in sorted(defect_dir.iterdir()):
                if not _is_image(image_path.name):
                    continue

                resolved = _to_wsl(str(image_path.resolve()))
                if is_good:
                    records.append(
                        _make_record(
                            image_path=resolved,
                            dataset="MVTec-AD",
                            category=category,
                            label=0,
                            defect_type=[],
                            bbox=[],
                            group_id=resolved,
                        )
                    )
                    continue

                mask_path = (
                    ground_truth_dir
                    / defect_name
                    / f"{image_path.stem}_mask{image_path.suffix}"
                )
                bboxes = (
                    extract_normalized_bbox(str(mask_path))
                    if mask_path.is_file()
                    else []
                )
                if not bboxes:
                    skipped_defects_without_bbox += 1
                    continue

                records.append(
                    _make_record(
                        image_path=resolved,
                        dataset="MVTec-AD",
                        category=category,
                        label=1,
                        defect_type=[defect_name],
                        bbox=bboxes,
                        group_id=resolved,
                    )
                )

    if skipped_defects_without_bbox:
        print(
            f"[WARN] MVTec-AD skipped defects without bbox: {skipped_defects_without_bbox}"
        )
    return records


_DEFECT_MAP = {
    "AK": "pit",
    "BX": "deformation",
    "CH": "abrasion",
    "HS": "scratch",
    "PS": "damage",
    "QS": "missing parts",
    "YW": "foreign objects",
    "ZW": "contamination",
}


def _process_realiad(root: str) -> list:
    base = os.path.join(root, "Real-IAD")
    json_dir = os.path.join(base, "realiad_jsons", "realiad_jsons")
    image_base = os.path.join(base, "realiad_1024")

    if not os.path.isdir(json_dir):
        print(f"[ERROR] annotation directory not found: {json_dir}", file=sys.stderr)
        return []

    json_files = sorted(
        filename for filename in os.listdir(json_dir) if filename.endswith(".json")
    )
    if not json_files:
        print(f"[ERROR] no JSON files found in {json_dir}", file=sys.stderr)
        return []

    all_entries: list = []
    skipped_defects_without_bbox = 0

    for filename in json_files:
        category = filename[:-5]
        with open(os.path.join(json_dir, filename), encoding="utf-8") as file:
            data = json.load(file)

        prefix = data.get("meta", {}).get("prefix", "")
        for entry in data.get("train", []) + data.get("test", []):
            relative_image = prefix + entry["image_path"]
            absolute_image = os.path.join(image_base, relative_image).replace("\\", "/")

            anomaly = entry.get("anomaly_class", "OK")
            is_defect = anomaly != "OK"

            group_match = re.search(r"S\d+", entry["image_path"])
            group_id = group_match.group() if group_match else absolute_image

            if not is_defect:
                all_entries.append(
                    _make_record(
                        image_path=absolute_image,
                        dataset="Real-IAD",
                        category=category,
                        label=0,
                        defect_type=[],
                        bbox=[],
                        group_id=group_id,
                    )
                )
                continue

            mask_relative = entry.get("mask_path")
            bboxes = []
            if mask_relative:
                mask_path = os.path.join(image_base, prefix + mask_relative)
                bboxes = extract_normalized_bbox(mask_path)

            if not bboxes:
                skipped_defects_without_bbox += 1
                continue

            defect_name = _DEFECT_MAP.get(anomaly, anomaly)
            all_entries.append(
                _make_record(
                    image_path=absolute_image,
                    dataset="Real-IAD",
                    category=category,
                    label=1,
                    defect_type=[defect_name] if defect_name is not None else [],
                    bbox=bboxes,
                    group_id=group_id,
                )
            )

    if skipped_defects_without_bbox:
        print(
            f"[WARN] Real-IAD skipped defects without bbox: {skipped_defects_without_bbox}"
        )
    return all_entries


_VISA_CATEGORIES = [
    "candle",
    "capsules",
    "cashew",
    "chewinggum",
    "fryum",
    "macaroni1",
    "macaroni2",
    "pcb1",
    "pcb2",
    "pcb3",
    "pcb4",
    "pipe_fryum",
]


def _process_visa(root: str) -> list:
    base = os.path.join(root, "VisA")
    if not os.path.isdir(base):
        print(f"[ERROR] dataset directory not found: {base}", file=sys.stderr)
        return []

    records: list = []
    skipped_defects_without_bbox = 0

    for category in _VISA_CATEGORIES:
        csv_path = os.path.join(base, category, "image_anno.csv")
        if not os.path.isfile(csv_path):
            print(f"[WARN] {csv_path} not found, skipping.")
            continue

        with open(csv_path, encoding="utf-8") as file:
            reader = csv.reader(file)
            header = next(reader, None)
            if header is None:
                continue

            for row in reader:
                if len(row) < 2:
                    continue

                image_relative = row[0].replace("\\", "/")
                label_raw = row[1].strip()
                mask_relative = (
                    row[2].replace("\\", "/") if len(row) >= 3 and row[2] else ""
                )
                image_absolute = os.path.join(base, image_relative)

                if label_raw == "normal":
                    records.append(
                        _make_record(
                            image_path=image_absolute,
                            dataset="VisA",
                            category=category,
                            label=0,
                            defect_type=[],
                            bbox=[],
                            group_id=image_absolute,
                        )
                    )
                    continue

                bboxes = (
                    extract_normalized_bbox(os.path.join(base, mask_relative))
                    if mask_relative
                    else []
                )
                if not bboxes:
                    skipped_defects_without_bbox += 1
                    continue

                defect_types = [
                    item.strip() for item in label_raw.split(",") if item.strip()
                ]
                records.append(
                    _make_record(
                        image_path=image_absolute,
                        dataset="VisA",
                        category=category,
                        label=1,
                        defect_type=defect_types,
                        bbox=bboxes,
                        group_id=image_absolute,
                    )
                )

    if skipped_defects_without_bbox:
        print(
            f"[WARN] VisA skipped defects without bbox: {skipped_defects_without_bbox}"
        )
    return records


_PROCESSORS = {
    "KolektorSDD": _process_kolektor,
    "MPDD": _process_mpdd,
    "MVTec-AD": _process_mvtec,
    "Real-IAD": _process_realiad,
    "VisA": _process_visa,
}


def audit_jsons() -> None:
    categories: dict[str, set[str]] = {}
    total_records = 0
    total_duplicates = 0
    total_invalid = 0

    for dataset in DATASETS:
        path = os.path.join(JSON_DIR, f"{dataset}.json")
        if not os.path.isfile(path):
            print(f"[WARN] {path} not found, skipping.")
            continue

        try:
            with open(path, encoding="utf-8") as file:
                records = json.load(file)
        except (json.JSONDecodeError, OSError) as error:
            print(f"[ERROR] {path}: {error}", file=sys.stderr)
            continue

        total_records += len(records)
        seen_paths: set[str] = set()
        duplicate_count = 0
        invalid_count = 0

        for record in records:
            image_path = record.get("image_path")
            if not image_path:
                invalid_count += 1
                continue
            if image_path in seen_paths:
                duplicate_count += 1
            else:
                seen_paths.add(image_path)

            dataset_name = record.get("dataset", dataset)
            category = record.get("category")
            if category:
                categories.setdefault(dataset_name, set()).add(category)

            label = record.get("label")
            bbox = record.get("bbox")
            if label not in (0, 1) or not isinstance(bbox, list):
                invalid_count += 1
            elif label == 1 and not bbox:
                invalid_count += 1

        total_duplicates += duplicate_count
        total_invalid += invalid_count
        print(
            f"{dataset}: {len(records)} entries, "
            f"duplicate paths={duplicate_count}, invalid records={invalid_count}"
        )

    print(f"\nTotal records: {total_records}")
    print(f"Total duplicate paths: {total_duplicates}")
    print(f"Total invalid records: {total_invalid}")
    print("\nAll categories by dataset:")

    all_categories: set[str] = set()
    for dataset in DATASETS:
        if dataset not in categories:
            continue
        dataset_categories = sorted(categories[dataset])
        print(f"  {dataset}: {dataset_categories}")
        all_categories.update(dataset_categories)

    print(f"\nUnique categories across all datasets ({len(all_categories)}):")
    for category in sorted(all_categories):
        print(f"  {category}")

    print(f"\n{'=' * 72}")
    print("Per-dataset defect_type distribution")
    print(f"{'=' * 72}")
    for dataset in DATASETS:
        path = os.path.join(JSON_DIR, f"{dataset}.json")
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as file:
                records = json.load(file)
        except (json.JSONDecodeError, OSError):
            continue

        type_counts: dict[str, int] = {}
        for record in records:
            if record.get("label") != 1:
                continue
            for dt in record.get("defect_type", []):
                type_counts[dt] = type_counts.get(dt, 0) + 1

        if type_counts:
            print(
                f"\n  {dataset}: {len(records)} total, defect={sum(1 for r in records if r.get('label') == 1)}"
            )
            for dt, count in sorted(type_counts.items(), key=lambda x: -x[1]):
                print(f"    {dt}: {count}")
        else:
            print(f"\n  {dataset}: {len(records)} total, no defect records")


def main() -> None:
    for name, processor in _PROCESSORS.items():
        print(f"Processing {name}  (root={DEFAULT_ROOT})")
        records = processor(DEFAULT_ROOT)
        out_path = _write_json(records, name, DEFAULT_OUT)
        _stats(records, out_path)


if __name__ == "__main__":
    main()
    audit_jsons()
