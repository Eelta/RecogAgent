#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
INDUSTRIAL_JSON_DIR = PROJECT_ROOT / "industrial_jsons"
DEFAULT_INPUTS = (
    INDUSTRIAL_JSON_DIR / "train_pool.json",
    INDUSTRIAL_JSON_DIR / "test_pool.json",
    INDUSTRIAL_JSON_DIR / "val_pool.json",
)
DEFAULT_OUTPUT = INDUSTRIAL_JSON_DIR / "md.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Randomly sample positive and normal negative examples for every "
            "category/defect pair in the industrial JSON pools."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSON path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=3,
        help="Requested positive and negative sample count (default: 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for reproducible sampling (default: 42)",
    )
    return parser.parse_args()


def load_pools(paths: tuple[Path, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_image_paths: set[str] = set()

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Input pool does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            pool = json.load(file)
        if not isinstance(pool, list):
            raise ValueError(f"Expected a JSON list in {path}")

        for index, raw_record in enumerate(pool):
            if not isinstance(raw_record, dict):
                raise ValueError(f"{path}[{index}] is not a JSON object")

            required = ("image_path", "dataset", "category", "defect_type", "bbox")
            missing = [key for key in required if key not in raw_record]
            if missing:
                raise ValueError(f"{path}[{index}] is missing fields: {missing}")
            if not isinstance(raw_record["defect_type"], list):
                raise ValueError(f"{path}[{index}].defect_type must be a list")
            if not isinstance(raw_record["bbox"], list):
                raise ValueError(f"{path}[{index}].bbox must be a list")

            image_path = str(raw_record["image_path"])
            if image_path in seen_image_paths:
                continue
            seen_image_paths.add(image_path)

            record = dict(raw_record)
            record["source_pool"] = path.name
            records.append(record)

    return records


def sample_view(record: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields needed to locate and interpret a sampled image."""
    return {
        "image_path": record["image_path"],
        "dataset": record["dataset"],
        "source_pool": record["source_pool"],
        "label": record.get("label", 1 if record["defect_type"] else 0),
        "defect_type": record["defect_type"],
        "bbox": record["bbox"],
        "group_id": record.get("group_id"),
    }


def choose(
    candidates: list[dict[str, Any]],
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample without replacement and return every item if fewer are available."""
    selected = rng.sample(candidates, k=min(count, len(candidates)))
    return [sample_view(record) for record in selected]


def build_output(
    records: list[dict[str, Any]],
    samples_per_class: int,
    seed: int,
    input_paths: tuple[Path, ...],
) -> dict[str, Any]:
    if samples_per_class <= 0:
        raise ValueError("--samples-per-class must be greater than zero")

    rng = random.Random(seed)
    records_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_category[str(record["category"])].append(record)

    categories: dict[str, Any] = {}
    shortages: list[dict[str, Any]] = []
    defect_pair_count = 0

    for category in sorted(records_by_category):
        category_records = records_by_category[category]
        defect_types = sorted(
            {
                str(defect)
                for record in category_records
                for defect in record["defect_type"]
            }
        )
        normal_candidates = [
            record for record in category_records if not record["defect_type"]
        ]

        defects: dict[str, Any] = {}
        for defect in defect_types:
            positive_candidates = [
                record for record in category_records if defect in record["defect_type"]
            ]
            positive_samples = choose(positive_candidates, samples_per_class, rng)
            negative_samples = choose(normal_candidates, samples_per_class, rng)

            defects[defect] = {
                "positive_samples": positive_samples,
                "negative_samples": negative_samples,
            }
            defect_pair_count += 1

            if len(positive_samples) < samples_per_class:
                shortages.append(
                    {
                        "category": category,
                        "defect_type": defect,
                        "sample_kind": "positive",
                        "requested": samples_per_class,
                        "available": len(positive_candidates),
                    }
                )
            if len(negative_samples) < samples_per_class:
                shortages.append(
                    {
                        "category": category,
                        "defect_type": defect,
                        "sample_kind": "negative",
                        "requested": samples_per_class,
                        "available": len(normal_candidates),
                    }
                )

        categories[category] = {
            "defect_types": defect_types,
            "defects": defects,
        }

    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_seed": seed,
            "samples_per_class_requested": samples_per_class,
            "sampling": "without_replacement",
            "negative_sample_definition": (
                "A normal sample from the same category with an empty defect_type list."
            ),
            "bbox_note": (
                "defect_type and bbox are preserved from the source record. "
                "bbox coordinates use the source-normalized [0, 1000] coordinate "
                "system and must be scaled to the actual image width and height. "
                "For multi-defect images, the source data does not map individual "
                "boxes to individual defect types."
            ),
            "source_files": [str(path) for path in input_paths],
            "source_record_count": len(records),
            "category_count": len(categories),
            "category_defect_pair_count": defect_pair_count,
            "shortages": shortages,
        },
        "categories": categories,
    }


def main() -> None:
    args = parse_args()
    records = load_pools(DEFAULT_INPUTS)
    output = build_output(
        records=records,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        input_paths=DEFAULT_INPUTS,
    )

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
        file.write("\n")

    metadata = output["metadata"]
    print(f"Wrote: {output_path}")
    print(
        f"Categories: {metadata['category_count']}; "
        f"category/defect pairs: {metadata['category_defect_pair_count']}; "
        f"shortages: {len(metadata['shortages'])}"
    )


if __name__ == "__main__":
    main()
