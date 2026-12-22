import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

JSON_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "industrial_jsons",
)

TRAIN_DS = ["Real-IAD"]
ZEROSHOT_DS = ["MPDD", "MVTec-AD", "VisA", "KolektorSDD"]

MERGE_MAP = {
    "bracket_black": "bracket",
    "bracket_brown": "bracket",
    "bracket_white": "bracket",
    "pcb": "pcb",
    "pcb1": "pcb",
    "pcb2": "pcb",
    "pcb3": "pcb",
    "pcb4": "pcb",
    "macaroni1": "macaroni",
    "macaroni2": "macaroni",
    "transistor": "transistor",
    "transistor1": "transistor",
    "capsule": "capsule",
    "capsules": "capsule",
}

RANDOM_SEED = 42
VAL_RATIO = 0.15
TRAIN_CAP_PER_LABEL = 80
VAL_CAP_PER_LABEL = 15

random.seed(RANDOM_SEED)


def _dedup(records: list[dict]) -> list[dict]:
    seen: set[str] = set()
    output: list[dict] = []
    for record in records:
        image_path = record["image_path"]
        if image_path not in seen:
            seen.add(image_path)
            output.append(record)
    return output


def _validate_record(record: dict, dataset_name: str) -> bool:
    required = {"image_path", "dataset", "category", "label", "bbox", "group_id"}
    missing = required - record.keys()
    if missing:
        print(
            f"[WARN] skip invalid record from {dataset_name}; missing={sorted(missing)}",
            file=sys.stderr,
        )
        return False

    if record["label"] not in (0, 1):
        print(
            f"[WARN] skip record with invalid label: {record['image_path']}",
            file=sys.stderr,
        )
        return False

    if record["label"] == 1 and not record["bbox"]:
        print(
            f"[WARN] skip defect without bbox: {record['image_path']}", file=sys.stderr
        )
        return False

    return True


def _sample_records(records: list[dict], limit: int) -> list[dict]:
    records = list(records)
    random.shuffle(records)
    return records[:limit]


def _round_robin_defect_sample(
    train_defect: list[dict],
    balanced_count: int,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    if not train_defect or balanced_count <= 0:
        return []

    type_global_count: dict[str, int] = defaultdict(int)
    for record in train_defect:
        for dt in record.get("defect_type", []):
            type_global_count[dt] += 1

    pool: dict[str, list[dict]] = defaultdict(list)
    for record in train_defect:
        defect_types = record.get("defect_type", [])
        if not defect_types:
            pool["_unknown"].append(record)
        else:
            rarest = min(defect_types, key=lambda dt: type_global_count.get(dt, 0))
            pool[rarest].append(record)

    rng = random.Random(seed)
    for key in pool:
        rng.shuffle(pool[key])

    pool_keys = sorted(pool.keys(), key=lambda k: len(pool[k]), reverse=True)
    iterators = {k: iter(pool[k]) for k in pool_keys}
    result: list[dict] = []
    active_keys = list(pool_keys)

    while len(result) < balanced_count and active_keys:
        next_active: list[str] = []
        for key in active_keys:
            try:
                result.append(next(iterators[key]))
            except StopIteration:
                continue
            next_active.append(key)
            if len(result) >= balanced_count:
                break
        active_keys = next_active

    return result


def load_json(name: str) -> list[dict]:
    path = os.path.join(JSON_DIR, f"{name}.json")
    if not os.path.isfile(path):
        print(f"[WARN] {path} not found", file=sys.stderr)
        return []

    try:
        with open(path, encoding="utf-8") as file:
            records = json.load(file)
    except (json.JSONDecodeError, OSError) as error:
        print(f"[ERROR] failed to load {path}: {error}", file=sys.stderr)
        return []

    valid = [record for record in records if _validate_record(record, name)]
    return _dedup(valid)


def save_json(records: list[dict], name: str) -> str:
    os.makedirs(JSON_DIR, exist_ok=True)
    path = os.path.join(JSON_DIR, name)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def _split_group_ids(group_ids: list[str]) -> tuple[set[str], set[str]]:
    unique_group_ids = sorted(set(group_ids))
    if len(unique_group_ids) < 2:
        return set(unique_group_ids), set()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VAL_RATIO,
        random_state=RANDOM_SEED,
    )
    train_indices, val_indices = next(
        splitter.split(
            np.arange(len(unique_group_ids)), groups=np.array(unique_group_ids)
        )
    )
    train_groups = {unique_group_ids[index] for index in train_indices}
    val_groups = {unique_group_ids[index] for index in val_indices}
    return train_groups, val_groups


def _print_pool_stats(pool_name: str, records: list[dict]) -> None:
    category_normal: dict[str, int] = defaultdict(int)
    category_defect: dict[str, int] = defaultdict(int)

    for record in records:
        category = record["category"]
        if record["label"] == 0:
            category_normal[category] += 1
        else:
            category_defect[category] += 1

    categories = sorted(set(category_normal) | set(category_defect))
    print(f"\n  [{pool_name}] total={len(records)}, categories={len(categories)}")
    for category in categories:
        print(
            f"    {category}: good={category_normal.get(category, 0)}, "
            f"defect={category_defect.get(category, 0)}"
        )


def main() -> None:
    all_records: list[dict] = []
    for dataset in TRAIN_DS + ZEROSHOT_DS:
        records = load_json(dataset)
        print(f"  {dataset}: {len(records)}")
        all_records.extend(records)

    for record in all_records:
        record["category"] = MERGE_MAP.get(record["category"], record["category"])

    zeroshot = [record for record in all_records if record["dataset"] in ZEROSHOT_DS]

    zeroshot_categories = {record["category"] for record in zeroshot}
    train_candidates = [
        record
        for record in all_records
        if record["dataset"] in TRAIN_DS
        and record["category"] not in zeroshot_categories
    ]
    excluded = [
        record
        for record in all_records
        if record["dataset"] in TRAIN_DS and record["category"] in zeroshot_categories
    ]

    if excluded:
        excluded_categories = sorted({record["category"] for record in excluded})
        print(
            f"  [LEAK] excluded {len(excluded)} training entries because their "
            f"categories also occur in zero-shot data: {excluded_categories}"
        )

    by_category: dict[str, list[dict]] = defaultdict(list)
    for record in train_candidates:
        by_category[record["category"]].append(record)

    train_seed_balanced: list[dict] = []
    val_pool: list[dict] = []

    for category, entries in sorted(by_category.items()):
        group_ids = [record["group_id"] for record in entries]
        train_groups, val_groups = _split_group_ids(group_ids)

        category_train_natural = [
            record for record in entries if record["group_id"] in train_groups
        ]
        category_val_natural = [
            record for record in entries if record["group_id"] in val_groups
        ]

        train_normal = [
            record for record in category_train_natural if record["label"] == 0
        ]
        train_defect = [
            record for record in category_train_natural if record["label"] == 1
        ]
        val_normal = [record for record in category_val_natural if record["label"] == 0]
        val_defect = [record for record in category_val_natural if record["label"] == 1]

        if not train_normal or not train_defect:
            print(
                f"[WARN] {category}: training side lacks normal or defect samples; "
                "skip this category from training outputs."
            )
            continue

        balanced_count = min(
            TRAIN_CAP_PER_LABEL,
            len(train_normal),
            len(train_defect),
        )
        train_seed_balanced.extend(_sample_records(train_normal, balanced_count))
        train_seed_balanced.extend(
            _round_robin_defect_sample(train_defect, balanced_count)
        )

        if val_normal and val_defect:
            val_count = min(VAL_CAP_PER_LABEL, len(val_normal), len(val_defect))
            val_pool.extend(_sample_records(val_normal, val_count))
            val_pool.extend(_sample_records(val_defect, val_count))
        else:
            print(
                f"[WARN] {category}: validation side lacks normal or defect samples; "
                "no validation records emitted for this category."
            )

        natural_normal = sum(1 for r in category_train_natural if r["label"] == 0)
        natural_defect = sum(1 for r in category_train_natural if r["label"] == 1)
        print(
            f"  {category}: groups={len(set(group_ids))} "
            f"train_groups={len(train_groups)} val_groups={len(val_groups)} | "
            f"natural_train good={natural_normal} defect={natural_defect} | "
            f"balanced_train good={balanced_count} defect={balanced_count} | "
            f"val good={min(VAL_CAP_PER_LABEL, len(val_normal), len(val_defect)) if val_normal and val_defect else 0} "
            f"defect={min(VAL_CAP_PER_LABEL, len(val_normal), len(val_defect)) if val_normal and val_defect else 0}"
        )

    random.shuffle(train_seed_balanced)
    random.shuffle(val_pool)
    random.shuffle(zeroshot)

    output_paths = {
        "train_seed_balanced": save_json(
            train_seed_balanced,
            "train_pool.json",
        ),
        "val_pool": save_json(val_pool, "val_pool.json"),
        "zeroshot_test_pool": save_json(
            zeroshot,
            "test_pool.json",
        ),
    }

    print("\nOutput files:")
    for name, path in output_paths.items():
        print(f"  {name}: {path}")

    print(f"\n{'=' * 72}")
    print("Per-pool, per-category normal/defect counts")
    print(f"{'=' * 72}")
    _print_pool_stats("train_seed_balanced", train_seed_balanced)
    _print_pool_stats("val_pool", val_pool)
    _print_pool_stats("zeroshot_test_pool", zeroshot)

    train_group_keys = {
        (record["dataset"], record["category"], record["group_id"])
        for record in train_seed_balanced
    }
    val_group_keys = {
        (record["dataset"], record["category"], record["group_id"])
        for record in val_pool
    }
    overlap = train_group_keys & val_group_keys
    if overlap:
        raise RuntimeError(
            f"group leakage detected between train and validation: {len(overlap)} groups"
        )
    print("\n[OK] no group_id overlap between train_seed_balanced and val_pool.")


if __name__ == "__main__":
    main()
