from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class RealIADVarietyDataset(Dataset):
    def __init__(self, root, image_transform, mask_transform):
        self.root = Path(root).expanduser().resolve()
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.json_dir = self.root / "json"
        self.image_root = self.root / "pic"
        missing = [
            str(path) for path in (self.json_dir, self.image_root) if not path.is_dir()
        ]
        if missing:
            raise FileNotFoundError(
                "Real-IAD-Variety directory is incomplete; missing: "
                + ", ".join(missing)
            )

        json_files = sorted(self.json_dir.glob("*.json"))
        if not json_files:
            raise RuntimeError(f"No category JSON files found in {self.json_dir}")

        self.samples = []
        skipped_unmasked_anomalies = 0
        for json_path in json_files:
            metadata = json.loads(json_path.read_text(encoding="utf-8"))
            for source_split in ("train", "test"):
                for record in metadata.get(source_split, []):
                    anomaly = int(record["anomaly_class"].upper() != "OK")
                    mask_relative = record.get("mask_path")
                    if anomaly and not mask_relative:
                        skipped_unmasked_anomalies += 1
                        continue
                    category = record["category"]
                    category_root = self.image_root / category
                    self.samples.append(
                        {
                            "category": category,
                            "anomaly_class": record["anomaly_class"],
                            "anomaly": anomaly,
                            "source_split": source_split,
                            "image_path": str(category_root / record["image_path"]),
                            "mask_path": (
                                str(category_root / mask_relative)
                                if mask_relative
                                else None
                            ),
                        }
                    )

        normal_count = sum(1 for sample in self.samples if not sample["anomaly"])
        anomaly_count = len(self.samples) - normal_count
        if not normal_count or not anomaly_count:
            raise RuntimeError(
                "Real-IAD-Variety must contain both normal and masked anomaly samples"
            )
        print(
            "Real-IAD-Variety samples: "
            f"normal={normal_count} anomaly={anomaly_count} "
            f"skipped_unmasked_anomaly={skipped_unmasked_anomalies}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path = Path(sample["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Real-IAD-Variety image not found: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            original_size = image.size
            image_tensor = self.image_transform(image)

        if sample["anomaly"]:
            mask_path = Path(sample["mask_path"])
            if not mask_path.is_file():
                raise FileNotFoundError(f"Real-IAD-Variety mask not found: {mask_path}")
            with Image.open(mask_path) as source:
                mask_tensor = self.mask_transform(source.convert("L"))
        else:
            mask = Image.fromarray(
                np.zeros((original_size[1], original_size[0]), dtype=np.uint8),
                mode="L",
            )
            mask_tensor = self.mask_transform(mask)

        mask_tensor = (mask_tensor > 0).to(mask_tensor.dtype)
        return {
            "img": image_tensor,
            "img_mask": mask_tensor,
        }
