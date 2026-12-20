"""Read local CSV manifests without importing the Hugging Face stack."""

import csv
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

from .labels import storage_name
from .transforms import build_transforms


class ClockDataset(Dataset):
    """Each sample is (normalized RGB tensor, hour class, minute class)."""

    def __init__(self, labels, image_dir=None, *, train=False, size=224, strong=False, dial_crop=False):
        labels = Path(labels)
        if image_dir is None:
            split = "test" if labels.name == "labels_official_test.csv" else "train"
            image_dir = labels.parent / "images" / split
        self.image_dir = Path(image_dir)
        self.transform = build_transforms(train=train, size=size, strong=strong, dial_crop=dial_crop)
        self.samples = []
        seen = set()
        with labels.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames != ["image_id", "hour", "minute"]:
                raise ValueError(f"{labels}: unexpected header {rows.fieldnames}")
            for row in rows:
                name = row["image_id"]
                h, m = int(row["hour"]), int(row["minute"])
                key = storage_name(name).casefold()
                if (key in seen
                        or not 1 <= h <= 12 or not 0 <= m < 60):
                    raise ValueError(f"{labels}:{rows.line_num} invalid or duplicate row {row}")
                seen.add(key)
                self.samples.append((name, h % 12, m))
        if not self.samples:
            raise ValueError(f"{labels}: empty manifest")
        # Each sample is read once per epoch, possibly by different workers.
        self.boxes = (torch.zeros((len(self.samples), 4), dtype=torch.int32).share_memory_()
                      if dial_crop else None)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, h, m = self.samples[index]
        path = self.image_dir / storage_name(name)
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        if self.boxes is not None:
            rgb._dial_box = self.boxes[index]
        return self.transform(rgb), h, m
