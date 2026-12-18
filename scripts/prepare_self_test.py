"""Create a reproducible 300-image rehearsal from the held-out portion of official test."""

import csv
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.labels import storage_name


def held_out_ids():
    with (ROOT / "data/processed/labels_official_test.csv").open(encoding="utf-8", newline="") as f:
        names = sorted(row["image_id"] for row in csv.DictReader(f))
    if len(set(names)) != 5247 or len(names) != 5247:
        raise ValueError("Official test manifest does not match the prepared dataset")
    return random.Random(42).sample(names, 525)


if __name__ == "__main__":
    folder = ROOT / "self_test"
    folder.mkdir(exist_ok=True)
    for name in held_out_ids()[:300]:
        local = storage_name(name)
        source = ROOT / "data/processed/images/test" / local
        dest = folder / local
        if dest.exists():
            if dest.read_bytes() != source.read_bytes():
                raise ValueError(f"Existing file differs: {dest}")
        else:
            shutil.copyfile(source, dest)
    print("300 official images prepared in self_test/")
