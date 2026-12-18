"""Partition only TickTockVQA official test, checking both image hashes for leakage."""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_self_test import held_out_ids
from scripts.prepare_data import write_csv, LABELS

DATA = ROOT / "data/processed"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare():
    val2_ids = set(held_out_ids())
    test = read(DATA / "labels_official_test.csv")
    extra = [r for r in test if r["image_id"] not in val2_ids]
    val2 = [r for r in test if r["image_id"] in val2_ids]
    train = read(DATA / "labels_train.csv")
    val1 = read(DATA / "labels_val.csv")
    if list(map(len, (train, extra, val1, val2))) != [6128, 4722, 1082, 525]:
        raise ValueError("Unexpected split size")
    hashes = {(r["split"], r["image_id"]): r for r in read(ROOT / "results/image_hashes.csv")}
    for key in ("image_hash", "pixel_hash"):
        seen = set()
        for source, group in (("train", train), ("train", val1), ("test", extra), ("test", val2)):
            for item in group:
                digest = hashes[source, item["image_id"]][key]
                if digest and digest in seen:
                    raise ValueError(f"Duplicate {key} at {item}")
                seen.add(digest)
    write_csv(DATA / "labels_extra.csv", LABELS, extra)
    write_csv(DATA / "labels_val2.csv", LABELS, val2)
    print("train=6128+4722=10850, val1=1082, val2=525, no exact hash overlap")


if __name__ == "__main__":
    prepare()
