"""Run with python -m pytest -q after preparing TickTockVQA."""

import csv
import json
import random

import pytest
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from scripts.prepare_data import COUNTS, LABELS, OUT, RESULTS, SEED, VAL_RATIO, partition
from clock_recognition.dataset import ClockDataset
from clock_recognition.labels import parse_time, storage_name
from clock_recognition.transforms import build_transforms


@pytest.mark.parametrize("args, expected", [
    ((10, 10), (10, 10)), (("10:10",), (10, 10)), (("10点10分",), (10, 10)),
    (("03点", "05分"), (3, 5)), (("０３：０５",), (3, 5)),
    ((None, None, "12:00 AM"), (12, 0)), ((0, 59), (12, 59)),
    ((15, 7), (3, 7)), ((23, 59), (11, 59)),
])
def test_time_formats(args, expected):
    assert parse_time(*args) == expected


@pytest.mark.parametrize("args", [(24, 10), (3, 60), (-1, 0), ("10:10", 11),
                                  ("bad", 0), (5, None), (None, None)])
def test_invalid_fields(args):
    with pytest.raises(ValueError):
        parse_time(*args)


def test_group_policy():
    def item(name, official, pixel, split="train", hour=1):
        return dict(image_id=name, image_hash=official, pixel_hash=pixel,
                    split=split, hour=hour, minute=5)
    rows = [
        item("a", "a", "p"), item("b", "a", "q"), item("c", "c", "q", "test"),
        item("d", "d", "r"), item("e", "e", "r", hour=2),
        item("f", "", "s"), item("g", "", "s"), item("h", "", "t"),
        item("i", "i", "u", hour=None),
    ]
    splits, _, counts = partition(rows)
    assert counts["exclude_overlap"] == 2
    assert counts["exclude_conflict"] == 2
    assert counts["exclude_duplicate"] == 1
    assert counts["parse_failure"] == 1
    assert splits["official_test"] == [rows[2]]
    assert {r["image_id"] for r in splits["train"] + splits["val"]} == {"f", "h"}


def test_transforms():
    assert [type(op) for op in build_transforms().transforms] == [T.Resize, T.ToTensor, T.Normalize]
    def walk(op):
        yield op
        for child in getattr(op, "transforms", []):
            yield from walk(child)
    assert not any(isinstance(op, (T.RandomHorizontalFlip, T.RandomVerticalFlip))
                   for op in walk(build_transforms(train=True)))


def test_windows_name():
    name = 'The Twilight Zone "Night Call" 8.01 p.m.png'
    assert '"' not in storage_name(name)
    assert storage_name(name).endswith(".png")
    assert storage_name("example.JPG") == "example.JPG"
    with pytest.raises(ValueError):
        storage_name("../outside.jpg")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("split", ["train", "val", "official_test"])
def test_real_samples(split):
    labels = OUT / f"labels_{split}.csv"
    rows = read_csv(labels)
    assert list(rows[0]) == LABELS
    ds = ClockDataset(labels, train=split == "train")
    assert len(ds) == len(rows) > 0
    for i in random.Random(SEED).sample(range(len(ds)), 10):
        x, h, m = ds[i]
        assert x.shape == (3, 224, 224)
        assert x.dtype == torch.float32 and torch.isfinite(x).all()
        assert 0 <= h < 12 and 0 <= m < 60
        assert (h, m) == (int(rows[i]["hour"]) % 12, int(rows[i]["minute"]))
        if split != "train":
            assert torch.equal(x, ds[i][0])
    x, h, m = next(iter(DataLoader(ds, batch_size=4, num_workers=0, pin_memory=False)))
    assert x.shape == (4, 3, 224, 224)
    assert h.dtype == m.dtype == torch.int64
    assert h.shape == m.shape == (4,)


def test_real_split_integrity():
    original = read_csv(RESULTS / "image_hashes.csv")
    assert len(original) == sum(COUNTS.values())
    for source, size in COUNTS.items():
        assert sum(r["split"] == source for r in original) == size
    for row in original:
        for field in ("hour", "minute"):
            row[field] = int(row[field]) if row[field] else None
    splits, audit, counts = partition(original)
    assert len(audit) == len(read_csv(RESULTS / "duplicates.csv"))
    assert counts["parse_failure"] == len(read_csv(RESULTS / "parse_failures.csv"))
    assert len(splits["val"]) == round(counts["keep_train_pool"] * VAL_RATIO)
    assert len(splits["official_test"]) == COUNTS["test"]
    summary = json.loads((RESULTS / "data_summary.json").read_text(encoding="utf-8"))
    sets = {}
    for split, rows in splits.items():
        manifest = read_csv(OUT / f"labels_{split}.csv")
        assert manifest == [{k: str(row[k]) for k in LABELS} for row in rows]
        assert len(manifest) == summary["sizes"][split]
        folder = OUT / "images" / ("test" if split == "official_test" else "train")
        filenames = {p.name for p in folder.iterdir() if p.is_file()}
        assert all(storage_name(row["image_id"]) in filenames for row in manifest)
        for key in ("pixel_hash", "image_hash"):
            digests = [r[key] for r in rows if r[key]]
            if split != "official_test":
                assert len(digests) == len(set(digests))
            assert not sets.get(key, set()).intersection(digests)
            sets.setdefault(key, set()).update(digests)


def test_real_windows_mapping():
    mapping = read_csv(RESULTS / "filename_map.csv")
    ds = ClockDataset(OUT / "labels_official_test.csv")
    original = {name: i for i, (name, _, _) in enumerate(ds.samples)}
    assert len(mapping) == 83
    for row in mapping:
        assert row["image_id"] in original
        assert storage_name(row["image_id"]) == row["local_name"]
    assert ds[original[mapping[0]["image_id"]]][0].shape == (3, 224, 224)
