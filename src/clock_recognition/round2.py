"""Fixed second-round data boundaries and two-validation selection rules."""

import csv
import json
import random

from torch.utils.data import ConcatDataset

from .dataset import ClockDataset
from .utils import ROOT

DATA = ROOT / "data/processed"
EXTRA = DATA / "labels_extra.csv"
VAL2 = DATA / "labels_val2.csv"


def combined(original, cfg):
    crop = cfg.get("dial_crop", False)
    extra = ClockDataset(EXTRA, DATA / "images/test", train=cfg["augment"],
                         size=cfg["size"], strong=cfg.get("strong", False), dial_crop=crop)
    val2 = ClockDataset(VAL2, DATA / "images/test", size=cfg["size"], dial_crop=crop)
    with (DATA / "labels_official_test.csv").open(encoding="utf-8", newline="") as stream:
        all_rows = {r["image_id"]: (int(r["hour"]) % 12, int(r["minute"])) for r in csv.DictReader(stream)}
    reserved = set(random.Random(42).sample(sorted(all_rows), 525))
    for ds, expected in [(extra, set(all_rows) - reserved), (val2, reserved)]:
        if ({name for name, _, _ in ds.samples} != expected or
                any(all_rows[name] != (h, m) for name, h, m in ds.samples)):
            raise ValueError("Round 2 split mismatch. Run scripts/prepare_round2.py")
    if (len(original), len(extra), len(val2)) != (6128, 4722, 525):
        raise ValueError("Incomplete second-round data")
    joined = ConcatDataset([original, extra])
    joined.samples = original.samples + extra.samples
    return joined, val2


def scores(record):
    return record["val"]["exact"], record["val2"]["exact"]


def dominates(pair, previous):
    return all(a >= b for a, b in zip(pair, previous, strict=True)) and sum(pair) > sum(previous)


def reference():
    original = json.loads((ROOT / "results/smoothing/metrics_summary.json").read_text(encoding="utf-8"))
    second = json.loads((ROOT / "results/round2/reference_val2.json").read_text(encoding="utf-8"))
    if (second["samples"] != 525 or second["split"] != "val2" or
            second["epoch"] != original["best"]["epoch"]):
        raise ValueError("The reference must use the original smoothing checkpoint on val2")
    return original["best"]["val"]["exact"], second["exact"]


def prefer(record, best, floor):
    """Prefer eligible epochs; keep a diagnostic best even when none is eligible."""
    if best is None:
        return True
    def key(r):
        pair = scores(r)
        return dominates(pair, floor), sum(pair)
    return key(record) > key(best)


def budget_epochs(total, seconds, hours):
    if not hours or total * seconds <= hours * 3600:
        return total
    return min(total, 20 if seconds * 20 <= hours * 3600 else 15)
