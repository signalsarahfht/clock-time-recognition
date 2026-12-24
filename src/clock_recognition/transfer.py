"""C-line training data and the matched-compute pilot comparison."""
import hashlib
import json
import random
from statistics import mean

import torch
from torch.utils.data import Subset

from .dataset import ClockDataset
from .dial import VERSION
from .labels import storage_name
from .round2 import DATA, EXTRA, VAL2, scores
from .utils import ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_floor(name):
    if name == "c_full":
        # Reconstruct the incumbent before the expanded experiment even if
        # the final receipt has since been updated.
        from .round2 import dominates
        prior = read(ROOT / "results/round3/selection.json")["val_exact"]
        floor = tuple(prior["b2_crop"])
        for run in ("c_real", "c_pilot"):
            if dominates(prior[run], floor):
                floor = tuple(prior[run])
        return floor
    return scores(read(ROOT / "results/b2_crop/metrics_summary.json")["best"])


def fill_boxes(ds, manifest, scenes=()):
    cache = read(manifest.with_suffix(".boxes.json"))
    paths = [ds.image_dir / storage_name(n) for n, _, _ in ds.samples]
    key = [VERSION, hashlib.sha256(manifest.read_bytes()).hexdigest(),
           [[p.stat().st_size, p.stat().st_mtime_ns, name in scenes]
            for p, (name, _, _) in zip(paths, ds.samples, strict=True)]]
    if cache["key"] != key or len(cache["boxes"]) != len(ds):
        raise ValueError(f"Missing or stale geometry. Rebuild {manifest} with scripts/cache_dials.py")
    boxes = torch.tensor(cache["boxes"], dtype=torch.int32)
    if boxes.shape != (len(ds), 4) or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Invalid crop coordinates")
    ds.boxes.copy_(boxes)


def prepare(cfg, real, val1, val2):
    spec = cfg["transfer"]
    fill_boxes(val1, DATA / "labels_val.csv")
    fill_boxes(val2, VAL2)
    floor = training_floor(cfg["training"]["run"])
    if spec["source"] == "synthetic":
        root = ROOT / spec["folder"]
        labels = root / "labels_synthetic.csv"
        ds = ClockDataset(labels, root / "images", train=True, size=cfg["data"]["size"], dial_crop=True)
        if len(ds) != spec["count"]:
            raise ValueError("Unexpected synthetic count")
        scenes = set((root / "scenes.txt").read_text().splitlines())
        fill_boxes(ds, labels, scenes)
        return ds, floor
    if spec["source"] != "real":
        raise ValueError("Unknown training source")
    fill_boxes(real.datasets[0], DATA / "labels_train.csv")
    fill_boxes(real.datasets[1], EXTRA)
    if spec.get("count"):
        indices = random.Random(cfg["seed"]).sample(range(len(real)), spec["count"])
        subset = Subset(real, indices)
        subset.samples = [real.samples[i] for i in indices]
        return subset, floor
    return real, floor


def decision(pilot, control):
    for history in (pilot, control):
        if len(history) != 5 or any(r["train"]["samples"] != 10850 for r in history):
            raise ValueError("Both fine-tunes must be complete")
    delta = [mean(a[s]["exact"] - b[s]["exact"] for a, b in zip(pilot[-3:], control[-3:]))
             for s in ("val", "val2")]
    return dict(delta=delta, expand=min(delta) >= 0 and mean(delta) >= 0.01)
