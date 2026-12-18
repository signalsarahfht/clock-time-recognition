"""Audit the original model on a fixed image sample, without reading filenames as features."""

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.labels import storage_name
from scripts.prepare_self_test import held_out_ids

DATA = ROOT / "data/processed"
OUT = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit():
    labels = {r["image_id"]: (int(r["hour"]), int(r["minute"]))
              for r in read(DATA / "labels_official_test.csv")}
    pred = {r["image_id"]: r["pred_time"] for r in read(OUT / "self_test.csv")}
    if set(pred) != set(held_out_ids()[:300]):
        raise ValueError("Run the fixed rehearsal first")
    rows = []
    for name in sorted(pred):
        h, m = labels[name]
        with Image.open(ROOT / "self_test" / storage_name(name)) as im:
            width = max(im.size)
        rows.append(dict(image_id=name, local=storage_name(name), pred=pred[name],
                         label=f"{h:02d}:{m:02d}", long_side=width))
    rng = random.Random(42)
    wrong = [r for r in rows if r["pred"] != r["label"]]
    selected = (rng.sample([r for r in rows if r["pred"] == r["label"] and r["long_side"] <= 640], 5)
                + rng.sample([r for r in wrong if r["long_side"] <= 640], 12)
                + rng.sample([r for r in wrong if r["long_side"] == 1024], 2)
                + [next(r for r in wrong if r["local"] != r["image_id"])])
    (OUT / "audit20.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8")
    originals = set()
    for shard in (ROOT / "data/raw").glob("test-*.parquet"):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16,
                                                       columns=["image_name", "hour", "minute", "image"]):
            for row in batch.to_pylist():
                n = row["image_name"]
                if n in pred:
                    assert (row["hour"] % 12 or 12, row["minute"]) == labels[n]
                    assert (ROOT / "self_test" / storage_name(n)).read_bytes() == row["image"]["bytes"]
                    originals.add(n)
    assert originals == set(pred)
    from infer import load_predictor
    from src.clock_recognition.dataset import ClockDataset
    from src.clock_recognition.engine import make_model
    import torch
    path = ROOT / "checkpoints/best.pth"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(state["config"], torch.device("cpu"), state["model"]).eval()
    ds = ClockDataset(DATA / "labels_official_test.csv", size=state["preprocess"]["size"])
    indices = {name: i for i, (name, _, _) in enumerate(ds.samples)}
    expected = [r["pred"] for r in selected]
    assert load_predictor(path)([ROOT / "self_test" / r["local"] for r in selected]) == expected
    with torch.inference_mode():
        x = torch.stack([ds[indices[r["image_id"]]][0] for r in selected])
        a, b = model(x)
        decoded = [f"{h or 12:02d}:{m:02d}" for h, m in zip(a.argmax(1).tolist(), b.argmax(1).tolist())]
    assert decoded == expected
    print("300 byte/label matches and 20 independent decode matches", flush=True)


def describe(split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = read(DATA / f"labels_{split}.csv")
    source = "train" if split == "train" else "test"
    folder = DATA / "images" / source
    sources = {}
    for shard in (ROOT / "data/raw").glob(source + "-*.parquet"):
        for r in pq.read_table(shard, columns=["image_name", "source"]).to_pylist():
            sources[r["image_name"]] = r["source"]
    names = sorted(r["image_id"] for r in rows)
    dims = []
    for name in names:
        with Image.open(folder / storage_name(name)) as im:
            dims.append(im.size)
    arr = np.asarray(dims)
    chosen = random.Random(42).sample(names, 30)
    summary = dict(count=len(rows), source=Counter(sources[k] for k in names),
                   dimensions=Counter(f"{w}x{h}" for w,h in dims).most_common(5),
                   quantiles=np.percentile(np.column_stack([arr, arr.max(1)]), [10,50,90], axis=0).tolist(),
                   small=int((arr.max(1) <= 640).sum()), large=int((arr.max(1) >= 1024).sum()),
                   hour=[sum(int(r["hour"]) == v for r in rows) for v in range(1,13)],
                   minute=[sum(int(r["minute"]) == v for r in rows) for v in range(60)],
                   visual_sample=chosen)
    fig, axes = plt.subplots(5, 6, figsize=(13, 11), layout="constrained")
    for i, (ax, n) in enumerate(zip(axes.flat, chosen), 1):
        with Image.open(folder / storage_name(n)) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((300, 300))
            ax.imshow(np.asarray(rgb))
        ax.set_title(str(i), fontsize=9)
        ax.axis("off")
    fig.savefig(OUT / f"sample_{split}.png", dpi=105)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    audit()
    stats = {s: describe(s) for s in ("train", "official_test")}
    (OUT / "distribution.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
