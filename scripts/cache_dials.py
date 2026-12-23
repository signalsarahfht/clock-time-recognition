"""Cache pixel-only crop decisions, never augmented tensors or labels."""
import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.dial import VERSION, center_box, locate
from src.clock_recognition.labels import storage_name


def one(item):
    path, scene = item
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert("RGB")
    box = center_box(rgb) if scene else locate(rgb)[0]
    return box


def cache(manifest, folder, workers, scenes):
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        files = [(folder / storage_name(row["image_id"]), row["image_id"] in scenes)
                 for row in csv.DictReader(f)]
    target = manifest.with_suffix(".boxes.json")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    sizes = [[p.stat().st_size, p.stat().st_mtime_ns, scene] for p, scene in files]
    key = [VERSION, digest, sizes]
    old = json.loads(target.read_text()) if target.exists() else {}
    boxes = old["boxes"] if old.get("key") == key else []
    print(manifest.name, len(boxes), "/", len(files), flush=True)
    if len(boxes) == len(files):
        return
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for box in pool.map(one, files[len(boxes):], chunksize=5):
            boxes.append(box)
            if len(boxes) % 250 == 0 or len(boxes) == len(files):
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(key=key, boxes=boxes)), encoding="ascii")
                tmp.replace(target)
                print(manifest.name, len(boxes), round(time.monotonic()-start, 1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--synthetic", type=Path)
    args = parser.parse_args()
    if args.synthetic:
        base = args.synthetic
        scenes = set((base / "scenes.txt").read_text().splitlines())
        cache(base / "labels_synthetic.csv", base / "images", args.workers, scenes)
    else:
        data = ROOT / "data/processed"
        for name, split in [("val", "train"), ("val2", "test"), ("train", "train"), ("extra", "test")]:
            cache(data / f"labels_{name}.csv", data / "images" / split, args.workers, set())


if __name__ == "__main__":
    main()
