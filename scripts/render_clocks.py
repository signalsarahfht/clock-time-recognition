"""Generate a reproducible synthetic training set on the local disk."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.synth import FONTS, SEED, render, schedule


def write_one(item):
    folder, job = item
    i, hour, minute, second, scene, seed = job
    name = f"clock_{i:06d}.jpg"
    path = folder / name
    image, h, m = render(job)
    assert (h, m) == (hour, minute)
    quality = random.Random(seed*1000000+i).randint(68, 96)
    tmp = path.with_suffix(".tmp")
    image.save(tmp, format="JPEG", quality=quality)
    with Image.open(tmp) as check:
        check.load()
        assert check.size == image.size
    tmp.replace(path)
    return name, h, m, second, scene, path.stat().st_size, hashlib.sha256(path.read_bytes()).digest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=10000)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=ROOT / "data/synthetic")
    args = p.parse_args()
    start = time.monotonic()
    out = args.output
    folder = out / "images"
    folder.mkdir(parents=True, exist_ok=True)
    labels = out / "labels_synthetic.csv"
    if labels.exists():
        p.error("Existing manifest, use a separate --output folder for a new run")
    jobs = list(schedule(args.count, args.seed))
    rows, scenes, seconds, size = [], [], 0, 0
    digest = hashlib.sha256()
    with ProcessPoolExecutor(args.workers) as pool:
        for name, h, m, second, scene, length, sha in pool.map(write_one, [(folder,j) for j in jobs], chunksize=8):
            rows.append((name,h,m))
            if scene:
                scenes.append(name)
            seconds += second
            size += length
            digest.update(sha)
            if len(rows) % 500 == 0:
                print(len(rows), "seconds", round(time.monotonic()-start,1), flush=True)
    (out / "scenes.txt").write_text("\n".join(scenes), encoding="ascii")
    with labels.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id","hour","minute"])
        writer.writerows(rows)
    hist = Counter(m for _,h,m in rows)
    stats = dict(count=len(rows), seed=args.seed, seconds_hands=seconds, scenes=len(scenes),
                 minutes=[hist[i] for i in range(60)], fonts=FONTS, bytes=size,
                 crossing=sum((h==11 and m>=55) or (h==12 and m<=5) for _,h,m in rows),
                 between=sum(h==12 and 18<=m<=42 for _,h,m in rows),
                 image_digest= digest.hexdigest(), elapsed=round(time.monotonic()-start,2))
    sheet = Image.new("RGB", (1000, 4*274), "white")
    for i, (name,h,m) in enumerate(rows[:16]):
        x,y = (i%4)*250, (i//4)*274
        with Image.open(folder / name) as im:
            sheet.paste(im.resize((248,248)), (x,y))
        ImageDraw.Draw(sheet).text((x+4,y+249), f"{h:02}:{m:02}   " + ("scene" if name in scenes else "dial"),
                                   fill="black",font_size=17)
    sheet.save(out / "preview.jpg", quality=92)
    (out / "stats.json").write_text(json.dumps(stats,indent=2),encoding="ascii")
    labels.with_suffix(".tmp").replace(labels)
    print(stats)


if __name__ == "__main__":
    main()
