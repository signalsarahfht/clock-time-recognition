"""Generate local inspection sheets. A returned circle is not a verified hit."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.dial import locate
from src.clock_recognition.labels import storage_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    dev = parser.parse_args().dev
    prefix = "dev" if dev else "audit"
    data = ROOT / "data/processed"
    out = ROOT / "results/round2"
    out.mkdir(exist_ok=True, parents=True)
    with (data / "labels_official_test.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = sorted(row["image_id"] for row in csv.DictReader(stream))
    rows = []
    rng = random.Random(20261220)
    development = rng.sample(names, 30)
    audit = rng.sample(sorted(set(names) - set(development)), 30)
    for i, name in enumerate(development if dev else audit):
        if i % 10 == 0:
            sheet = Image.new("RGB", (1280, 1250), "white")
        with Image.open(data / "images/test" / storage_name(name)) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        box, circle = locate(image)
        crop = image.crop(box)
        rows.append(dict(index=i + 1, image_id=name, size=image.size, box=box, circle=circle))
        if circle:
            x, y, r = circle
            ImageDraw.Draw(image).ellipse((x-r, y-r, x+r, y+r), outline="red",
                                          width=max(1, max(image.size) // 240))
        left, top = i % 2 * 640, i % 10 // 2 * 250
        sheet.paste(ImageOps.contain(image, (389, 228)), (left, top + 18))
        sheet.paste(crop.resize((228, 228)), (left + 390, top + 18))
        ImageDraw.Draw(sheet).text((left, top), f"{i+1}  {circle or 'CENTER FALLBACK'}", fill="black")
        if i % 10 == 9:
            sheet.save(out / f"dial_{prefix}_{i//10 + 1}.png")
    (out / f"dial_{prefix}_boxes.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Detected circles:", sum(r["circle"] is not None for r in rows), "of 30")


if __name__ == "__main__":
    main()
