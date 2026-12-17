"""Prepare TickTockVQA. Run from the repository root with Python 3.10."""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"
OUT = DATA / "processed"
RESULTS = ROOT / "results"
REPO = "Jaeha-Choi/TickTockVQA"
REVISION = "280a5e27f49fd7dc4313867300c886b5baafc33c"
COUNTS = {"train": 7236, "test": 5247}
SEED = 42
VAL_RATIO = 0.15
LABELS = ["image_id", "hour", "minute"]

from clock_recognition.labels import parse_time, storage_name


def fetch(source):
    # Configure caches before importing datasets or huggingface_hub.
    os.environ.setdefault("HF_HOME", str(DATA / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("MPLCONFIGDIR", str(DATA / "mpl"))
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    if source == "local":
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    from datasets import load_dataset

    if source == "local":
        manifest = json.loads((ROOT / "configs" / "parquet_sha256.json").read_text())
        files = {"train": [], "test": []}
        for name, expected in sorted(manifest.items()):
            path = DATA / "raw" / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing official shard: {path}")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")
            files[name.split("-")[0]].append(str(path))
        return load_dataset("parquet", data_files=files)
    try:
        return load_dataset(REPO, revision=REVISION, num_proc=3)
    except Exception as exc:
        raise RuntimeError(
            f"Download failed. Put all 9 Parquet files from "
            f"https://huggingface.co/datasets/{REPO}/tree/{REVISION} "
            "in data/raw/ and run with --source local."
        ) from exc


def inspect_data(dataset):
    print(dataset)
    for split in COUNTS:
        print(split, dataset[split].features)
    for i, row in enumerate(dataset["train"].select_columns(["hour", "minute"]).select(range(10))):
        h, m = row["hour"], row["minute"]
        print(f"train[{i}] hour={h!r} ({type(h).__name__}) minute={m!r} ({type(m).__name__})")
    actual = {key: len(dataset[key]) for key in COUNTS}
    if actual != COUNTS:
        raise ValueError(f"Incomplete dataset: expected {COUNTS}, got {actual}")


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def extract_image(job):
    """Hash dimensions and decoded RGB bytes, ignoring file metadata."""
    from PIL import Image, ImageOps

    path, blob = job
    with Image.open(io.BytesIO(blob)) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        digest = hashlib.sha256(f"RGB:{rgb.width}x{rgb.height}:".encode())
        digest.update(rgb.tobytes())
    if not path.exists() or path.read_bytes() != blob:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(blob)
        tmp.replace(path)
    return digest.hexdigest()


def collect(dataset, workers):
    from datasets import Image

    records, failures, conversions = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split in COUNTS:
            folder = OUT / "images" / split
            folder.mkdir(parents=True, exist_ok=True)
            names = set()
            rows = dataset[split].cast_column("image", Image(decode=False))
            for index, row in enumerate(rows):
                name = row["image_name"]
                filename = storage_name(name)
                if filename.casefold() in names or row["split"] != split:
                    raise ValueError(f"Unsafe/duplicate filename or split mismatch: {split}/{name}")
                names.add(filename.casefold())
                item = dict(split=split, image_id=name, image_hash=(row["image_hash"] or "").strip().lower(),
                            raw_hour=repr(row["hour"]), raw_minute=repr(row["minute"]),
                            time_string=row["time_string"], hour=None, minute=None)
                try:
                    h, m = parse_time(row["hour"], row["minute"], row["time_string"])
                    item.update(hour=h, minute=m)
                    if str(row["hour"]) != str(h) or str(row["minute"]) != str(m):
                        conversions.append(item)
                except ValueError as error:
                    failures.append(dict(item, reason=str(error)))
                # Bound pending jobs so images never accumulate in memory.
                item["future"] = pool.submit(extract_image, (folder / filename, row["image"]["bytes"]))
                records.append(item)
                if len(records) > 2 * workers:
                    finish_image(records[-2 * workers - 1])
                if (index + 1) % 500 == 0:
                    print(f"{split}: {index + 1}/{len(rows)}", flush=True)
        for item in records[-2 * workers:]:
            finish_image(item)

    raw = ["split", "image_id", "raw_hour", "raw_minute", "time_string"]
    write_csv(RESULTS / "parse_failures.csv", raw + ["reason"], failures)
    write_csv(RESULTS / "normalized_labels.csv", raw + ["hour", "minute"], conversions)
    write_csv(RESULTS / "filename_map.csv", ["split", "image_id", "local_name"],
              (dict(row, local_name=storage_name(row["image_id"])) for row in records
               if storage_name(row["image_id"]) != row["image_id"]))
    print(f"parse failures: {len(failures)}/{len(records)} ({len(failures)/len(records):.4%})")
    return records


def finish_image(item):
    try:
        item["pixel_hash"] = item.pop("future").result()
    except Exception as error:
        raise RuntimeError(f"Cannot extract {item['split']}/{item['image_id']}") from error


def group_duplicates(records):
    """Connected components across official hashes and independent RGB digests."""
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(records):
        for key in ("image_hash", "pixel_hash"):
            value = row[key]
            if value:
                other = seen.setdefault((key, value), i)
                parent[find(i)] = find(other)
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[find(i)].append(row)
    return list(groups.values())


def partition(records):
    candidates, audit = [], []
    counts = Counter()
    for group_id, group in enumerate(group_duplicates(records)):
        training = [r for r in group if r["split"] == "train" and r["hour"] is not None]
        n_train = sum(r["split"] == "train" for r in group)
        n_test = len(group) - n_train
        conflict = len({(r["hour"], r["minute"]) for r in training}) > 1
        counts["train_duplicate_groups"] += int(n_train > 1)
        counts["cross_split_groups"] += int(bool(n_train and n_test))
        counts["test_duplicate_groups"] += int(n_test > 1)
        counts["train_conflict_groups"] += int(conflict)
        for row in group:
            if row["hour"] is None:
                action = "parse_failure"
            elif row["split"] == "test":
                action = "keep_official_test"
            elif n_test:
                action = "exclude_overlap"
            elif conflict:
                action = "exclude_conflict"
            elif row is not training[0]:
                action = "exclude_duplicate"
            else:
                action = "keep_train_pool"
                candidates.append(row)
            counts[action] += 1
            if len(group) > 1:
                audit.append(dict(row, group_id=group_id, cross_split=bool(n_train and n_test),
                                  train_conflict=conflict, action=action))
    test = [r for r in records if r["split"] == "test" and r["hour"] is not None]
    random.Random(SEED).shuffle(candidates)
    n_val = round(len(candidates) * VAL_RATIO)
    splits = {"train": candidates[n_val:], "val": candidates[:n_val], "official_test": test}
    return splits, audit, counts


def plot_distributions(splits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(splits), 2, figsize=(14, 9), layout="constrained")
    distribution = []
    for row, (split, items) in zip(axes, splits.items()):
        for ax, field, bins, color in zip(row, ["hour", "minute"], [range(1, 13), range(60)],
                                          ["#166579", "#ad5628"]):
            freq = Counter(r[field] for r in items)
            distribution.extend(dict(split=split, field=field, value=x, count=freq[x]) for x in bins)
            ax.bar(bins, [freq[x] for x in bins], color=color)
            ax.set_xticks(bins if field == "hour" else bins[::5])
            ax.set_title(f"{split}  /  {field}  (n={len(items):,})", loc="left")
            ax.set_ylabel("Images")
            ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(RESULTS / "label_histograms.png", dpi=150)
    plt.close(fig)
    write_csv(RESULTS / "label_distribution.csv", ["split", "field", "value", "count"], distribution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["hub", "local"], default="hub")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    dataset = fetch(args.source)
    inspect_data(dataset)
    if args.inspect_only:
        return
    records = collect(dataset, args.workers)
    splits, audit, counts = partition(records)
    columns = ["split", *LABELS, "image_hash", "pixel_hash"]
    write_csv(RESULTS / "image_hashes.csv", columns, records)
    write_csv(RESULTS / "duplicates.csv",
              ["group_id", "cross_split", "train_conflict", "action", *columns], audit)
    counts.setdefault("parse_failure", 0)
    summary = dict(repo=REPO, revision=REVISION, seed=SEED, val_ratio=VAL_RATIO,
                   original=COUNTS, audit=dict(counts),
                   parse_failure_ratio=counts["parse_failure"] / len(records),
                   sizes={k: len(v) for k, v in splits.items()})
    report = json.dumps(summary, indent=2)
    (RESULTS / "data_summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    if len(splits["official_test"]) != COUNTS["test"]:
        raise ValueError("Official test incomplete. Review results/parse_failures.csv before continuing.")
    if not splits["train"] or not splits["val"]:
        raise ValueError("Not enough valid training samples")
    plot_distributions(splits)
    for split, items in splits.items():
        write_csv(OUT / f"labels_{split}.csv", LABELS, items)
    print(f"Saved manifests to {OUT}")


if __name__ == "__main__":
    main()
