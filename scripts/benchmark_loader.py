"""Measure Windows worker startup separately from steady-state input throughput."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clock_recognition.dataset import ClockDataset


def benchmark(subset, workers, batch):
    torch.manual_seed(42)
    loader = DataLoader(subset, batch_size=batch, num_workers=workers,
                        pin_memory=False, persistent_workers=workers > 0)
    start = perf_counter()
    it = iter(loader)
    x, h, m = next(it)
    ready = perf_counter()
    count = sum(len(images) for images, _, _ in it)
    seconds = perf_counter() - ready
    print(f"workers={workers} shape={tuple(x.shape)} labels={tuple(h.shape)},{tuple(m.shape)} "
          f"first_batch={ready-start:.2f}s steady={count/seconds:.1f} images/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs="+", type=int, default=[0, 2, 4])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/processed/labels_train.csv")
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ds = ClockDataset(args.labels, args.images, train=True)
    if not 0 < args.batch < args.samples <= len(ds) or min(args.workers) < 0:
        parser.error("Require 0 < batch < samples <= dataset size and nonnegative workers")
    subset = Subset(ds, range(args.samples))
    for workers in args.workers:
        benchmark(subset, workers, args.batch)


if __name__ == "__main__":
    main()
