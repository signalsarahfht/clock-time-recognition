"""CPU benchmark and two memorization checks. Never read validation or test data."""

import argparse
import csv
import math
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clock_recognition.dataset import ClockDataset
from clock_recognition.losses import build_loss
from clock_recognition.model import ClockModel, parameter_counts
from clock_recognition.utils import load_config, make_loader, seed_everything

OUT = ROOT / "results" / "model"


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup(cfg, name, samples):
    seed_everything(cfg["seed"], cfg["deterministic"])
    model = ClockModel(name, pretrained=cfg["model"]["pretrained"])
    if cfg["channels_last"]:
        model.to(memory_format=torch.channels_last)
    total, trainable = parameter_counts(model)
    print(f"{name}: total={total:,}, trainable={trainable:,}", flush=True)
    opt = cfg["optimizer"]
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": opt["backbone_lr"]},
        {"params": model.hour_head.parameters(), "lr": opt["head_lr"]},
        {"params": model.minute_head.parameters(), "lr": opt["head_lr"]},
    ], weight_decay=opt["weight_decay"])
    return model, optimizer, build_loss(cfg["loss"], samples)


def layout(x, cfg):
    return x.contiguous(memory_format=torch.channels_last) if cfg["channels_last"] else x


def time_steps(cfg, name, size, batch, packed, samples):
    bench = cfg["benchmark"]
    model, optimizer, criterion = setup(cfg, name, samples)
    model.train()
    x, h, m = [part[:batch] for part in packed]
    x = layout(x, cfg)
    timings, totals = [], []
    for i in range(bench["warmup"] + bench["steps"]):
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        before = perf_counter()
        loss = criterion(*model(x), h, m)
        loss.backward()
        after = perf_counter()
        optimizer.step()
        end = perf_counter()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")
        if i >= bench["warmup"]:
            timings.append(after - before)
            totals.append(end - start)
    seconds = median(totals)
    estimated = math.ceil(len(samples) / batch) * seconds
    return dict(backbone=name, size=size, batch=batch, fb_ms=round(1000 * median(timings), 2),
                step_ms=round(1000 * seconds, 2), images_s=round(batch / seconds, 2),
                epoch_min=round(estimated / 60, 2),
                projected_hours=round(estimated * bench["projected_epochs"] / 3600, 2))


def benchmark(cfg):
    bench = cfg["benchmark"]
    results = []
    for size in bench["sizes"]:
        # Reuse the same actual transformed batch across both models; exclude I/O.
        ds = ClockDataset(ROOT / cfg["data"]["labels"], size=size, train=cfg["data"]["augment"])
        seed_everything(cfg["seed"], cfg["deterministic"])
        loader = make_loader(ds, cfg, shuffle=True, batch_size=max(bench["batches"]))
        batch = next(iter(loader))
        del loader
        for name in bench["backbones"]:
            for n in bench["batches"]:
                row = time_steps(cfg, name, size, n, batch, ds.samples)
                print(row, flush=True)
                results.append(row)
                save("cpu_steps.csv", results)


def sample_indices(samples, cfg, mixed):
    smoke = cfg["smoke"]
    rng = random.Random(cfg["seed"])
    if mixed:
        # Select unique HH:MM pairs so a constant prediction cannot pass.
        candidates = list(range(len(samples)))
        rng.shuffle(candidates)
        distinct = {}
        for i in candidates:
            distinct.setdefault(samples[i][1:], i)
        candidates = list(distinct.values())
        n = smoke["mixed_samples"]
    else:
        target = (smoke["hour_class"], smoke["minute_class"])
        candidates = [i for i, row in enumerate(samples) if row[1:] == target]
        n = smoke["samples"]
    if len(candidates) < n:
        raise ValueError(f"Only {len(candidates)} candidates for {n} unique samples")
    return rng.sample(candidates, n)


def run_epoch(cfg, model, loader, criterion, optimizer=None):
    start = perf_counter()
    model.train(optimizer is not None)
    count = hour = minute = exact = 0
    total_loss = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, h, m in loader:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            a, b = model(layout(x, cfg))
            loss = criterion(a, b, h, m)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            right_h, right_m = a.argmax(1) == h, b.argmax(1) == m
            count += len(h)
            hour += right_h.sum().item()
            minute += right_m.sum().item()
            exact += (right_h & right_m).sum().item()
            total_loss += loss.item() * len(h)
    return dict(loss=round(total_loss / count, 6), hour_acc=hour / count, minute_acc=minute / count,
                exact=exact / count, seconds=round(perf_counter() - start, 3))


def smoke_test(cfg, mixed):
    data, smoke = cfg["data"], cfg["smoke"]
    name = "mixed" if mixed else "single"
    epochs = smoke["mixed_epochs" if mixed else "epochs"]
    ds = ClockDataset(ROOT / data["labels"], train=smoke["augment"], size=data["size"])
    ids = sample_indices(ds.samples, cfg, mixed)
    save(f"{name}_ids.csv", [dict(image_id=ds.samples[i][0], hour_class=ds.samples[i][1],
                                  minute_class=ds.samples[i][2]) for i in ids])
    model, optimizer, criterion = setup(cfg, cfg["model"]["backbone"], ds.samples)
    loader = make_loader(Subset(ds, ids), cfg, shuffle=True)
    # Compare before/after using identical unaugmented inputs and frozen BN statistics.
    eval_ds = ClockDataset(ROOT / data["labels"], train=False, size=data["size"])
    check = torch.utils.data.DataLoader(Subset(eval_ds, ids), batch_size=data["batch_size"])
    rows = []

    def record(phase, epoch, metrics):
        row = dict(phase=phase, epoch=epoch, **metrics)
        rows.append(row)
        save(f"{name}_smoke.csv", rows)
        print(name, row, flush=True)

    initial = run_epoch(cfg, model, check, criterion)
    record("eval", 0, initial)
    for epoch in range(1, epochs + 1):
        record("train", epoch, run_epoch(cfg, model, loader, criterion, optimizer))
    final = run_epoch(cfg, model, check, criterion)
    record("eval", epochs, final)
    if (final["loss"] > initial["loss"] * smoke["max_loss_ratio"]
            or final["exact"] - initial["exact"] < smoke["min_exact_gain"]):
        raise RuntimeError(f"{name}: failed memorization check, see {OUT}")
    print(name, "PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--mode", choices=["all", "speed", "single", "mixed"], default="all")
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(cfg["cpu_threads"])
    seed_everything(cfg["seed"], cfg["deterministic"])
    print(f"torch={torch.__version__} CPU threads={torch.get_num_threads()}", flush=True)
    if args.mode in ("all", "speed"):
        benchmark(cfg)
    if args.mode in ("all", "single"):
        smoke_test(cfg, mixed=False)
    if args.mode in ("all", "mixed"):
        smoke_test(cfg, mixed=True)


if __name__ == "__main__":
    main()
