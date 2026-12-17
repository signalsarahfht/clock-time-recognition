"""Train from scratch or resume at the next complete epoch boundary."""

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import Dataset

from src.clock_recognition.dataset import ClockDataset
from src.clock_recognition.engine import atomic_write, device_for, make_model, metadata, run_epoch, save_json
from src.clock_recognition.losses import build_loss
from src.clock_recognition.utils import ROOT, load_config, make_loader, seed_everything


class EpochDataset(Dataset):
    """Recreate augmentations across process restarts, including persistent workers."""

    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed
        self.epoch = torch.zeros(1, dtype=torch.long).share_memory_()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # torchvision transforms use torch's CPU generator.
        seed = self.seed + int(self.epoch[0]) * len(self) + index
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return self.dataset[index]


def optimizer_for(model, cfg):
    opt = cfg["optimizer"]
    return torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": opt["backbone_lr"]},
        {"params": model.hour_head.parameters(), "lr": opt["head_lr"]},
        {"params": model.minute_head.parameters(), "lr": opt["head_lr"]},
    ], weight_decay=opt["weight_decay"])


def paths(run):
    if not run.isidentifier():
        raise ValueError("Use a simple run name")
    # Initially the baseline occupies the root. Once selection archives it,
    # keep future baseline operations separate from the published winner.
    archived = (ROOT / "checkpoints/baseline/last.pth").is_file()
    suffix = "" if run == "baseline" and not archived else run
    return ROOT / "checkpoints" / suffix, ROOT / "results" / suffix


def train(cfg, state=None, until=None):
    t, d = cfg["training"], cfg["data"]
    total = t["epochs"]
    stop = total if until is None else until
    if not 1 <= stop <= total:
        raise ValueError("--until must be within the scheduled epochs")
    ckpt, out = paths(t["run"])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/mpl"))

    def log(msg):
        line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with (out / "train.log").open("a", encoding="utf-8") as stream:
            print(line, file=stream)

    if state is None and any((ckpt / f).exists() for f in ("best.pth", "last.pth")):
        raise FileExistsError(f"{ckpt} already contains training data. Use --resume or another run.")
    torch.set_num_threads(cfg["cpu_threads"])
    seed_everything(cfg["seed"], cfg["deterministic"])
    device = device_for(cfg)
    train_path, val_path = ROOT / d["labels"], ROOT / d["val_labels"]
    if (train_path.resolve() != (ROOT / "data/processed/labels_train.csv").resolve()
            or val_path.resolve() != (ROOT / "data/processed/labels_val.csv").resolve()):
        raise ValueError("Only the agreed training and validation manifests can be used for fitting")
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (train_path, val_path)]
    if state is not None and hashes != state["manifest_hashes"]:
        raise ValueError("Manifest changed since the checkpoint")
    train_ds = ClockDataset(train_path, train=d["augment"], size=d["size"])
    val_ds = ClockDataset(val_path, size=d["size"])
    if (len(train_ds), len(val_ds)) != (6128, 1082):
        raise ValueError("Unexpected training or validation count")
    wrapped = EpochDataset(train_ds, cfg["seed"])
    training = make_loader(wrapped, cfg, shuffle=True)
    validation = make_loader(val_ds, cfg, shuffle=False)
    model = make_model(cfg, device, state["model"] if state else None)
    criterion = build_loss(cfg["loss"], train_ds.samples).to(device)
    optimizer = optimizer_for(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total, eta_min=t["eta_min"])
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and device.type == "cuda")
    history, best, best_rows, start_epoch = [], None, None, 1
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        history, best, best_rows = state["history"], state["best"], state["best_rows"]
        start_epoch = state["epoch"] + 1
        if scheduler.last_epoch != start_epoch - 1 or len(history) != start_epoch - 1:
            raise ValueError("Inconsistent checkpoint epoch")
        if not (ckpt / "best.pth").exists():
            raise FileNotFoundError("Keep best.pth together with last.pth for this run")
        state.clear()
    log(f"run={t['run']} device={device} amp={scaler.is_enabled()} "
        f"start_epoch={start_epoch} stop={stop} cosine_T_max={total} n={len(train_ds)}/{len(val_ds)}")
    if stop < start_epoch - 1:
        raise ValueError("Requested stop is before the resumed checkpoint")
    for epoch in range(start_epoch, stop + 1):
        start = perf_counter()
        seed = cfg["seed"] + epoch
        seed_everything(seed, cfg["deterministic"])
        wrapped.epoch[0] = epoch
        training.sampler.generator = torch.Generator().manual_seed(seed)
        rates = scheduler.get_last_lr()
        log(f"epoch={epoch}/{total} lr={rates}")
        train_stats, _ = run_epoch(model, training, criterion, cfg, device,
                                   optimizer=optimizer, scaler=scaler, log=log)
        val_stats, rows = run_epoch(model, validation, criterion, cfg, device, log=log)
        scheduler.step()
        record = dict(epoch=epoch, lr=rates, train=train_stats, val=val_stats,
                      seconds=perf_counter()-start)
        history.append(record)
        weights = dict(model=model.state_dict(), config=cfg, epoch=epoch,
                       val=val_stats, manifest_hashes=hashes, **metadata(cfg),
                       minute_weights=criterion.minute_ce.weight)
        if best is None or val_stats["exact"] > best["val"]["exact"]:
            best, best_rows = record, rows
            atomic_write(ckpt / "best.pth", lambda f: torch.save(weights, f))
        last = dict(**weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    scaler=scaler.state_dict(), history=history, best=best, best_rows=best_rows)
        atomic_write(ckpt / "last.pth", lambda f: torch.save(last, f))
        summary = dict(config=cfg, history=history, best=best, epochs_completed=epoch,
                       complete=epoch == total, best_path=str((ckpt / "best.pth").relative_to(ROOT)))
        save_json(out / "metrics_summary.json", summary)
        log(json.dumps(record, allow_nan=False))
        log(f"saved epoch={epoch} best={best['epoch']} val_exact={best['val']['exact']:.4%}")
    if stop == total:
        from src.clock_recognition.plots import save_plots
        save_plots(out, history, best_rows, best["epoch"])
        log(f"FINISHED best_epoch={best['epoch']} val={best['val']}")
    else:
        log(f"PAUSED after epoch={stop}, continue with --resume {ckpt / 'last.pth'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume", nargs="?", type=Path, const=ROOT / "checkpoints/last.pth")
    parser.add_argument("--until", type=int, help="Stop after this epoch without shortening cosine schedule")
    args = parser.parse_args()
    state = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if state and "optimizer" not in state:
        parser.error("--resume requires last.pth with optimizer and scheduler")
    if state:
        state["config"]["loss"].setdefault("label_smoothing", 0.0)
    cfg = load_config(args.config) if args.config else (state["config"] if state else load_config())
    if state and cfg != state["config"]:
        parser.error("Configuration differs from the saved run")
    train(cfg, state, args.until)


if __name__ == "__main__":
    main()
