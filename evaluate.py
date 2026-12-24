"""Evaluate a selected clock model without fitting or changing checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from src.clock_recognition.dataset import ClockDataset
from src.clock_recognition.engine import device_for, make_model, metadata, run_epoch, save_json
from src.clock_recognition.losses import ClockLoss
from src.clock_recognition.transforms import build_transforms
from src.clock_recognition.utils import ROOT, load_config, make_loader, seed_everything


def evaluate(path, split, config_path=None, tta=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in checkpoint:
        cfg = checkpoint["config"]
        cfg["loss"].setdefault("label_smoothing", 0.0)
        cfg["data"].setdefault("strong", False)
        cfg["data"].setdefault("dial_crop", False)
        cfg["training"].setdefault("merged", False)
        cfg["training"].setdefault("budget_hours", None)
        if config_path and cfg != load_config(config_path):
            raise ValueError("Configuration differs from checkpoint")
        for key, expected in metadata(cfg).items():
            if checkpoint[key] != expected:
                raise ValueError(f"Unsupported {key}")
    else:
        cfg = load_config(config_path) if config_path else load_config()
    torch.set_num_threads(cfg["cpu_threads"])
    seed_everything(cfg["seed"], cfg["deterministic"])
    device = device_for(cfg)
    model = make_model(cfg, device, checkpoint.get("model", checkpoint))
    loss = cfg["loss"]
    weights = checkpoint.get("minute_weights")
    if loss["balance_minutes"] and weights is None:
        from src.clock_recognition.losses import build_loss
        samples = ClockDataset(ROOT / cfg["data"]["labels"]).samples
        criterion = build_loss(loss, samples)
    else:
        criterion = ClockLoss(loss["hour_weight"], loss["minute_weight"], weights,
                              loss.get("label_smoothing", 0.0))
    epoch = checkpoint.get("epoch")
    del checkpoint
    manifest = ("data/processed/labels_val2.csv" if split == "val2"
                else cfg["data"][f"{split}_labels"])
    folder = ROOT / "data/processed/images/test" if split == "val2" else None
    ds = ClockDataset(ROOT / manifest, image_dir=folder, size=cfg["data"]["size"],
                      dial_crop=cfg["data"].get("dial_crop", False))
    use_tta = cfg.get("tta", False) if tta is None else tta
    if use_tta:
        ds.transform = build_transforms(size=cfg["data"]["size"], dial_crop=cfg["data"].get("dial_crop"),
                                        tta=True)
    if len(ds) != {"val": 1082, "val2": 525, "official_test": 5247}[split]:
        raise ValueError(f"Unexpected number of {split} examples")
    loader = make_loader(ds, cfg, shuffle=False)
    stats, _ = run_epoch(model, loader, criterion.to(device), cfg, device)
    overlap = 4722 if cfg["training"].get("merged") and split == "official_test" else 0
    return dict(checkpoint=str(path), epoch=epoch, split=split, training_overlap=overlap,
                tta=use_tta, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "val2", "official_test"], default="val")
    parser.add_argument("--config", type=Path, help="Configuration for a bare state dict")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    report = evaluate(args.ckpt, args.split, args.config, args.tta)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        save_json(args.output, report)


if __name__ == "__main__":
    main()
