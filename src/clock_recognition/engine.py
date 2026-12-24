"""Shared train/evaluation loop, 12-hour circular metrics and safe I/O."""

import json
import os
from pathlib import Path
from time import perf_counter

import torch

from .model import ClockModel
from .transforms import MEAN, STD


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def save_json(path, obj):
    data = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda f: f.write(data))


def metadata(cfg):
    options = {}
    if cfg.get("tta"):
        options["tta"] = ["resize224", "resize256", "center224_from256"]
    if cfg["data"].get("dial_crop", False):
        from .dial import VERSION, MARGIN
        options["dial_crop"] = dict(version=VERSION, margin=MARGIN, fallback="center_square")
    return dict(class_map={"hour": [12, *range(1, 12)], "minute": list(range(60))},
                preprocess=dict(size=cfg["data"]["size"], mode="RGB", exif_transpose=True,
                                resize="bilinear", antialias=True, mean=list(MEAN), std=list(STD),
                                **options))


def device_for(cfg):
    setting = cfg["training"]["device"]
    if setting == "auto":
        setting = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(setting)


def make_model(cfg, device, state=None):
    model = ClockModel(cfg["model"]["backbone"], pretrained=state is None and cfg["model"]["pretrained"])
    if state is not None:
        model.load_state_dict(state, strict=True)
    if cfg["channels_last"]:
        model.to(memory_format=torch.channels_last)
    return model.to(device)


def metrics(predictions):
    """N x 4 tensor of true hour/minute and predicted hour/minute classes."""
    h, m, ph, pm = predictions.long().T
    delta = ((ph - h) * 60 + pm - m).abs()
    close = torch.minimum(delta, 720 - delta) <= 5
    return dict(samples=len(h), hour_acc=int((h == ph).sum()) / len(h),
                minute_acc=int((m == pm).sum()) / len(h), exact=int((delta == 0).sum()) / len(h),
                within_5=int(close.sum()) / len(h))


def predict_logits(model, inputs, device, channels_last):
    """Single view or equal-weight logit mean, with each head kept separate."""
    def forward(x):
        x = x.to(device)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return model(x)

    if torch.is_tensor(inputs):
        return forward(inputs)
    if model.training:
        raise ValueError("TTA is inference-only")
    small, large = inputs
    if small.shape[-2:] != (224, 224) or large.shape[-2:] != (256, 256):
        raise ValueError("Unexpected TTA view size")
    outputs = [forward(x) for x in (small, large, large[:, :, 16:240, 16:240])]
    return tuple(torch.stack(head).mean(0) for head in zip(*outputs, strict=True))


def run_epoch(model, loader, criterion, cfg, device, *, optimizer=None, scaler=None, log=print):
    start = perf_counter()
    train = optimizer is not None
    model.train(train)
    amp = bool(train and device.type == "cuda" and cfg["training"]["amp"])
    predictions = []
    total_loss = 0.0
    count = 0
    with torch.set_grad_enabled(train):
        for step, (x, h, m) in enumerate(loader, 1):
            h, m = h.to(device), m.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                a, b = predict_logits(model, x, device, cfg["channels_last"])
                loss = criterion(a, b, h, m)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optimizer"]["max_norm"],
                                                error_if_nonfinite=not amp)
                scaler.step(optimizer)
                scaler.update()
            count += len(h)
            total_loss += loss.item() * len(h)
            predictions.append(torch.stack([h, m, a.argmax(1), b.argmax(1)], dim=1).cpu())
            if step % cfg["training"]["log_steps"] == 0 or step == len(loader):
                log(f"{'train' if train else 'eval'} step={step}/{len(loader)} "
                    f"n={count} loss={total_loss/count:.5f} elapsed={perf_counter()-start:.1f}s")
    if count != len(loader.dataset):
        raise RuntimeError(f"Incomplete pass: {count}/{len(loader.dataset)}")
    rows = torch.cat(predictions)
    return dict(**metrics(rows), loss=total_loss/count, seconds=perf_counter()-start), rows
