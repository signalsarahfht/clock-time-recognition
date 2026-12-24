"""Local, image-only inference on one file or a recursive directory."""

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import default_collate
from PIL import Image, ImageOps

from src.clock_recognition.engine import device_for, make_model, metadata, predict_logits
from src.clock_recognition.transforms import build_transforms
from src.clock_recognition.utils import ROOT, seed_everything
from validate_csv import HEADER, check_csv, scan_images


def format_time(h, m):
    if h not in range(12) or m not in range(60):
        raise ValueError("模型输出类别越界")
    return f"{h or 12:02d}:{m:02d}"


def load_predictor(path, tta=None):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        cfg = state["config"]
        for k, value in metadata(cfg).items():
            if state[k] != value:
                raise ValueError(f"{k} 与当前预处理或标签约定不符")
        torch.set_num_threads(cfg["cpu_threads"])
        seed_everything(cfg["seed"], cfg["deterministic"])
        device = device_for(cfg)
        model = make_model(cfg, device, state["model"]).eval()
        transform = build_transforms(train=False, size=state["preprocess"]["size"],
                                     dial_crop="dial_crop" in state["preprocess"],
                                     tta=cfg.get("tta", False) if tta is None else tta)
    except Exception as exc:
        raise ValueError(f"权重加载失败，请检查路径和模型格式 {path}（{exc}）") from exc

    @torch.inference_mode()
    def predict(paths):
        tensors = []
        for file in paths:
            try:
                with Image.open(file) as img:
                    tensors.append(transform(ImageOps.exif_transpose(img).convert("RGB")))
            except Exception as exc:
                raise ValueError(f"无法读取图片 {file}（{exc}）") from exc
        hours, minutes = predict_logits(model, default_collate(tensors), device, cfg["channels_last"])
        if not (hours.isfinite().all() and minutes.isfinite().all()):
            raise ValueError("模型输出非有限数值")
        return [format_time(h, m) for h, m in zip(hours.argmax(1).tolist(),
                                                   minutes.argmax(1).tolist(), strict=True)]
    return predict


def export(images, output, predict, batch):
    if output.suffix.lower() != ".csv":
        raise ValueError("输出文件名必须以 .csv 结尾")
    output.parent.mkdir(parents=True, exist_ok=True)
    names = list(images)
    tmp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False, mode="w",
                                      newline="", encoding="utf-8", suffix=".csv.tmp")
    try:
        with tmp:
            writer = csv.writer(tmp)
            writer.writerow(HEADER.split(","))
            for i in range(0, len(names), batch):
                ids = names[i:i + batch]
                values = predict([images[k] for k in ids])
                writer.writerows(zip(ids, values, strict=True))
        check_csv(tmp.name, images)
        os.replace(tmp.name, output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/best.pth")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None,
                        help="多尺度平均，默认遵循权重内的配置")
    args = parser.parse_args()
    if args.batch < 1 or bool(args.input) != bool(args.output):
        parser.error("批量模式需提供 --input 和 --output，单图模式仅用 --image，batch 必须为正数")
    try:
        if args.image:
            print(load_predictor(args.ckpt, args.tta)([args.image])[0])
        else:
            export(scan_images(args.input), args.output, load_predictor(args.ckpt, args.tta), args.batch)
            print(f"已写入 {args.output}")
    except (OSError, RuntimeError, ValueError, csv.Error) as exc:
        print(f"推理失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
