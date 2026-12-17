"""Repeatable initialization for local CPU training and Windows workers."""

import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=ROOT / "configs" / "default.yaml"):
    with Path(path).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not cfg.pop("use_defaults", False):
        return cfg
    # Store the resolved configuration in checkpoints, not a reference to a YAML file.
    with (ROOT / "configs/default.yaml").open(encoding="utf-8") as stream:
        base = yaml.safe_load(stream)
    for key, value in cfg.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict) or value.keys() - base[key].keys():
                raise ValueError(f"Invalid options for {key}: {value}")
            base[key].update(value)
        else:
            base[key] = value
    return base


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(worker_id):
    # DataLoader sets a distinct torch.initial_seed() for every worker.
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(dataset, config, *, shuffle, batch_size=None):
    data = config["data"]
    workers = data["num_workers"]
    options = {}
    if workers:
        options.update(persistent_workers=data["persistent_workers"],
                       prefetch_factor=data["prefetch_factor"])
    return DataLoader(
        dataset, batch_size=batch_size or data["batch_size"], shuffle=shuffle,
        num_workers=workers, pin_memory=data["pin_memory"], worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(config["seed"]), **options,
    )
