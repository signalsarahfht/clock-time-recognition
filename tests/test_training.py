"""Boundary conditions and state restoration for the training entry points."""

import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.clock_recognition.engine import atomic_write, metadata, metrics, run_epoch
from src.clock_recognition.losses import ClockLoss, build_loss
from src.clock_recognition.plots import diagnostic_counts, save_plots
from src.clock_recognition.utils import ROOT, load_config, make_loader
from train import EpochDataset, optimizer_for


def test_weighted_ablation():
    cfg = load_config()
    cfg["training"]["run"] = "weighted"
    cfg["loss"]["balance_minutes"] = True
    assert load_config(ROOT / "configs/weighted.yaml") == cfg


def test_smoothing_ablation():
    cfg = load_config()
    cfg["training"]["run"] = "smoothing"
    cfg["loss"]["label_smoothing"] = 0.1
    assert load_config(ROOT / "configs/smoothing.yaml") == cfg
    criterion = build_loss(cfg["loss"], [])
    assert criterion.hour_ce.label_smoothing == criterion.minute_ce.label_smoothing == 0.1
    assert criterion.minute_ce.weight is None


def test_circular_boundaries():
    rows = torch.tensor([[11, 58, 0, 2], [0, 2, 11, 57], [0, 2, 11, 56],
                         [2, 17, 3, 17], [0, 0, 0, 0], [4, 59, 4, 0]])
    assert metrics(rows) == dict(samples=6, hour_acc=2/6, minute_acc=2/6, exact=1/6, within_5=3/6)
    counts = diagnostic_counts(rows)
    assert counts["minute_errors"][1] == 1
    assert counts["minute_errors"][0] == 2
    assert sum(counts["minute_errors"]) == 6
    assert counts["hour_confusion"][11][0] == 1


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Flatten(), nn.Linear(12, 4))
        self.hour_head = nn.Linear(4, 12)
        self.minute_head = nn.Linear(4, 60)

    def forward(self, x):
        x = self.backbone(x)
        return self.hour_head(x), self.minute_head(x)


def test_resume_matches_next_step_and_plots(tmp_path):
    cfg = load_config()
    cfg["data"].update(num_workers=0, batch_size=3)
    torch.manual_seed(42)
    ds = TensorDataset(torch.rand(7, 3, 2, 2), torch.arange(7), torch.arange(7))
    loader = make_loader(ds, cfg, shuffle=False)
    device = torch.device("cpu")

    def fresh():
        model = TinyModel()
        opt = optimizer_for(model, cfg)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        return model, opt, sched

    def advance(model, opt, sched):
        stats, rows = run_epoch(model, loader, ClockLoss(), cfg, device, optimizer=opt,
                                scaler=torch.amp.GradScaler("cuda", enabled=False))
        sched.step()
        return stats, rows

    model, opt, sched = fresh()
    assert sched.get_last_lr() == [0.0003, 0.003, 0.003]
    stats, rows = advance(model, opt, sched)
    assert stats["samples"] == len(ds)
    path = tmp_path / "last.pth"
    atomic_write(path, lambda f: torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                                                 scheduler=sched.state_dict(), **metadata(cfg)), f))
    advance(model, opt, sched)
    loaded = torch.load(path, weights_only=True)
    assert loaded["class_map"]["hour"][0] == 12
    other, opt2, sched2 = fresh()
    other.load_state_dict(loaded["model"])
    opt2.load_state_dict(loaded["optimizer"])
    sched2.load_state_dict(loaded["scheduler"])
    advance(other, opt2, sched2)
    assert sched2.get_last_lr() == sched.get_last_lr()
    for a, b in zip(model.parameters(), other.parameters()):
        assert torch.equal(a, b)
    save_plots(tmp_path, [dict(epoch=1, train=stats, val=stats)], rows, 1)
    for name in ["hour_confusion.png", "minute_error.png", "training_curves.png"]:
        assert (tmp_path / name).stat().st_size > 1000


def test_augmentation_seed_depends_on_epoch():
    class Noise:
        def __len__(self):
            return 10

        def __getitem__(self, i):
            return torch.rand(3)

    first = EpochDataset(Noise(), 42)
    resumed = EpochDataset(Noise(), 42)
    first.epoch[0] = 2
    assert not torch.equal(first[0], resumed[0])
    resumed.epoch[0] = 2
    assert torch.equal(first[0], resumed[0])
