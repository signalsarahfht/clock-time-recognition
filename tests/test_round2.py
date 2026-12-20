import json

import pytest
import torch
from torch.utils.data import DataLoader, Subset

from src.clock_recognition.dataset import ClockDataset
from src.clock_recognition.engine import make_model, run_epoch
from src.clock_recognition.losses import build_loss
from src.clock_recognition.round2 import DATA, budget_epochs, combined, dominates, prefer
from src.clock_recognition.utils import ROOT, load_config, seed_everything
from train import EpochDataset, optimizer_for
from validate_csv import scan_images


def test_gate_and_budget():
    floor = (0.17, 0.03)
    assert dominates((0.17, 0.04), floor)
    assert not dominates((0.16, 0.9), floor)
    assert not dominates((0.9, 0.01), floor)
    assert not dominates(floor, floor)
    assert prefer({"val": {"exact": 0.17}, "val2": {"exact": 0.04}},
                  {"val": {"exact": 0.16}, "val2": {"exact": 0.9}}, floor)
    assert [budget_epochs(30, t, 8) for t in [960, 1000, 1500]] == [30, 20, 15]


@pytest.mark.parametrize("run", ["b1", "b2_crop", "b2", "b3"])
def test_real_round2_step(run):
    if not (DATA / "labels_val2.csv").exists():
        pytest.skip("Run scripts/prepare_round2.py first")
    cfg = load_config(ROOT / f"configs/{run}.yaml")
    seed_everything(cfg["seed"])
    torch.set_num_threads(4)
    d = cfg["data"]
    assert d["dial_crop"] == (run == "b2_crop")
    train1 = ClockDataset(ROOT / d["labels"], train=True, size=d["size"], strong=d["strong"],
                          dial_crop=d["dial_crop"])
    ds, val = combined(train1, d)
    assert len(ds) == 10850 and len(val) == 525
    if (ROOT / "self_test").exists():
        assert set(scan_images(ROOT / "self_test")) <= {n for n, _, _ in val.samples}
    assert cfg["training"]["merged"] and cfg["loss"]["label_smoothing"] == 0.1
    assert d["strong"] == (run == "b3")
    assert d["size"] == (224 if run.startswith("b2") else 128)
    assert cfg["optimizer"]["weight_decay"] == (0.001 if run == "b3" else 0.0001)
    device = torch.device("cpu")
    model = make_model(cfg, device)
    criterion = build_loss(cfg["loss"], ds.samples)
    opt = optimizer_for(model, cfg)
    train_batch = DataLoader(Subset(EpochDataset(ds, 42), [0, 6127, 6128, 10849]), batch_size=4)
    loss, _ = run_epoch(model, train_batch, criterion, cfg, device, optimizer=opt,
                        scaler=torch.amp.GradScaler("cuda", enabled=False))
    assert loss["samples"] == 4
    for dataset in (ClockDataset(ROOT / d["val_labels"], size=d["size"], dial_crop=d["dial_crop"]), val):
        metrics, rows = run_epoch(model, DataLoader(Subset(dataset, [0, 1]), batch_size=2),
                                  criterion, cfg, device)
        assert metrics["samples"] == 2 and rows.shape == (2, 4)


def test_dual_resume_and_selection(tmp_path, monkeypatch):
    """Use short batches to exercise real checkpoint/selection control flow."""
    import train
    import scripts.select_best as selector
    from torch import nn

    if not (DATA / "labels_val2.csv").exists():
        pytest.skip("Run scripts/prepare_round2.py first")
    class Mini(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 8))
            self.hour_head = nn.Linear(8, 12)
            self.minute_head = nn.Linear(8, 60)

        def forward(self, x):
            x = self.backbone(x)
            return self.hour_head(x), self.minute_head(x)

    def short_loader(ds, cfg, shuffle):
        return DataLoader(Subset(ds, [0, 1, len(ds) - 2, len(ds) - 1]), batch_size=4)

    real_epoch = train.run_epoch

    def short_epoch(model, loader, *args, **kwargs):
        stats, rows = real_epoch(model, loader, *args, **kwargs)
        # Supply fixture counts for the publication guard, not actual experiment results.
        stats["samples"] = len(loader.dataset.dataset)
        return stats, rows

    def make_mini(cfg, device, state=None):
        model = Mini().to(device)
        if state is not None:
            model.load_state_dict(state)
        return model

    ck, results = tmp_path / "checkpoints", tmp_path / "results"
    monkeypatch.setattr(train, "paths", lambda name: (ck / name, results / name))
    monkeypatch.setattr(train, "make_model", make_mini)
    monkeypatch.setattr(train, "make_loader", short_loader)
    monkeypatch.setattr(train, "run_epoch", short_epoch)
    monkeypatch.setattr(train, "reference", lambda: (-1, -1))
    monkeypatch.setattr(selector, "reference", lambda: (-1, -1))
    monkeypatch.setattr(selector, "WEIGHTS", ck)
    monkeypatch.setattr(selector, "RESULTS", results)
    (ck / "baseline").mkdir(parents=True)
    (ck / "baseline/last.pth").touch()
    cfg = load_config(ROOT / "configs/b2.yaml")
    cfg["training"].update(epochs=2, device="cpu")
    train.train(cfg, until=1)
    state = torch.load(ck / "b2/last.pth", weights_only=True)
    assert state["epoch"] == 1 and state["val2"]["samples"] == 525
    train.train(cfg, state)
    selector.publish(["b2"], round2=True)
    assert json.loads((results / "selection.json").read_text())["selected"] == "b2"
    assert (results / "b2/val2/minute_error.png").is_file()
