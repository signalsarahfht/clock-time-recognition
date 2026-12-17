"""CPU model contract, exact ImageNet state and seeded worker tests."""

import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clock_recognition.losses import ClockLoss, build_loss, minute_class_weights
from clock_recognition.model import BACKBONES, TORCH_HUB, ClockModel, parameter_counts
from clock_recognition.utils import load_config, make_loader, seed_everything


@pytest.fixture(autouse=True)
def deterministic_cpu():
    old = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(4)
    seed_everything(42)
    yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(old)


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("size", [128, 224])
def test_shapes_and_gradients(backbone, size):
    model = ClockModel(backbone, pretrained=False)
    assert model.hour_head.out_features == 12 and model.minute_head.out_features == 60
    a, b = model(torch.randn(2, 3, size, size))
    assert a.shape == (2, 12) and b.shape == (2, 60)
    loss = ClockLoss()(a, b, torch.tensor([0, 11]), torch.tensor([0, 59]))
    loss.backward()
    for p in (model.hour_head.weight, model.minute_head.weight, next(model.backbone.parameters())):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    total, trainable = parameter_counts(model)
    assert total == trainable
    if backbone == "resnet18":
        assert total == 11_213_448


@pytest.mark.parametrize("name", BACKBONES)
def test_imagenet_state(name):
    model = ClockModel(name, pretrained=True)
    file = TORCH_HUB / "checkpoints" / BACKBONES[name][1].url.rsplit("/", 1)[-1]
    assert hashlib.sha256(file.read_bytes()).hexdigest().startswith(file.stem.split("-")[-1])
    reference = torch.load(file, weights_only=True, map_location="cpu")
    state = model.backbone.state_dict()
    expected = {k for k in reference if not k.startswith(("fc.", "classifier."))}
    # Early ResNet checkpoints predate BN's num_batches_tracked buffer.
    assert expected <= set(state)
    for key in set(state) - expected:
        assert key.endswith(".num_batches_tracked") and state[key].item() == 0
    for key in expected:
        assert torch.equal(state[key], reference[key]), key
    for head in (model.hour_head, model.minute_head):
        assert torch.count_nonzero(head.bias) == 0
        assert head.weight.std().item() == pytest.approx(head.in_features ** -0.5, rel=0.1)


def test_loss_coefficients_and_minute_weights():
    a, b = torch.randn(3, 12), torch.randn(3, 60)
    h, m = torch.tensor([0, 1, 11]), torch.tensor([0, 0, 59])
    samples = list(zip(["a", "b", "c"], h.tolist(), m.tolist()))
    config = load_config()["loss"]
    assert config["balance_minutes"] is False
    expected = F.cross_entropy(a, h) + F.cross_entropy(b, m)
    torch.testing.assert_close(build_loss(config, samples)(a, b, h, m), expected)
    config.update(hour_weight=0.7, minute_weight=1.5, balance_minutes=True)
    weights = minute_class_weights(m.tolist(), power=0.5)
    assert weights[0] < weights[59] and torch.isfinite(weights).all()
    weighted = 0.7 * F.cross_entropy(a, h) + 1.5 * F.cross_entropy(b, m, weight=weights)
    torch.testing.assert_close(build_loss(config, samples)(a, b, h, m), weighted)


@pytest.mark.parametrize("weights", [torch.ones(59), torch.zeros(60), torch.full((60,), float("nan"))])
def test_invalid_weights(weights):
    with pytest.raises(ValueError):
        ClockLoss(minute_weights=weights)


def test_seed_repeats_initialization_and_step():
    def trial(seed):
        seed_everything(seed)
        model = ClockModel(pretrained=False)
        x = torch.randn(2, 3, 128, 128)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        loss = ClockLoss()(*model(x), torch.tensor([0, 3]), torch.tensor([59, 5]))
        loss.backward()
        opt.step()
        return random.random(), np.random.rand(), loss.item(), model.minute_head.weight.detach()

    first, second = trial(42), trial(42)
    assert first[:3] == second[:3] and torch.equal(first[3], second[3])
    assert not torch.equal(first[3], trial(43)[3])


class RandomDataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        return index, random.random(), np.random.rand(), torch.rand(())


def test_two_workers_repeat_all_rngs():
    config = load_config()
    config["data"].update(num_workers=2, persistent_workers=False)

    def collect():
        batches = make_loader(RandomDataset(), config, shuffle=True, batch_size=2)
        return torch.cat([torch.stack(batch, dim=1) for batch in batches])

    a, b = collect(), collect()
    assert torch.equal(a, b)
    assert not torch.equal(a[:2, 1:], a[2:4, 1:])
