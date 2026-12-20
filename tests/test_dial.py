import json

import pytest
import torch
from PIL import Image

import infer
import scripts.select_best as selector
from src.clock_recognition import dial
from src.clock_recognition.dataset import ClockDataset
from src.clock_recognition.engine import metadata
from src.clock_recognition.utils import ROOT, load_config


def test_center_and_margin(monkeypatch):
    image = Image.new("RGB", (500, 300))
    assert dial.locate(image) == ((100, 0, 400, 300), None)
    monkeypatch.setattr(dial, "detect", lambda gray: (180, 120, 50))
    assert dial.locate(image)[0] == (118, 58, 242, 182)


def test_worker_boxes_survive_shuffle(tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text("image_id,hour,minute\na.png,12,09\nb.png,1,11\n", encoding="utf-8")
    Image.new("RGB", (300, 200), "red").save(tmp_path / "a.png")
    Image.new("RGB", (200, 300), "blue").save(tmp_path / "b.png")
    ds = ClockDataset(labels, tmp_path, dial_crop=True)
    loader = torch.utils.data.DataLoader(ds, num_workers=2, persistent_workers=True,
                                         sampler=[0, 1, 1, 0])
    output = [x for x, _, _ in loader]
    assert ds.boxes.tolist() == [[50, 0, 250, 200], [0, 50, 200, 250]]
    assert torch.equal(output[0], output[3]) and torch.equal(output[1], output[2])


def test_predictor_matches_dataset(tmp_path, monkeypatch):
    cfg = load_config(ROOT / "configs/b2_crop.yaml")
    cfg["training"]["device"] = "cpu"
    checkpoint = tmp_path / "fixture.pth"
    payload = dict(config=cfg, model={}, **metadata(cfg))
    torch.save(payload, checkpoint)
    labels = tmp_path / "labels.csv"
    labels.write_text("image_id,hour,minute\na.png,12,09\n", encoding="utf-8")
    image = Image.new("RGB", (400, 320), "blue")
    image.paste("white", (20, 20, 132, 132))
    image.save(tmp_path / "a.png")
    monkeypatch.setattr(dial, "detect", lambda gray: (76, 76, 45))
    ds = ClockDataset(labels, tmp_path, dial_crop=True)
    expected = ds[0][0]
    assert ds.boxes.is_shared()
    assert ds.boxes[0].tolist() == [20, 20, 132, 132]
    assert torch.equal(ds[0][0], expected)
    assert not torch.equal(expected, ClockDataset(labels, tmp_path)[0][0])

    class Probe(torch.nn.Module):
        def forward(self, x):
            assert torch.equal(x[0], expected)
            return torch.zeros(1, 12), torch.zeros(1, 60)

    monkeypatch.setattr(infer, "make_model", lambda *args: Probe())
    assert infer.load_predictor(checkpoint)([tmp_path / "a.png"]) == ["12:00"]
    payload["preprocess"]["dial_crop"]["version"] = "unknown"
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="preprocess"):
        infer.load_predictor(checkpoint)


def test_acceptance_requires_full_batch_and_valid_times(tmp_path, monkeypatch):
    folder = tmp_path / "b2_crop"
    folder.mkdir()
    (folder / "best.pth").write_bytes(b"test")
    monkeypatch.setattr(selector, "WEIGHTS", tmp_path)
    monkeypatch.setattr(selector, "RESULTS", tmp_path)
    files = {}
    monkeypatch.setattr(selector, "scan_images", lambda root: files)
    with pytest.raises(ValueError, match="300"):
        selector.verify_crop("b2_crop")
    files.update({f"{i}.jpg": None for i in range(300)})
    monkeypatch.setattr(infer, "load_predictor", lambda path: lambda paths: ["00:00"] * len(paths))
    with pytest.raises(ValueError, match="pred_time"):
        selector.verify_crop("b2_crop")
    report = folder / "crop_acceptance.json"
    assert not report.exists()
    monkeypatch.setattr(infer, "load_predictor", lambda path: lambda paths: ["12:00"] * len(paths))
    selector.verify_crop("b2_crop")
    assert json.loads(report.read_text())["images"] == 300
