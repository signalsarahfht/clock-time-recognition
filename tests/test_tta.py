import pytest
import torch
from PIL import Image
from torch.utils.data import default_collate

from src.clock_recognition import dial
from src.clock_recognition.engine import metadata, predict_logits
from src.clock_recognition.transforms import build_transforms


def test_one_localization_per_image(monkeypatch):
    calls = []
    def locate(im):
        calls.append(im.size)
        return (0, 0, 320, 320), None
    monkeypatch.setattr(dial, "locate", locate)
    transform = build_transforms(dial_crop=True, tta=True)
    im = Image.new("RGB", (320, 320), "white")
    batch = default_collate([transform(im), transform(im)])
    assert calls == [im.size, im.size]
    assert [x.shape for x in batch] == [(2,3,224,224),(2,3,256,256)]
    assert torch.equal(batch[0][0], build_transforms()(im))
    with pytest.raises(ValueError):
        build_transforms(train=True,dial_crop=True,tta=True)
    assert len(metadata(dict(data=dict(size=224,dial_crop=True),tta=True))["preprocess"]["tta"]) == 3


def test_logit_mean():
    class Probe(torch.nn.Module):
        def forward(self, x):
            pixel = x[:,0,0,0,None]
            return pixel.expand(-1,12), (pixel**2).expand(-1,60)
    model = Probe().eval()
    small = torch.zeros(2,3,224,224)
    large = torch.ones(2,3,256,256)
    large[:,:,16:240,16:240] = 5
    a,b = predict_logits(model, (small,large), "cpu", True)
    assert torch.allclose(a,torch.full((2,12),2.))
    assert torch.allclose(b,torch.full((2,60),26/3))
    with pytest.raises(ValueError):
        predict_logits(model.train(),(small,large),"cpu",False)
