from collections import Counter

import numpy as np
import pytest
from PIL import Image

from scripts.cache_dials import cache
from scripts.transfer import config
from src.clock_recognition.dataset import ClockDataset
from src.clock_recognition.synth import SEED, angles, render, schedule
from src.clock_recognition.transfer import decision, fill_boxes


def test_plan():
    jobs = list(schedule(10000))
    assert list(schedule(30000))[:10000] == jobs
    assert Counter(j[2] for j in jobs) == {i: 166+(i<40) for i in range(60)}
    assert sum(j[3] for j in jobs) == 5000
    assert sum(j[4] for j in jobs) == 1500
    assert all(1 <= h <= 12 and 0 <= m < 60 for _, h, m, *_ in jobs)
    assert sum(h==12 and 18<=m<=42 for _,h,m,*_ in jobs) > 650
    assert sum((h==11 and m>=55) or (h==12 and m<=5) for _,h,m,*_ in jobs) > 400
    assert angles(11,59) == (359.5,354)
    assert angles(12,0) == (0,0)
    assert angles(12,30) == (15,180)


def test_pixels_and_cache(tmp_path):
    job = (8,11,55,True,False,SEED)
    img,h,m = render(job)
    assert img.size == (640,640) and (h,m) == (11,55)
    assert np.array_equal(img, render(job)[0])
    labels = tmp_path/"labels.csv"
    labels.write_text("image_id,hour,minute\na.jpg,11,55\nb.jpg,12,00\n")
    img.save(tmp_path/"a.jpg")
    Image.new("RGB",(640,512)).save(tmp_path/"b.jpg")
    ds = ClockDataset(labels,tmp_path,dial_crop=True)
    cache(labels,tmp_path,1,{"b.jpg"})
    fill_boxes(ds,labels,{"b.jpg"})
    assert ds.boxes[1].tolist() == [64,0,576,512]
    uncached = ClockDataset(labels,tmp_path,dial_crop=True)
    assert ds[0][0].equal(uncached[0][0])
    with pytest.raises(ValueError):
        fill_boxes(ds,labels,set())


def test_control():
    for a,b in (("c_pre","c_real_pre"),("c_pilot","c_real")):
        left, right = config(a), config(b)
        for key in ("optimizer","loss","data","model","seed"):
            assert left[key] == right[key]
        assert left["training"]["epochs"] == right["training"]["epochs"]
        assert left["transfer"].get("count") == right["transfer"].get("count")

    def curve(x,y):
        return [dict(train=dict(samples=10850),val=dict(exact=x),val2=dict(exact=y))]*5
    assert decision(curve(.3,.2),curve(.24,.18))["expand"]
    assert not decision(curve(.2,.4),curve(.24,.18))["expand"]
    assert not decision(curve(.25,.18),curve(.24,.18))["expand"]


def test_expansion_floor(monkeypatch):
    from src.clock_recognition import transfer
    scores = dict(b2_crop=[.33,.21], c_real=[.31,.24], c_pilot=[.37,.25], c_full=[.45,.36])
    monkeypatch.setattr(transfer, "read", lambda _: {"val_exact": scores})
    assert transfer.training_floor("c_full") == (.37,.25)
