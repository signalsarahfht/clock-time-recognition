import json

import pytest

from scripts import night_round2 as night


def test_history_and_scores():
    val = dict(samples=1082, hour_acc=0.5, minute_acc=0.3, exact=0.2, within_5=0.25)
    row = dict(epoch=1, train=dict(samples=10850), val=val, val2=dict(samples=525))
    report = dict(complete=True, epochs_completed=1, history=[row], best=row,
                  config=dict(training=dict(run="b1", epochs=1, merged=True)))
    night.validate_history("b1", report)
    metrics = dict(val, epoch=1, split="val", training_overlap=0)
    night.verify_evaluation(report, "val", metrics)
    metrics["exact"] = 0
    with pytest.raises(ValueError, match="exact"):
        night.verify_evaluation(report, "val", metrics)
    row["val2"]["samples"] = 524
    with pytest.raises(ValueError, match="counts"):
        night.validate_history("b1", report)


def test_incomplete_and_resume(tmp_path, monkeypatch):
    folder = tmp_path / "b1"
    folder.mkdir()
    monkeypatch.setattr(night, "RESULTS", tmp_path)
    monkeypatch.setattr(night, "WEIGHTS", tmp_path)
    monkeypatch.setattr(night, "DEADLINE", night.datetime.max.replace(tzinfo=night.timezone.utc))
    calls = []

    def stop(*args):
        calls.append(args)
        raise RuntimeError("stub")

    monkeypatch.setattr(night, "run", stop)
    (folder / "metrics_summary.json").write_text(json.dumps({"complete": False}))
    (folder / "last.pth").touch()
    with pytest.raises(RuntimeError, match="did not finish"):
        night.run_group("b1", already_trained=True)
    with pytest.raises(RuntimeError, match="stub"):
        night.run_group("b1")
    assert calls == [("train.py", "--resume", folder / "last.pth")]
