"""Publish the best completed validation run while preserving original trials."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.engine import atomic_write, save_json

RESULTS = ROOT / "results"
WEIGHTS = ROOT / "checkpoints"
REPORTS = ("train.log", "training_curves.png", "hour_confusion.png",
           "minute_error.png", "val_diagnostics.json", "metrics_summary.json")


def copy_file(source, dest):
    with source.open("rb") as stream:
        atomic_write(dest, lambda f: shutil.copyfileobj(stream, f))


def load_summary(folder):
    return json.loads((folder / "metrics_summary.json").read_text(encoding="utf-8"))


def publish(runs):
    if any(not name.isidentifier() for name in runs):
        raise ValueError("Invalid experiment name")
    if not (WEIGHTS / "baseline/last.pth").exists():
        baseline = load_summary(RESULTS)
        if baseline["config"]["training"]["run"] != "baseline" or not baseline["complete"]:
            raise ValueError("Finish the baseline before selection")
        for name in REPORTS:
            copy_file(RESULTS / name, RESULTS / "baseline" / name)
        baseline["best_path"] = "checkpoints/baseline/best.pth"
        save_json(RESULTS / "baseline/metrics_summary.json", baseline)
        for name in ("best.pth", "last.pth"):
            copy_file(WEIGHTS / name, WEIGHTS / "baseline" / name)
    trials = {}
    hashes = None
    for run in runs:
        report = load_summary(RESULTS / run)
        model = torch.load(WEIGHTS / run / "best.pth", map_location="cpu", weights_only=True)
        last = torch.load(WEIGHTS / run / "last.pth", map_location="cpu", weights_only=True, mmap=True)
        if hashes is None:
            hashes = model["manifest_hashes"]
        if (not report["complete"] or model["manifest_hashes"] != hashes
                or report["config"]["training"]["run"] != run
                or report["config"] != model["config"] or report["best"]["epoch"] != model["epoch"]
                or model["val"] != report["best"]["val"] or last["history"] != report["history"]
                or any(r["val"]["samples"] != 1082 for r in report["history"])
                or model["val"]["exact"] != max(r["val"]["exact"] for r in report["history"])):
            raise ValueError(f"Inconsistent or incomplete experiment: {run}")
        trials[run] = report["best"]["val"]["exact"]
        del last, model
    winner = max(trials, key=trials.get)
    for name in ("best.pth", "last.pth"):
        copy_file(WEIGHTS / winner / name, WEIGHTS / name)
    for name in REPORTS:
        copy_file(RESULTS / winner / name, RESULTS / name)
    digest = hashlib.sha256((WEIGHTS / "best.pth").read_bytes()).hexdigest()
    selection = dict(val_exact=trials, selected=winner, sha256=digest)
    save_json(RESULTS / "selection.json", selection)
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Completed experiments in tie-break order")
    publish(parser.parse_args().runs)
