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
from src.clock_recognition.round2 import dominates, prefer, reference, scores
from validate_csv import check_csv, scan_images

RESULTS = ROOT / "results"
WEIGHTS = ROOT / "checkpoints"
REPORTS = ("train.log", "training_curves.png", "hour_confusion.png",
           "minute_error.png", "val_diagnostics.json", "metrics_summary.json")


def copy_file(source, dest):
    with source.open("rb") as stream:
        atomic_write(dest, lambda f: shutil.copyfileobj(stream, f))


def load_summary(folder):
    return json.loads((folder / "metrics_summary.json").read_text(encoding="utf-8"))


def verify_crop(run):
    """Run the real predictor before replacing any published artifacts."""
    from infer import export, load_predictor

    weights = WEIGHTS / run / "best.pth"
    output = RESULTS / run / "self_test.csv"
    files = scan_images(ROOT / "self_test")
    if len(files) != 300:
        raise ValueError("Crop publication requires 300 self_test images")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    export(files, output, load_predictor(weights), 64)
    check_csv(output, files)
    if digest != hashlib.sha256(weights.read_bytes()).hexdigest():
        raise ValueError("Checkpoint changed during self_test")
    save_json(RESULTS / run / "crop_acceptance.json", dict(
        run=run, images=len(files), checkpoint_sha256=digest,
        csv_sha256=hashlib.sha256(output.read_bytes()).hexdigest()))


def publish(runs, round2=False):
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
    if round2:
        floor = reference()
        trials["smoothing"] = floor
        winner = "smoothing"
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
                or bool(model["config"]["training"].get("merged")) != round2):
            raise ValueError(f"Inconsistent or incomplete experiment: {run}")
        if round2:
            if (tuple(model["floor"]) != floor or model["val2"] != report["best"]["val2"]
                    or any(r["val2"]["samples"] != 525 or r["train"]["samples"] != 10850
                           or prefer(r, report["best"], floor) for r in report["history"])):
                raise ValueError(f"Invalid dual validation history: {run}")
            trials[run] = scores(report["best"])
            if dominates(trials[run], trials[winner]):
                winner = run
        else:
            if model["val"]["exact"] != max(r["val"]["exact"] for r in report["history"]):
                raise ValueError(f"Invalid best epoch: {run}")
            trials[run] = report["best"]["val"]["exact"]
        del last, model
    if not round2:
        winner = max(trials, key=trials.get)
    if load_summary(RESULTS / winner)["config"]["data"].get("dial_crop"):
        verify_crop(winner)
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
    parser.add_argument("--round2", action="store_true", help="Require non-regression on val1 and val2")
    parser.add_argument("runs", nargs="+", help="Completed experiments in tie-break order")
    args = parser.parse_args()
    publish(args.runs, args.round2)
