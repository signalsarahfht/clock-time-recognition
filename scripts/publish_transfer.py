"""Verify the winning transfer checkpoint on raw images before publication."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.select_best import REPORTS, RESULTS, WEIGHTS, copy_file
from scripts.transfer import config
from src.clock_recognition.engine import save_json
from src.clock_recognition.round2 import scores, dominates, prefer
from src.clock_recognition.transfer import read, training_floor
from validate_csv import check_csv, scan_images

OUT = RESULTS / "round3"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose(names):
    winner = "b2_crop"
    baseline = read(RESULTS / winner / "metrics_summary.json")
    floor = scores(baseline["best"])
    trials = {winner: floor}
    reference = torch.load(WEIGHTS / winner / "best.pth", weights_only=True, map_location="cpu")
    for name in names:
        floor = training_floor(name)
        s = read(RESULTS / name / "metrics_summary.json")
        cfg = config(name)
        model = torch.load(WEIGHTS / name / "best.pth", weights_only=True, map_location="cpu")
        if (not s["complete"] or cfg != s["config"] or model["config"] != cfg
                or model["manifest_hashes"] != reference["manifest_hashes"]
                or model["epoch"] != s["best"]["epoch"] or tuple(model["floor"]) != floor
                or model["val"] != s["best"]["val"] or model["val2"] != s["best"]["val2"]
                or len(s["history"]) != cfg["training"]["epochs"] or s["best"] not in s["history"]
                or any(prefer(r, s["best"], floor) or
                       [r[k]["samples"] for k in ("train","val","val2")] != [10850,1082,525]
                       for r in s["history"])):
            raise ValueError(f"Incomplete or inconsistent experiment: {name}")
        trials[name] = scores(s["best"])
        if dominates(trials[name], trials[winner]):
            winner = name
    return winner, trials


def run(*args):
    print(*args, flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def verify(path, out, expected):
    out.mkdir(parents=True, exist_ok=True)
    sha = digest(path)
    for split in ("val", "val2"):
        result = out / f"{split}.json"
        run("evaluate.py", "--ckpt", path.relative_to(ROOT), "--split", split, "--output", result)
        stats = read(result)
        if stats["training_overlap"] or any(stats[k] != expected[split][k] for k in
                ("samples","hour_acc","minute_acc","exact","within_5")):
            raise ValueError(f"Re-evaluation failed for {split}")
    csv_path = out / "self_test.csv"
    files = scan_images(ROOT / "self_test")
    if len(files) != 300:
        raise ValueError("Expected 300 self_test images")
    run("infer.py", "--input", "self_test", "--ckpt", path, "--output", csv_path, "--batch", "64")
    run("validate_csv.py", "--input", "self_test", "--csv", csv_path)
    check_csv(csv_path, files)
    if digest(path) != sha:
        raise ValueError("Weights changed during verification")
    return dict(sha256=sha, csv_sha256=digest(csv_path), csv_rows=len(files))


def publish(full):
    names = ["c_real", "c_pilot"] + (["c_full"] if full else [])
    winner, trials = choose(names)
    print(winner, trials, flush=True)
    target = WEIGHTS / winner / "best.pth"
    current = WEIGHTS / "best.pth"
    receipt = OUT / "selection.json"
    if receipt.exists():
        old = read(receipt)
        if old["sha256"] != digest(current) or not (winner == old["selected"] or
                dominates(trials[winner], old["val_exact"][old["selected"]])):
            raise ValueError("Current candidate cannot be downgraded")
    elif digest(current) != digest(WEIGHTS / "b2_crop/best.pth"):
        raise ValueError("Unexpected baseline")
    if receipt.exists() and digest(current) == digest(target):
        old["val_exact"] = trials
        save_json(receipt, old)
        return
    expected = read(RESULTS / winner / "metrics_summary.json")["best"]
    stats = verify(target, OUT / winner, expected)
    for filename in ("last.pth", "best.pth"):
        copy_file(WEIGHTS / winner / filename, WEIGHTS / filename)
    for filename in REPORTS:
        copy_file(RESULTS / winner / filename, RESULTS / filename)
    copy_file(OUT / winner / "self_test.csv", RESULTS / "self_test.csv")
    report = dict(selected=winner, epoch=expected["epoch"], val_exact=trials, **stats)
    save_json(receipt, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    publish(parser.parse_args().full)
