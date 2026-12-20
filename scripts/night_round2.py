"""Run a finite second-round queue, validating each run before selection."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.engine import save_json
from validate_csv import check_csv, scan_images

ORDER = ("b1", "b2_crop", "b2", "b3")
DEADLINE = datetime(2026, 12, 24, tzinfo=timezone(timedelta(hours=8)))
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "checkpoints"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args):
    print(datetime.now().isoformat(timespec="seconds"), *args, flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=ROOT, check=True)


def validate_history(name, report):
    cfg = report["config"]["training"]
    n = cfg["epochs"]
    if (cfg["run"] != name or not cfg["merged"] or not report["complete"]
            or report["epochs_completed"] != n or len(report["history"]) != n
            or report["best"] not in report["history"]):
        raise ValueError(f"Incomplete run: {name}")
    for i, row in enumerate(report["history"], 1):
        if row["epoch"] != i or [row[s]["samples"] for s in ("train", "val", "val2")] != [10850, 1082, 525]:
            raise ValueError(f"Unexpected counts in {name} epoch {i}")


def verify_evaluation(report, split, metrics):
    best = report["best"]
    if metrics["epoch"] != best["epoch"] or metrics["split"] != split or metrics["training_overlap"]:
        raise ValueError(f"Incorrect evaluation source for {split}")
    for k in ("samples", "hour_acc", "minute_acc", "exact", "within_5"):
        if metrics[k] != best[split][k]:
            raise ValueError(f"Evaluation mismatch for {split} {k}")


def run_group(name, already_trained=False):
    folder = RESULTS / name
    ckpt = WEIGHTS / name / "best.pth"
    summary = folder / "metrics_summary.json"
    csv_path = folder / "self_test.csv"
    receipt = folder / "night_summary.json"
    if receipt.is_file():
        record = read(receipt)
        if (record["checkpoint_sha256"] != sha(ckpt)
                or record["csv_sha256"] != sha(csv_path)):
            raise ValueError(f"Changed artifacts in {name}")
        print(f"Already verified {name}", flush=True)
        return
    if not (summary.is_file() and read(summary)["complete"]):
        if already_trained:
            raise RuntimeError(f"{name} did not finish. Retry from its checkpoint next night.")
        if datetime.now(DEADLINE.tzinfo) >= DEADLINE:
            raise RuntimeError("Second-round deadline reached")
        last = ckpt.with_name("last.pth")
        if last.is_file():
            run("train.py", "--resume", last)
        else:
            run("train.py", "--config", f"configs/{name}.yaml")
    start = perf_counter()
    report = read(summary)
    validate_history(name, report)
    digest = sha(ckpt)
    for split in ("val", "val2"):
        output = folder / f"{split}.json"
        run("evaluate.py", "--ckpt", ckpt, "--split", split, "--output", output)
        verify_evaluation(report, split, read(output))
    files = scan_images(ROOT / "self_test")
    if len(files) != 300:
        raise ValueError("Expected 300 self_test images")
    run("infer.py", "--input", "self_test", "--batch", "64", "--ckpt", ckpt,
        "--output", csv_path)
    run("validate_csv.py", "--input", "self_test", "--csv", csv_path)
    check_csv(csv_path, files)
    if digest != sha(ckpt):
        raise ValueError("Checkpoint changed during verification")
    previous = read(RESULTS / "selection.json")["selected"]
    run("scripts/select_best.py", "--round2", *ORDER[:ORDER.index(name)+1])
    selected = read(RESULTS / "selection.json")
    if sha(WEIGHTS / "best.pth") != selected["sha256"]:
        raise ValueError("Published weight mismatch")
    best = report["best"]
    record = dict(run=name, epochs=report["epochs_completed"], best_epoch=best["epoch"],
                  config=report["config"], train_seconds=sum(r["seconds"] for r in report["history"]),
                  first_epoch_seconds=report["history"][0]["seconds"],
                  verification_seconds=perf_counter() - start,
                  val1=best["val"], val2=best["val2"], train=best["train"],
                  checkpoint_sha256=digest, csv_sha256=sha(csv_path), csv_rows=len(files),
                  previous=previous, selected=selected["selected"], selected_sha256=selected["sha256"])
    save_json(receipt, record)
    print(f"ACCEPTED {name} selected={record['selected']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=ORDER, required=True)
    parser.add_argument("--require-first-complete", action="store_true")
    args = parser.parse_args()
    for key, folder in (("TEMP", "temp"), ("TMP", "temp"), ("TORCH_HOME", "torch"),
                        ("MPLCONFIGDIR", "mpl")):
        os.environ[key] = str(ROOT / "data" / folder)
    for i, name in enumerate(ORDER[:ORDER.index(args.through) + 1]):
        run_group(name, already_trained=args.require_first_complete and i == 0)


if __name__ == "__main__":
    main()
