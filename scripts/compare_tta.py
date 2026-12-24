"""Validate the three-view variant and publish only a non-regressing winner."""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.publish_transfer import digest, run
from scripts.select_best import WEIGHTS, RESULTS, copy_file
from src.clock_recognition.engine import atomic_write, metadata, save_json
from src.clock_recognition.round2 import dominates
from src.clock_recognition.transfer import read
from validate_csv import check_csv, scan_images


def compare(publish=False):
    receipt = read(RESULTS / "round3/selection.json")
    name = receipt["selected"]
    if publish and "c_full" not in receipt["val_exact"]:
        raise ValueError("Complete the C-line selection before publication")
    source = WEIGHTS / name / "best.pth"
    current = WEIGHTS / "best.pth"
    original = digest(source)
    if receipt["sha256"] != original or digest(current) != original:
        raise ValueError("Candidate changed. Check round3 selection")
    out = RESULTS / "round4" / name
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(source, map_location="cpu", weights_only=True)
    baseline = tuple(state[s]["exact"] for s in ("val", "val2"))
    if list(baseline) != receipt["val_exact"][name]:
        raise ValueError("Baseline mismatch")
    for split, count in (("val",1082),("val2",525)):
        path = out / f"{split}.json"
        run("evaluate.py", "--ckpt", source.relative_to(ROOT), "--tta",
            "--split", split, "--output", path)
        stats = read(path)
        if (not stats["tta"] or stats["samples"] != count or stats["training_overlap"]
                or stats["split"] != split or stats["epoch"] != state["epoch"]):
            raise ValueError("Invalid TTA evaluation")
        state[split] = {k: stats[k] for k in state[split]}
    pair = tuple(state[s]["exact"] for s in ("val","val2"))
    passed = dominates(pair, baseline)
    variant = WEIGHTS / "round4" / name / "best.pth"
    state["config"]["tta"] = True
    state.update(metadata(state["config"]))
    atomic_write(variant, lambda f: torch.save(state, f))
    files = scan_images(ROOT / "self_test")
    if len(files) != 300:
        raise ValueError("Expected exactly 300 images")
    hashes = {}
    for label, weights in (("single",source),("tta",variant)):
        csv_path = out / f"{label}.csv"
        run("infer.py", "--input", "self_test", "--batch", "64", "--ckpt", weights, "--output", csv_path)
        run("validate_csv.py", "--input", "self_test", "--csv", csv_path)
        check_csv(csv_path, files)
        hashes[label] = digest(csv_path)
    if hashes["single"] != receipt["csv_sha256"] or digest(current) != original:
        raise ValueError("Single-view regression or candidate changed")
    result = dict(base=name, epoch=state["epoch"], single=baseline, tta=pair, eligible=passed,
                  published=publish and passed, csv_rows=300, csv_sha256=hashes,
                  base_sha256=original, tta_sha256=digest(variant))
    if publish:
        if passed:
            copy_file(variant,current)
        chosen = "tta" if passed else "single"
        run("infer.py", "--input", "self_test", "--batch", "64", "--ckpt", current,
            "--output", RESULTS / "self_test.csv")
        run("validate_csv.py", "--input", "self_test", "--csv", RESULTS / "self_test.csv")
        if digest(RESULTS / "self_test.csv") != hashes[chosen]:
            raise ValueError("Final CSV regression")
        result.update(final_sha256=digest(current), final_csv_sha256=hashes[chosen])
        save_json(RESULTS / "round4/selection.json", result)
    save_json(out / "comparison.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish",action="store_true")
    compare(p.parse_args().publish)
