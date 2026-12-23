"""Two-stage synthetic pretraining and matched real-only control."""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.clock_recognition.utils import load_config
from src.clock_recognition.engine import save_json
from src.clock_recognition.transfer import read, decision
from train import train


def config(name):
    plan = yaml.safe_load((ROOT / "configs/transfer.yaml").read_text(encoding="utf-8"))
    cfg = load_config(ROOT / plan["base"])
    spec = plan["stages"][name]
    cfg["training"].update(run=name, epochs=spec.pop("epochs"), budget_hours=None)
    cfg["transfer"] = spec
    return cfg


def run(name):
    cfg = config(name)
    folder = ROOT / "checkpoints" / name
    summary = ROOT / "results" / name / "metrics_summary.json"
    last = folder / "last.pth"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Configuration changed since checkpoint")
        if summary.exists() and read(summary)["complete"] and state["epoch"] == cfg["training"]["epochs"]:
            print("complete", name)
            return
    else:
        state = None
    train(cfg, state)


def pilot_report():
    results = ROOT / "results"
    curves = {}
    for name in ("c_pre", "c_pilot", "c_real_pre", "c_real"):
        summary = read(results / name / "metrics_summary.json")
        if not summary["complete"] or summary["config"] != config(name):
            raise ValueError(f"Not complete: {name}")
        rows = summary["history"]
        if any(r["train"]["samples"] != (10000 if name.endswith("pre") else 10850)
               or r["val"]["samples"] != 1082 or r["val2"]["samples"] != 525 for r in rows):
            raise ValueError("Incomplete epoch")
        curves[name] = rows
    report = decision(curves["c_pilot"], curves["c_real"])
    print(json.dumps(report))
    save_json(results / "round3/pilot.json", dict(**report, curves=curves))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, split in zip(axes, ("val", "val2")):
        for pre, ft, label in (("c_pre","c_pilot","Synthetic then real"),
                               ("c_real_pre","c_real","Real only")):
            ax.plot(range(1,9), [r[split]["exact"]*100 for r in curves[pre]+curves[ft]],
                    marker="o", linewidth=2, label=label)
        ax.axvline(3.5, color="#888888", linestyle="--")
        ax.set(title="Val 1" if split == "val" else "Val 2", xlabel="Epoch", xticks=range(1,9))
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Exact match (%)")
    fig.savefig(results / "round3/pilot.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+")
    args = parser.parse_args()
    for stage in args.stages:
        if stage == "compare":
            pilot_report()
        else:
            run(stage)
