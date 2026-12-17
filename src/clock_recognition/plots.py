"""Training history and validation diagnostics for the selected checkpoint."""

import numpy as np

from .engine import save_json


def diagnostic_counts(rows):
    h, m, ph, pm = rows.long().numpy().T
    matrix = np.zeros((12, 12), dtype=int)
    np.add.at(matrix, (h, ph), 1)
    d = np.abs(pm - m)
    errors = np.bincount(np.minimum(d, 60 - d), minlength=31)
    return dict(hour_confusion=matrix.tolist(), minute_errors=errors.tolist(),
                true_minutes=np.bincount(m, minlength=60).tolist(),
                predicted_minutes=np.bincount(pm, minlength=60).tolist(),
                exact_on_hour=int(((m == 0) & (pm == m) & (ph == h)).sum()),
                exact_off_hour=int(((m != 0) & (pm == m) & (ph == h)).sum()))


def save_plots(out, history, rows, best_epoch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    counts = diagnostic_counts(rows)
    save_json(out / "val_diagnostics.json", dict(epoch=best_epoch, **counts))
    epochs = [r["epoch"] for r in history]
    fields = [("loss", "Loss"), ("hour_acc", "Hour accuracy"), ("minute_acc", "Minute accuracy"),
              ("exact", "Exact match"), ("within_5", "Within 5 minutes")]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    for ax, (key, title) in zip(axes.flat, fields):
        for split, color in (("train", "#166579"), ("val", "#bc5527")):
            ax.plot(epochs, [r[split][key] for r in history], color=color, label=split, lw=2)
        ax.axvline(best_epoch, ls="--", color="#767676", lw=1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
        if key != "loss":
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False,
                        title=f"Best validation exact match at epoch {best_epoch}")
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)

    matrix = np.asarray(counts["hour_confusion"])
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    labels = ["12", *[f"{i:02d}" for i in range(1, 12)]]
    img = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set_xticks(range(12), labels)
    ax.set_yticks(range(12), labels)
    ax.set(xlabel="Predicted hour", ylabel="True hour",
           title=f"Validation hour confusion  /  epoch {best_epoch}")
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                color="white" if matrix[i, j] > .55 * matrix.max() else "#17283a", fontsize=9)
    fig.colorbar(img, ax=ax, shrink=.8, label="Images")
    fig.savefig(out / "hour_confusion.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.bar(range(31), counts["minute_errors"], color="#166579")
    ax.set(xlabel="Minute-hand circular error (minutes, ignoring hour)", ylabel="Images",
           title=f"Validation minute error  /  epoch {best_epoch}", xticks=range(0, 31, 2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "minute_error.png", dpi=150)
    plt.close(fig)
