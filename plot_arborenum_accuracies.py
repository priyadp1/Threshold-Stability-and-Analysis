import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MODES = ["standard", "anytime"]
VARIANTS = [("", "Not opt", "#2a78d6"), ("_opt", "Opt", "#eb6834")]
PATTERN = re.compile(r"^Accuracy: ([\d.]+)", re.MULTILINE)


def load_accuracies():
    """Return {(mode, variant_label): {dataset: accuracy}}."""
    accs = {}
    for mode in MODES:
        for suffix, label, _ in VARIANTS:
            folder = ROOT / f"{mode}_arborenum_results{suffix}"
            runs = {}
            for f in sorted(folder.glob("*/arborenum_results.txt")):
                m = PATTERN.search(f.read_text())
                if m:
                    runs[f.parent.name] = float(m.group(1))
            accs[(mode, label)] = runs
    return accs


def main():
    accs = load_accuracies()
    datasets = sorted({d for runs in accs.values() for d in runs})

    # CSV for a table view / further analysis
    with open(ROOT / "arborenum_accuracies.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset"] + [f"{m}_{l.replace(' ', '_').lower()}" for m in MODES for _, l, _ in VARIANTS])
        for d in datasets:
            w.writerow([d] + [accs[(m, l)].get(d, "") for m in MODES for _, l, _ in VARIANTS])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    x = np.arange(len(datasets))
    width = 0.38

    for ax, mode in zip(axes, MODES):
        for i, (_, label, color) in enumerate(VARIANTS):
            runs = accs[(mode, label)]
            vals = [runs.get(d, np.nan) for d in datasets]
            offset = (i - 0.5) * width
            ax.bar(x + offset, vals, width - 0.04, label=label, color=color)
            # mark missing runs so a gap isn't mistaken for 0 accuracy
            for xi, v in zip(x, vals):
                if np.isnan(v):
                    ax.text(xi + offset, 0.01, "n/a", ha="center", va="bottom",
                            fontsize=7, color="#52514e", rotation=90)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{mode.capitalize()} ArborEnum", fontsize=12, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=45, ha="right")
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#b5b4ae")
        ax.spines["bottom"].set_color("#b5b4ae")

    axes[0].set_ylabel("Test accuracy")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("ArborEnum accuracy by dataset: opt vs not opt", fontsize=14, x=0.01, ha="left")
    fig.tight_layout()
    out = ROOT / "arborenum_accuracies.png"
    fig.savefig(out, dpi=200)
    print(f"Saved {out} and arborenum_accuracies.csv")


if __name__ == "__main__":
    main()
