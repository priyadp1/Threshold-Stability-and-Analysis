import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "algo_1_greedy"
CERTIFICATES = ["band", "profile", "exact"]
ALGORITHMS = [  # (run name in algo_1_greedy/<run>_all_results.csv, label, color)
    ("standard_arborenum", "Standard", "#2a78d6"),
    ("standard_arborenum_opt", "Standard (opt)", "#8fbcef"),
    ("anytime_arborenum", "Anytime", "#eb6834"),
    ("anytime_arborenum_opt", "Anytime (opt)", "#f5b08f"),
    ("praxis", "PRAXIS", "#1baf7a"),
]


def load():
    """Return {(algo_label, certificate, dataset): n_interval_trees}."""
    data = {}
    for run, label, _ in ALGORITHMS:
        path = RESULTS_DIR / f"{run}_all_results.csv"
        if not path.exists():
            print(f"Skipping {label}: {path} not found")
            continue
        with open(path) as fh:
            for row in csv.DictReader(fh):
                data[(label, row["certificate"], row["dataset"])] = int(
                    row["n_interval_trees"])
    return data


def main():
    data = load()
    datasets = sorted({k[2] for k in data})
    x = np.arange(len(datasets))
    n = len(ALGORITHMS)
    width = 0.8 / n

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in ALGORITHMS]
    labels = [l for _, l, _ in ALGORITHMS]

    for cert in CERTIFICATES:
        fig, ax = plt.subplots(figsize=(15, 5.5))
        for i, (_, label, color) in enumerate(ALGORITHMS):
            offset = (i - (n - 1) / 2) * width
            xs, ys = [], []
            for xi, d in zip(x, datasets):
                if (label, cert, d) in data:
                    xs.append(xi + offset)
                    ys.append(data[(label, cert, d)])
            ax.bar(xs, ys, width - 0.02, color=color, linewidth=0)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 1e5)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=30, ha="right")
        ax.set_ylabel("Compressed size (# interval trees, log scale)")
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b4ae")

        fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
        fig.suptitle(f"Algorithm 1 (greedy) compression size: {cert} certificate",
                     fontsize=14, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out = ROOT / f"algo1_greedy_compression_sizes_{cert}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
