import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = "standard_arborenum"
CERTIFICATES = ["band", "profile", "exact"]
ALGORITHMS = [  # (folder, label, color)
    ("algo_1_greedy", "Greedy", "#2a78d6"),
    ("algo_1_binary_search", "Binary search", "#eb6834"),
    ("algo_1_hybrid", "Hybrid", "#1baf7a"),
    ("algo_1_optimal", "Optimal", "#eda100"),
]


def load():
    """Return {(algo_label, certificate, dataset): (n_interval_trees, proven_optimal)}."""
    data = {}
    for folder, label, _ in ALGORITHMS:
        with open(ROOT / folder / f"{RUN}_all_results.csv") as fh:
            for row in csv.DictReader(fh):
                proven = row.get("proven_optimal", "True") != "False"
                data[(label, row["certificate"], row["dataset"])] = (
                    int(row["n_interval_trees"]), proven)
    return data


def main():
    data = load()
    datasets = sorted({k[2] for k in data})
    x = np.arange(len(datasets))
    n = len(ALGORITHMS)
    width = 0.8 / n

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in ALGORITHMS]
    labels = [l for _, l, _ in ALGORITHMS]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="#9c9b96",
                                 hatch="////", edgecolor="white", linewidth=0))
    labels.append("Not proven optimal")

    for cert in CERTIFICATES:
        fig, ax = plt.subplots(figsize=(15, 5.5))
        for i, (_, label, color) in enumerate(ALGORITHMS):
            offset = (i - (n - 1) / 2) * width
            for xi, d in zip(x, datasets):
                if (label, cert, d) not in data:
                    continue
                size, proven = data[(label, cert, d)]
                ax.bar(xi + offset, size, width - 0.03, color=color,
                       hatch=None if proven else "////", edgecolor="white",
                       linewidth=0)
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
        fig.suptitle(f"Algorithm 1 compression size on standard ArborEnum: {cert} certificate",
                     fontsize=14, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out = ROOT / f"algo1_standard_compression_sizes_{cert}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
