import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN_1 = "standard_arborenum"
RUN_2 = "anytime_arborenum"
RUN_3 = "standard_arborenum_opt"
RUN_4 = "anytime_arborenum_opt"
RUN_5 = "praxis"
all_runs = [RUN_1, RUN_2, RUN_3, RUN_4, RUN_5]
CERTIFICATES = ["band", "profile", "exact"]
ALGORITHMS = [  # (folder, label, color)
    ("algo_1_greedy", "Greedy", "#2a78d6"),
    ("algo_1_binary_search", "Binary search", "#eb6834"),
    ("algo_1_hybrid", "Hybrid", "#1baf7a"),
    # ("algo_1_optimal", "Optimal", "#eda100"),  # only has standard_arborenum results so far
]


def load():
    """Return {(run, algo_label, certificate, dataset): (runtime_seconds, proven_optimal)}."""
    data = {}
    for folder, label, _ in ALGORITHMS:
        for run in all_runs:
            with open(ROOT / folder / f"{run}_all_results.csv") as fh:
                for row in csv.DictReader(fh):
                    proven = row.get("proven_optimal", "True") != "False"
                    data[(run, label, row["certificate"], row["dataset"])] = (
                        float(row["runtime_seconds"]), proven)
    return data


def main():
    data = load()
    for run in all_runs:
        plot_run(data, run)


def plot_run(data, run):
    datasets = sorted({k[3] for k in data if k[0] == run})
    x = np.arange(len(datasets))
    n = len(ALGORITHMS)
    width = 0.8 / n

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in ALGORITHMS]
    labels = [l for _, l, _ in ALGORITHMS]

    for cert in CERTIFICATES:
        fig, ax = plt.subplots(figsize=(15, 5.5))
        for i, (_, label, color) in enumerate(ALGORITHMS):
            offset = (i - (n - 1) / 2) * width
            for xi, d in zip(x, datasets):
                if (run, label, cert, d) not in data:
                    continue
                secs, _ = data[(run, label, cert, d)]
                ax.bar(xi + offset, secs, width - 0.03, color=color, linewidth=0)
        ax.set_yscale("log")
        ax.set_ylim(5e-6, 1e4)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=30, ha="right")
        ax.set_ylabel("Runtime (s, log scale)")
        ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b4ae")

        fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
        fig.suptitle(f"Algorithm 1 runtime on {run}: {cert} certificate",
                     fontsize=14, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out = ROOT / f"algo1_{run}_runtimes_{cert}.png"
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
