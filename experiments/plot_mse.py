"""Redraw the chapter 4 MSE comparison from the complete historical table."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", type=Path, default=root / "results/historical/results_kde_sample.csv")
    parser.add_argument("--out", type=Path, default=root / "figures/simulation-mse.png")
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    methods = {
        "target": ("Target only", "#46576a", ":"),
        "naive": ("Naive pooling", "#bb4f2c", "--"),
        "oracle": ("Oracle pooling", "#247657", "-."),
        "tlal": ("TL-Adjusted Lasso", "#1655a2", "-"),
    }
    fig, axes = plt.subplots(3, 3, figsize=(10.4, 7.3), sharex=True, sharey=True)
    for row, (case, title) in enumerate(zip(sorted(data.Case.unique()), ("Coefficient shift", "Covariate mean shift", "Mixed shift"))):
        for col, count in enumerate(sorted(data.Ka.unique())):
            ax = axes[row, col]
            cell = data[(data.Case == case) & (data.Ka == count)]
            for method, (label, color, linestyle) in methods.items():
                series = cell[cell.Method == method].sort_values("tau")
                ax.plot(series.tau, series.MSE, color=color, linestyle=linestyle,
                        marker="o", markersize=3, linewidth=1.4, label=label)
            ax.set_yscale("log")
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                noun = "source" if count == 1 else "sources"
                ax.set_title(f"{count} lower-shift {noun}")
            if col == 0:
                ax.set_ylabel(f"{title}\nMSE (log scale)")
            if row == 2:
                ax.set_xlabel("Shift strength")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
