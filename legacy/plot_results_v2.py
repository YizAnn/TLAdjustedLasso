import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(__file__)
THESIS_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
RESULT_DIR = os.path.join(THESIS_DIR, "result")
IMAGE_DIR = os.path.join(THESIS_DIR, "image")
os.makedirs(IMAGE_DIR, exist_ok=True)

METHOD_ORDER = ["target", "naive", "oracle", "tlal"]
METHOD_LABELS = {
    "target": "Target-only",
    "naive": "Naive pooling",
    "oracle": "Oracle pooling",
    "tlal": "TL-Adjusted Lasso"
}

STYLE = {
    "target": {"marker": "o", "color": "#22BDD2", "linestyle": "-",  "linewidth": 2.0, "markersize": 6},
    "naive":  {"marker": "s", "color": "#2DA248", "linestyle": "--", "linewidth": 2.0, "markersize": 6},
    "oracle": {"marker": "^", "color": "#F47F1E", "linestyle": "-.", "linewidth": 2.0, "markersize": 6},
    "tlal":   {"marker": "D", "color": "#1B78B2", "linestyle": "-",  "linewidth": 2.4, "markersize": 6.5},
}



def plot_case_panel(df, case_name):
    sub = df[df["Case"] == case_name].copy()
    Ka_values = sorted(sub["Ka"].unique())

    fig, axes = plt.subplots(1, len(Ka_values), figsize=(12, 4.2), sharey=True)
    if len(Ka_values) == 1:
        axes = [axes]

    y_min = sub["MSE"].min()
    y_max = sub["MSE"].max()
    margin = 0.05 * (y_max - y_min + 1e-8)

    for i, (ax, Ka) in enumerate(zip(axes, Ka_values)):
        sub_ka = sub[sub["Ka"] == Ka]

        for method in METHOD_ORDER:
            d = sub_ka[sub_ka["Method"] == method].sort_values("tau")
            ax.plot(
                d["tau"],
                d["MSE"],
                label=METHOD_LABELS[method],
                **STYLE[method]
            )

        ax.set_title(rf"$K_a={Ka}$", fontsize=14)
        ax.set_xlabel(r"$\tau$", fontsize=14)
        ax.set_ylim(y_min - margin, y_max + margin)
        ax.tick_params(axis='both', labelsize=13)

        if i == 0:
            ax.set_ylabel("MSE", fontsize=12)

    # 把图例放到整张图下方，避免挡住曲线
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=13,
        bbox_to_anchor=(0.5, -0.02)
    )


    fig.tight_layout(rect=[0, 0.06, 1, 0.95])

    fig.savefig(
        os.path.join(IMAGE_DIR, f"{case_name}_MSE_panel_v3.pdf"),
        bbox_inches="tight"
    )
    plt.close(fig)

def main():
    df = pd.read_csv(os.path.join(RESULT_DIR, "results_kde_sample.csv"))
    for case_name in df["Case"].unique():
        plot_case_panel(df, case_name)
    print("Plots saved to image/ directory.")

if __name__ == "__main__":
    main()