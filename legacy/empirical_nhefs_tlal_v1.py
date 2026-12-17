import os
import urllib.request

import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(__file__)
THESIS_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
DATA_DIR = os.path.join(THESIS_DIR, "data")
TABLE_DIR = os.path.join(THESIS_DIR, "table")
FIGURE_DIR = os.path.join(THESIS_DIR, "figure")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

DATA_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "master/csv/causaldata/nhefs_complete.csv"
)
DATA_PATH = os.path.join(DATA_DIR, "nhefs_complete.csv")


def download_data():
    if os.path.exists(DATA_PATH):
        return
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)


def latex_escape(s):
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def soft_threshold(x, lam):
    if x > lam:
        return x - lam
    if x < -lam:
        return x + lam
    return 0.0


def fit_adjusted_lasso(X, T, y, lam, sample_weight=None, max_iter=2000, tol=1e-7):
    n, p = X.shape
    if n == 0:
        raise ValueError("fit_adjusted_lasso received an empty sample.")

    if sample_weight is None:
        sample_weight = np.ones(n)

    w = np.asarray(sample_weight, dtype=float)
    w = np.maximum(w, 1e-10)
    w = w / (np.mean(w) + 1e-12)

    # Unpenalized initial regression for intercept and treatment coefficient.
    Z = np.column_stack([np.ones(n), T, X])
    theta = np.linalg.lstsq(
        Z[:, :2] * np.sqrt(w[:, None]),
        y * np.sqrt(w),
        rcond=None,
    )[0]
    coef = np.zeros(p)
    mu, alpha = theta

    z_norm = np.sum(w[:, None] * X * X, axis=0) / n
    z_norm = np.maximum(z_norm, 1e-12)

    for _ in range(max_iter):
        old = np.concatenate([[mu, alpha], coef])

        resid = y - X @ coef
        A = np.column_stack([np.ones(n), T])
        Aw = A * np.sqrt(w[:, None])
        bw = resid * np.sqrt(w)
        mu, alpha = np.linalg.lstsq(Aw, bw, rcond=None)[0]

        resid = y - mu - alpha * T - X @ coef
        for j in range(p):
            resid = resid + X[:, j] * coef[j]
            rho = np.sum(w * X[:, j] * resid) / n
            coef[j] = soft_threshold(rho, lam) / z_norm[j]
            resid = resid - X[:, j] * coef[j]

        new = np.concatenate([[mu, alpha], coef])
        if np.linalg.norm(new - old) <= tol * (1.0 + np.linalg.norm(old)):
            break

    return {"intercept": float(mu), "alpha": float(alpha), "beta": coef}


def predict(model, X, T):
    return model["intercept"] + model["alpha"] * T + X @ model["beta"]


def kfold_indices(n, folds=5, seed=123):
    if n < folds:
        raise ValueError(f"Sample size n={n} is smaller than folds={folds}.")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return np.array_split(idx, folds)


def choose_lambda_cv(X, T, y, grid, folds=5, seed=123, sample_weight=None):
    parts = kfold_indices(len(y), folds=folds, seed=seed)
    scores = []
    if sample_weight is None:
        sample_weight = np.ones(len(y))

    for lam in grid:
        fold_scores = []
        for val_idx in parts:
            train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
            model = fit_adjusted_lasso(
                X[train_idx],
                T[train_idx],
                y[train_idx],
                lam=lam,
                sample_weight=sample_weight[train_idx],
            )
            pred = predict(model, X[val_idx], T[val_idx])
            fold_scores.append(
                np.average((y[val_idx] - pred) ** 2, weights=sample_weight[val_idx])
            )
        scores.append(np.mean(fold_scores))

    return float(grid[int(np.argmin(scores))])


def gaussian_kde_density(train, eval_points):
    train = np.asarray(train, dtype=float)
    eval_points = np.asarray(eval_points, dtype=float)
    sd = np.std(train, ddof=1)
    bandwidth = max(1.06 * sd * (len(train) ** (-1 / 5)), 0.05)
    u = (eval_points[:, None] - train[None, :]) / bandwidth
    dens = np.exp(-0.5 * u * u).mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))
    return np.maximum(dens, 1e-12)


def prepare_design(df):
    base_cols = [
        "age",
        "sex",
        "race",
        "education",
        "smokeintensity",
        "smokeyrs",
        "wt71",
        "exercise",
        "active",
    ]
    needed = ["qsmk", "wt82_71", "school"] + base_cols
    df = df[needed].dropna().copy()

    df["edu_high"] = (df["education"] >= 3).astype(int)
    df["age2"] = df["age"] ** 2
    df["smokeintensity2"] = df["smokeintensity"] ** 2
    df["smokeyrs2"] = df["smokeyrs"] ** 2
    df["age_smokeintensity"] = df["age"] * df["smokeintensity"]
    df["wt71_smokeintensity"] = df["wt71"] * df["smokeintensity"]

    raw_x_cols = base_cols + [
        "school",
        "edu_high",
        "age2",
        "smokeintensity2",
        "smokeyrs2",
        "age_smokeintensity",
        "wt71_smokeintensity",
    ]
    std_x_cols = [f"x_{c}" for c in raw_x_cols]

    X = df[raw_x_cols].astype(float)
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)

    out = df[["qsmk", "wt82_71", "age", "sex", "edu_high"]].copy()
    out[std_x_cols] = X.to_numpy()
    return out, std_x_cols


def split_domains(df, x_cols):
    target_df = df[df["age"] >= 50].copy()
    source_defs = [
        ("age_40_49", (df["age"] >= 40) & (df["age"] < 50)),
        ("age_30_39", (df["age"] >= 30) & (df["age"] < 40)),
        ("age_lt_30", df["age"] < 30),
    ]

    def pack(d):
        return (
            d[x_cols].to_numpy(float),
            d["qsmk"].to_numpy(float),
            d["wt82_71"].to_numpy(float),
        )

    sources = []
    domain_rows = [{"domain": "target_age_ge_50", "n": len(target_df)}]
    for name, mask in source_defs:
        d = df[mask].copy()
        if len(d) >= 30:
            sources.append((name, pack(d)))
            domain_rows.append({"domain": name, "n": len(d)})

    return pack(target_df), sources, pd.DataFrame(domain_rows)


def compute_global_sample_weights(target, named_sources, lam, clip=(0.05, 20.0)):
    """Compute source-sample weights by residual-density ratio.

    The key change in v2 is global normalization across all source samples instead
    of source-wise normalization. This preserves sample-level heterogeneity while
    avoiding winner-takes-all source-domain weights.
    """
    X0, T0, y0 = target
    target_model = fit_adjusted_lasso(X0, T0, y0, lam=lam)
    r0 = y0 - predict(target_model, X0, T0)

    raw_weights = []
    risks = []
    sample_rows = []

    for source_name, (Xk, Tk, yk) in named_sources:
        model_k = fit_adjusted_lasso(Xk, Tk, yk, lam=lam)
        rk = yk - predict(model_k, Xk, Tk)

        f0 = gaussian_kde_density(r0, rk)
        fk = gaussian_kde_density(rk, rk)
        omega = np.clip(f0 / fk, clip[0], clip[1])

        raw_weights.append((source_name, omega))
        risks.append(float(np.mean((y0 - predict(model_k, X0, T0)) ** 2)))

    all_raw = np.concatenate([w for _, w in raw_weights])
    global_mean = all_raw.mean() + 1e-12

    source_sample_weights = []
    for source_name, omega in raw_weights:
        normalized = omega / global_mean
        source_sample_weights.append(normalized)
        for idx, value in enumerate(normalized):
            sample_rows.append(
                {
                    "source": source_name,
                    "source_index": idx,
                    "sample_weight": float(value),
                }
            )

    diag_rows = []
    for (source_name, (Xk, _, _)), weights, risk in zip(
        named_sources, source_sample_weights, risks
    ):
        diag_rows.append(
            {
                "source": source_name,
                "n": len(Xk),
                "mean_sample_weight": float(np.mean(weights)),
                "median_sample_weight": float(np.median(weights)),
                "p10_sample_weight": float(np.quantile(weights, 0.10)),
                "p90_sample_weight": float(np.quantile(weights, 0.90)),
                "min_sample_weight": float(np.min(weights)),
                "max_sample_weight": float(np.max(weights)),
                "target_risk": risk,
            }
        )

    return source_sample_weights, pd.DataFrame(diag_rows), pd.DataFrame(sample_rows)


def fit_sample_weighted_tlal(target, named_sources, lam):
    X0, T0, y0 = target
    source_sample_weights, weight_diag, sample_weight_rows = compute_global_sample_weights(
        target, named_sources, lam=lam
    )

    X_all = [X0]
    T_all = [T0]
    y_all = [y0]
    w_all = [np.ones(len(y0))]

    for wk, (_, (Xk, Tk, yk)) in zip(source_sample_weights, named_sources):
        X_all.append(Xk)
        T_all.append(Tk)
        y_all.append(yk)
        w_all.append(wk)

    model = fit_adjusted_lasso(
        np.vstack(X_all),
        np.concatenate(T_all),
        np.concatenate(y_all),
        lam=lam,
        sample_weight=np.concatenate(w_all),
    )
    return model, weight_diag, sample_weight_rows


def fit_all_methods(target, named_sources, lam):
    X0, T0, y0 = target
    sources = [item[1] for item in named_sources]

    target_model = fit_adjusted_lasso(X0, T0, y0, lam=lam)

    all_domains = [target] + sources
    Xn = np.vstack([d[0] for d in all_domains])
    Tn = np.concatenate([d[1] for d in all_domains])
    yn = np.concatenate([d[2] for d in all_domains])
    naive_model = fit_adjusted_lasso(Xn, Tn, yn, lam=lam)

    tlal_model, weight_diag, sample_weight_rows = fit_sample_weighted_tlal(
        target, named_sources, lam=lam
    )

    rows = [
        {"method": "Target-Only", "estimate": target_model["alpha"]},
        {"method": "Naive Pooling", "estimate": naive_model["alpha"]},
        {"method": "TL-Adjusted Lasso", "estimate": tlal_model["alpha"]},
    ]
    return pd.DataFrame(rows), weight_diag, sample_weight_rows


def bootstrap_uncertainty(df, x_cols, lambda_grid, B=200, seed=2026):
    rng = np.random.default_rng(seed)
    estimates = []
    n = len(df)

    for b in range(B):
        boot_idx = rng.integers(0, n, size=n)
        boot_df = df.iloc[boot_idx].reset_index(drop=True)

        try:
            target_b, named_sources_b, _ = split_domains(boot_df, x_cols)
            if len(target_b[2]) < 30 or len(named_sources_b) == 0:
                continue
            lam_b = choose_lambda_cv(
                target_b[0],
                target_b[1],
                target_b[2],
                lambda_grid,
                folds=5,
                seed=seed + b,
            )
            method_rows_b, _, _ = fit_all_methods(target_b, named_sources_b, lam=lam_b)
            method_rows_b["bootstrap_id"] = b
            estimates.append(method_rows_b)
        except Exception:
            continue

    if len(estimates) == 0:
        raise RuntimeError("All bootstrap replications failed.")

    boot = pd.concat(estimates, ignore_index=True)
    summary = (
        boot.groupby("method")["estimate"]
        .agg(
            bootstrap_se="std",
            ci_low=lambda x: np.quantile(x, 0.025),
            ci_high=lambda x: np.quantile(x, 0.975),
            bootstrap_B_used="count",
        )
        .reset_index()
    )
    return boot, summary


def plot_estimates_ci(result_rows, figure_dir):
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    plot_df = result_rows.copy()
    y_pos = np.arange(len(plot_df))

    x = plot_df["estimate"].to_numpy()
    xerr_low = x - plot_df["ci_low"].to_numpy()
    xerr_high = plot_df["ci_high"].to_numpy() - x

    ax.errorbar(
        x,
        y_pos,
        xerr=[xerr_low, xerr_high],
        fmt="o",
        capsize=4,
        markersize=5,
        color="#1f77b4",
        ecolor="#1f77b4",
        elinewidth=1.4,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["method"])
    ax.set_xlabel("Estimated effect on weight change (kg)")
    # ax.set_title("Treatment Effect Estimates with Bootstrap 95% CIs")
    ax.axvline(0, linewidth=0.9, color="0.45")
    ax.set_xlim(0, plot_df["ci_high"].max() + 0.35)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for xi, yi in zip(x, y_pos):
        ax.text(xi + 0.06, yi + 0.06, f"{xi:.2f}", va="center", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(figure_dir, "empirical_nhefs_estimates_ci.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_sample_weight_distribution(sample_weight_rows, figure_dir):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    source_labels = {
        "age_40_49": "40--49",
        "age_30_39": "30--39",
        "age_lt_30": "<30",
    }
    preferred_order = ["age_40_49", "age_30_39", "age_lt_30"]
    sources = [
        source for source in preferred_order
        if source in set(sample_weight_rows["source"])
    ]
    data = [
        sample_weight_rows.loc[
            sample_weight_rows["source"] == source,
            "sample_weight",
        ].to_numpy()
        for source in sources
    ]
    positions = np.arange(len(sources))

    violin = ax.violinplot(
        data,
        positions=positions,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for body, color in zip(violin["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.26)
    if "cmedians" in violin:
        violin["cmedians"].set_color("0.25")
        violin["cmedians"].set_linewidth(1.0)
    ax.boxplot(
        data,
        positions=positions,
        widths=0.18,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "white", "edgecolor": "0.15", "linewidth": 1.0},
        medianprops={"color": "0.05", "linewidth": 1.2},
        whiskerprops={"color": "0.15", "linewidth": 1.0},
        capprops={"color": "0.15", "linewidth": 1.0},
    )

    rng = np.random.default_rng(2026)
    for j, values in enumerate(data):
        jitter = rng.normal(loc=0.0, scale=0.045, size=len(values))
        ax.scatter(
            np.full(len(values), positions[j]) + jitter,
            values,
            s=8,
            alpha=0.28,
            color=colors[j],
            edgecolors="none",
        )

    ax.axhline(1.0, linewidth=1.0, linestyle="--", color="0.30")
    ax.set_xticks(positions)
    ax.set_xticklabels([source_labels.get(s, s) for s in sources])
    ax.set_xlabel("Source age group")
    ax.set_ylabel("Transfer weight")
    ax.set_ylim(0, max(2.0, sample_weight_rows["sample_weight"].max() + 0.15))
    # ax.set_title("Distribution of Transfer Weights")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(
        os.path.join(figure_dir, "empirical_nhefs_sample_weight_distribution.pdf"),
        bbox_inches="tight",
    )
    plt.close(fig)


def write_latex_results(result_rows, weight_diag, table_dir):
    with open(
        os.path.join(table_dir, "empirical_nhefs_results.tex"),
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\\begin{table}[H]\n\\centering\n")
        f.write(
            "\\caption{NHEFS 实证中不同方法的处理效应估计与不确定性}"
            "\\label{tab:nhefs_estimates}\n"
        )
        f.write("\\begin{tabular}{lccc}\\toprule\n")
        f.write("方法 & 估计值 & Bootstrap 标准误 & 95\\% 置信区间 \\\\\n")
        f.write("\\midrule\n")
        for _, row in result_rows.iterrows():
            ci = f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
            f.write(
                f"{latex_escape(row['method'])} & "
                f"{row['estimate']:.3f} & "
                f"{row['bootstrap_se']:.3f} & "
                f"{ci} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

        f.write("\\begin{table}[H]\n\\centering\n")
        f.write(
            "\\caption{NHEFS 实证中的源域迁移权重诊断}"
            "\\label{tab:nhefs_weight_diagnostics}\n"
        )
        f.write("\\begin{tabular}{lccccc}\\toprule\n")
        f.write(
            "源域 & 样本量 & 平均权重 & 中位数权重 & "
            "$P_{10}$--$P_{90}$ & 目标域风险 \\\\\n"
        )
        f.write("\\midrule\n")
        for _, row in weight_diag.iterrows():
            interval = f"[{row['p10_sample_weight']:.3f}, {row['p90_sample_weight']:.3f}]"
            f.write(
                f"\\texttt{{{latex_escape(row['source'])}}} & "
                f"{int(row['n'])} & "
                f"{row['mean_sample_weight']:.3f} & "
                f"{row['median_sample_weight']:.3f} & "
                f"{interval} & "
                f"{row['target_risk']:.3f} \\\\\n"
            )
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main():
    download_data()
    raw = pd.read_csv(DATA_PATH)
    df, x_cols = prepare_design(raw)
    target, named_sources, domain_info = split_domains(df, x_cols)

    if len(target[2]) == 0:
        raise ValueError("Target domain is empty. Check the age split.")
    if len(named_sources) == 0:
        raise ValueError("No source domain is available. Check the source split.")

    lambda_grid = np.array([0.001, 0.003, 0.01, 0.03, 0.06, 0.10])
    lam = choose_lambda_cv(target[0], target[1], target[2], lambda_grid, folds=5, seed=2026)

    method_rows, weight_diag, sample_weight_rows = fit_all_methods(target, named_sources, lam=lam)
    boot, boot_summary = bootstrap_uncertainty(df, x_cols, lambda_grid, B=200, seed=2026)

    result_rows = method_rows.merge(boot_summary, on="method", how="left")
    method_order = ["Target-Only", "Naive Pooling", "TL-Adjusted Lasso"]
    result_rows["method"] = pd.Categorical(result_rows["method"], method_order, ordered=True)
    result_rows = result_rows.sort_values("method").reset_index(drop=True)

    domain_info.to_csv(os.path.join(TABLE_DIR, "empirical_nhefs_domains.csv"), index=False)
    result_rows.to_csv(os.path.join(TABLE_DIR, "empirical_nhefs_estimates.csv"), index=False)
    weight_diag.to_csv(os.path.join(TABLE_DIR, "empirical_nhefs_weight_diagnostics.csv"), index=False)
    sample_weight_rows.to_csv(os.path.join(TABLE_DIR, "empirical_nhefs_sample_weights.csv"), index=False)
    boot.to_csv(os.path.join(TABLE_DIR, "empirical_nhefs_bootstrap.csv"), index=False)

    write_latex_results(result_rows, weight_diag, TABLE_DIR)
    plot_estimates_ci(result_rows, FIGURE_DIR)
    plot_sample_weight_distribution(sample_weight_rows, FIGURE_DIR)

    print("NHEFS TL-Adjusted Lasso empirical analysis finished.")
    print(f"lambda={lam:.4f}")
    print()
    print("Domain information:")
    print(domain_info)
    print()
    print("Treatment effect estimates with bootstrap uncertainty:")
    print(result_rows)
    print()
    print("Source diagnostics:")
    print(weight_diag)
    print()
    print("Transfer weights saved to table/empirical_nhefs_sample_weights.csv")


if __name__ == "__main__":
    main()
