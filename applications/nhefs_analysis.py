"""Historical NHEFS workflow, including its distinct global weighting estimator."""

import os

import numpy as np
import pandas as pd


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
