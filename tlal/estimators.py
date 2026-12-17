"""Adjusted Lasso and residual weighting used in the thesis simulation."""

import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from sklearn.neighbors import KernelDensity


def _weighted_least_squares(Z, y, sample_weight=None, ridge=1e-8):
    """
    解 min sum_i w_i (y_i - Z_i b)^2.
    加很小 ridge 防止奇异。
    """
    if sample_weight is None:
        sample_weight = np.ones(len(y))
    w = np.asarray(sample_weight, dtype=float)
    w = w / np.mean(w)

    Zw = Z * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)

    A = Zw.T @ Zw + ridge * np.eye(Z.shape[1])
    b = Zw.T @ yw
    return np.linalg.solve(A, b)


def fit_adjusted_lasso(
    X,
    T,
    Y,
    lam=0.05,
    sample_weight=None,
    max_outer_iter=30,
    tol=1e-5,
    max_lasso_iter=10000,
):
    """
    拟合：
        min_{a0, alpha, beta}
        1/(2n) sum_i w_i (Y_i - a0 - alpha T_i - X_i beta)^2
        + lam ||beta||_1

    注意：alpha 不惩罚，beta 惩罚。
    返回 dict: {"intercept": ..., "alpha": ..., "beta": ...}
    """
    n, p = X.shape
    if sample_weight is None:
        sample_weight = np.ones(n)
    w = np.asarray(sample_weight, dtype=float)
    w = np.maximum(w, 1e-12)
    w = w / np.mean(w)

    # 初始化：只用 intercept + T 做加权 OLS
    Z = np.column_stack([np.ones(n), T])
    a0, alpha = _weighted_least_squares(Z, Y, sample_weight=w)
    beta = np.zeros(p)

    for _ in range(max_outer_iter):
        old = np.concatenate([[a0, alpha], beta])

        # Step 1: 给定 a0, alpha，Lasso 更新 beta
        y_for_lasso = Y - a0 - alpha * T
        lasso = Lasso(
            alpha=lam,
            fit_intercept=False,
            max_iter=max_lasso_iter,
            tol=1e-4,
        )
        lasso.fit(X, y_for_lasso, sample_weight=w)
        beta = lasso.coef_.copy()

        # Step 2: 给定 beta，OLS 更新 intercept 和 alpha
        y_for_ols = Y - X @ beta
        a0, alpha = _weighted_least_squares(Z, y_for_ols, sample_weight=w)

        new = np.concatenate([[a0, alpha], beta])
        if np.linalg.norm(new - old) <= tol * (1.0 + np.linalg.norm(old)):
            break

    return {
        "intercept": float(a0),
        "alpha": float(alpha),
        "beta": beta,
    }


def predict_model(model, X, T):
    return model["intercept"] + model["alpha"] * T + X @ model["beta"]


def residuals_model(model, X, T, Y):
    return Y - predict_model(model, X, T)


def estimate_tau(model):
    return float(model["alpha"])


# =========================================================
# 3. K-fold CV 选择 Lasso 惩罚参数
# =========================================================
def choose_lambda_cv(
    X,
    T,
    Y,
    lambda_grid,
    sample_weight=None,
    n_splits=5,
    rng_seed=123,
):
    """
    用 K-fold CV 选择 lam。
    默认用于目标域，之后各方法共用同一个 lam，以保证比较更集中在迁移机制上。
    """
    n = len(Y)
    if sample_weight is None:
        sample_weight = np.ones(n)
    sample_weight = np.asarray(sample_weight, dtype=float)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=rng_seed)

    cv_scores = []
    for lam in lambda_grid:
        fold_mse = []
        for train_idx, val_idx in kf.split(X):
            model = fit_adjusted_lasso(
                X[train_idx],
                T[train_idx],
                Y[train_idx],
                lam=lam,
                sample_weight=sample_weight[train_idx],
            )
            pred = predict_model(model, X[val_idx], T[val_idx])
            err = (Y[val_idx] - pred) ** 2
            fold_mse.append(np.average(err, weights=sample_weight[val_idx]))

        cv_scores.append(np.mean(fold_mse))

    best_idx = int(np.argmin(cv_scores))
    return float(lambda_grid[best_idx]), pd.DataFrame({
        "lambda": lambda_grid,
        "cv_mse": cv_scores
    })


# =========================================================
# 4. 核密度估计：一维残差密度
# =========================================================
def silverman_bandwidth(resid, min_bw=0.05):
    resid = np.asarray(resid, dtype=float)
    n = len(resid)
    sd = np.std(resid, ddof=1)
    if not np.isfinite(sd) or sd <= 1e-12:
        return min_bw
    bw = 1.06 * sd * (n ** (-1 / 5))
    return float(max(bw, min_bw))


def kde_log_density(train_resid, eval_resid, bandwidth=None):
    """
    一维 Gaussian KDE，返回 log density。
    """
    train_resid = np.asarray(train_resid, dtype=float).reshape(-1, 1)
    eval_resid = np.asarray(eval_resid, dtype=float).reshape(-1, 1)

    if bandwidth is None:
        bandwidth = silverman_bandwidth(train_resid.ravel())

    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
    kde.fit(train_resid)
    return kde.score_samples(eval_resid)


# =========================================================
# 5. 样本级残差重要性权重 + 源域层归一
# =========================================================
def compute_sample_level_weights(
    target,
    sources,
    target_model,
    source_models,
    gamma=6.0,
    omega_clip=(0.05, 20.0),
    pi_trim=1e-3,
):
    """
    返回：
        source_sample_weights: list，每个源域一个长度 nk 的样本权重向量
        pi: 源域层权重
        diagnostics: 诊断信息

    思路：
    1. 用目标域模型得到目标域残差分布；
    2. 用每个源域模型得到源域残差分布；
    3. 对源域样本计算 omega_i^k = f0(r_i^k) / fk(r_i^k)；
    4. 用目标域风险 + 残差密度比得分构造源域层 pi_k；
    5. 最终样本权重 = pi_k * 源域内归一化后的 omega_i^k。
    """
    X0, T0, Y0 = target
    r0 = residuals_model(target_model, X0, T0, Y0)

    # 目标域残差 KDE 带宽
    bw0 = silverman_bandwidth(r0)

    raw_omega_list = []
    omega_norm_list = []
    risks = []
    omega_scores = []
    source_resid_vars = []

    for model_k, source_k in zip(source_models, sources):
        Xk, Tk, Yk = source_k

        # 源域残差：用源域自身模型
        rk = residuals_model(model_k, Xk, Tk, Yk)
        bwk = silverman_bandwidth(rk)

        # 在源域残差点上，比较目标残差密度和源域残差密度
        log_f0 = kde_log_density(r0, rk, bandwidth=bw0)
        log_fk = kde_log_density(rk, rk, bandwidth=bwk)

        log_omega = log_f0 - log_fk
        omega = np.exp(np.clip(log_omega, -30, 30))
        omega = np.clip(omega, omega_clip[0], omega_clip[1])

        raw_omega_list.append(omega)
        omega_scores.append(float(np.mean(omega)))
        source_resid_vars.append(float(np.var(rk, ddof=1)))

        # 源域内归一化：保留样本内部差异，同时使该源域平均样本权重为 1
        omega_norm = omega / (np.mean(omega) + 1e-12)
        omega_norm_list.append(omega_norm)

        # 源域模型在目标域上的经验风险
        pred0_by_k = predict_model(model_k, X0, T0)
        risk_k = np.mean((Y0 - pred0_by_k) ** 2)
        risks.append(risk_k)

    risks = np.asarray(risks, dtype=float)
    omega_scores = np.asarray(omega_scores, dtype=float)
    source_resid_vars = np.asarray(source_resid_vars, dtype=float)

    # 风险中心化，避免指数下溢
    risk_centered = risks - np.min(risks)

    # 源域层得分：残差密度比相似性 × 目标域风险
    # 你也可以把 /sqrt(var) 加进去，这里先不加，避免过度复杂。
    domain_scores = omega_scores * np.exp(-gamma * risk_centered)

    # trimming 防止源域权重完全塌缩
    domain_scores = np.maximum(domain_scores, pi_trim)
    pi = domain_scores / np.sum(domain_scores)

    # 最终样本级权重：源域层 pi_k × 源域内样本级 omega
    source_sample_weights = []
    for k, omega_norm in enumerate(omega_norm_list):
        wk = pi[k] * omega_norm
        source_sample_weights.append(wk)

    diagnostics = {
        "risk": risks,
        "omega_score": omega_scores,
        "resid_var": source_resid_vars,
        "pi": pi,
    }

    return source_sample_weights, pi, diagnostics


# =========================================================
# 6. TLAL：样本级 KDE 权重版本
# =========================================================
def tlal_kde_sample_weight(
    target,
    sources,
    lam,
    gamma=6.0,
):
    """
    样本级残差密度比权重版本。
    """
    X0, T0, Y0 = target

    # 目标域初始模型
    target_model = fit_adjusted_lasso(X0, T0, Y0, lam=lam)

    # 各源域初始模型
    source_models = []
    for Xk, Tk, Yk in sources:
        mk = fit_adjusted_lasso(Xk, Tk, Yk, lam=lam)
        source_models.append(mk)

    # 样本级权重
    source_sample_weights, pi, diagnostics = compute_sample_level_weights(
        target=target,
        sources=sources,
        target_model=target_model,
        source_models=source_models,
        gamma=gamma,
    )

    # 带权联合估计
    X_all = [X0]
    T_all = [T0]
    Y_all = [Y0]
    W_all = [np.ones(len(Y0))]

    for wk, (Xk, Tk, Yk) in zip(source_sample_weights, sources):
        X_all.append(Xk)
        T_all.append(Tk)
        Y_all.append(Yk)

        # 保持原来源域总权重尺度：
        # 若 sum pi=1 且每个源域 omega_norm 平均为1，
        # 则第 k 源域每个样本平均权重约为 pi_k。
        W_all.append(wk)

    X_all = np.vstack(X_all)
    T_all = np.concatenate(T_all)
    Y_all = np.concatenate(Y_all)
    W_all = np.concatenate(W_all)

    final_model = fit_adjusted_lasso(
        X_all,
        T_all,
        Y_all,
        lam=lam,
        sample_weight=W_all,
    )

    return estimate_tau(final_model), pi, diagnostics


def choose_gamma_cv(
    target,
    sources,
    lam,
    gamma_grid,
    n_splits=5,
    rng_seed=123,
):
    """Choose the softmax temperature by target-domain cross validation."""
    X0, T0, Y0 = target
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=rng_seed)

    scores = []
    for gamma in gamma_grid:
        fold_mse = []
        for train_idx, val_idx in kf.split(X0):
            train_target = (X0[train_idx], T0[train_idx], Y0[train_idx])
            val_target = (X0[val_idx], T0[val_idx], Y0[val_idx])

            target_model = fit_adjusted_lasso(
                train_target[0],
                train_target[1],
                train_target[2],
                lam=lam,
            )
            source_models = [
                fit_adjusted_lasso(Xk, Tk, Yk, lam=lam)
                for Xk, Tk, Yk in sources
            ]
            source_sample_weights, _, _ = compute_sample_level_weights(
                target=train_target,
                sources=sources,
                target_model=target_model,
                source_models=source_models,
                gamma=gamma,
            )

            X_all = [train_target[0]]
            T_all = [train_target[1]]
            Y_all = [train_target[2]]
            W_all = [np.ones(len(train_target[2]))]
            for wk, (Xk, Tk, Yk) in zip(source_sample_weights, sources):
                X_all.append(Xk)
                T_all.append(Tk)
                Y_all.append(Yk)
                W_all.append(wk)

            model = fit_adjusted_lasso(
                np.vstack(X_all),
                np.concatenate(T_all),
                np.concatenate(Y_all),
                lam=lam,
                sample_weight=np.concatenate(W_all),
            )
            pred = predict_model(model, val_target[0], val_target[1])
            fold_mse.append(np.mean((val_target[2] - pred) ** 2))

        scores.append(float(np.mean(fold_mse)))

    best_idx = int(np.argmin(scores))
    return float(gamma_grid[best_idx]), pd.DataFrame({
        "gamma": gamma_grid,
        "cv_mse": scores,
    })


# =========================================================
# 7. Case-specific DGP
# =========================================================
