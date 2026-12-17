"""Data generator and Monte Carlo loop recovered from simulation_complete.py."""

import time
import numpy as np
import pandas as pd

from tlal.estimators import (
    choose_gamma_cv, choose_lambda_cv, estimate_tau, fit_adjusted_lasso,
    tlal_kde_sample_weight,
)


def generate_covariance(p, rho=0.5):
    idx = np.arange(p)
    return rho ** np.abs(np.subtract.outer(idx, idx))


def generate_beta(p, s, signal=1.0):
    beta = np.zeros(p)
    for j in range(s):
        beta[j] = signal if j % 2 == 0 else -signal
    return beta


def generate_gaussian_x(n, mu, Sigma, rng):
    return rng.multivariate_normal(mean=mu, cov=Sigma, size=n)


def generate_data(X, beta, alpha=1.0, noise_std=1.0, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n = X.shape[0]
    T = rng.binomial(1, 0.5, size=n)
    eps = rng.normal(0.0, noise_std, size=n)
    Y = alpha * T + X @ beta + eps
    return X, T, Y


# =========================================================
# 2. 不惩罚 treatment coefficient 的 Adjusted Lasso
#    模型：Y = intercept + alpha*T + X beta + eps
#    惩罚：只惩罚 beta，不惩罚 intercept 和 alpha
# =========================================================
def build_source_parameters(case_name, beta0, tau, informative, rng, p):
    mu0 = np.zeros(p)

    if case_name == "Case1_param_shift":
        # 参数漂移：只改 beta，不改 X 分布
        if informative:
            beta_k = beta0 + rng.normal(0.0, 0.20 * tau, size=p)
        else:
            beta_k = beta0 + rng.normal(0.0, 0.80 * tau, size=p)
        mu_k = mu0

    elif case_name == "Case2_cov_shift":
        # 协变量均值漂移：beta 不变，只改 X 的均值
        beta_k = beta0.copy()
        mu_k = mu0.copy()
        shift_dim = 20
        shift_size = 0.20 * tau if informative else 0.80 * tau
        mu_k[:shift_dim] = shift_size

    elif case_name == "Case3_mixed":
        # 混合漂移：beta 和 X 的均值同时变化
        if informative:
            beta_k = beta0 + rng.normal(0.0, 0.15 * tau, size=p)
            mu_k = mu0.copy()
            mu_k[:20] = 0.15 * tau
        else:
            beta_k = beta0 + rng.normal(0.0, 0.70 * tau, size=p)
            mu_k = mu0.copy()
            mu_k[:20] = 0.70 * tau

    else:
        raise ValueError(f"Unknown case_name: {case_name}")

    return beta_k, mu_k


def generate_one_rep(case_name, p, s, n0, nk, K, Ka, tau, Sigma, rng):
    beta0 = generate_beta(p, s, signal=1.0)
    mu0 = np.zeros(p)

    # target
    X0 = generate_gaussian_x(n0, mu0, Sigma, rng)
    target = generate_data(X0, beta0, alpha=1.0, noise_std=1.0, rng=rng)

    # sources
    sources = []
    for k in range(K):
        informative = (k < Ka)
        beta_k, mu_k = build_source_parameters(
            case_name=case_name,
            beta0=beta0,
            tau=tau,
            informative=informative,
            rng=rng,
            p=p,
        )
        Xk = generate_gaussian_x(nk, mu_k, Sigma, rng)
        source_k = generate_data(Xk, beta_k, alpha=1.0, noise_std=1.0, rng=rng)
        sources.append(source_k)

    return target, sources


# =========================================================
# 8. 单个 setting
# =========================================================
def fit_on_combined(domains, lam, sample_weight=None):
    X_all = np.vstack([d[0] for d in domains])
    T_all = np.concatenate([d[1] for d in domains])
    Y_all = np.concatenate([d[2] for d in domains])

    if sample_weight is None:
        sample_weight = np.ones(len(Y_all))

    model = fit_adjusted_lasso(
        X_all,
        T_all,
        Y_all,
        lam=lam,
        sample_weight=sample_weight,
    )
    return model


def run_one_setting(
    case_name,
    Ka,
    tau_list,
    rep,
    p,
    s,
    n0,
    nk,
    K,
    lambda_grid,
    gamma_grid,
    cv_folds=5,
    seed=42,
):
    Sigma = generate_covariance(p, rho=0.5)
    rows = []

    for tau in tau_list:
        start = time.time()
        estimates = {
            "target": [],
            "naive": [],
            "oracle": [],
            "tlal": [],
        }

        lambda_selected = []
        gamma_selected = []

        for r in range(rep):
            rng = np.random.default_rng(
                seed + 1000 * Ka + 100 * int(10 * tau) + r
            )

            target, sources = generate_one_rep(
                case_name=case_name,
                p=p,
                s=s,
                n0=n0,
                nk=nk,
                K=K,
                Ka=Ka,
                tau=tau,
                Sigma=Sigma,
                rng=rng,
            )

            X0, T0, Y0 = target

            # -------------------------------------------------
            # CV 选择 lambda：默认只在目标域上选，所有方法共用
            # 这样比较重点集中在迁移机制，而不是调参差异
            # -------------------------------------------------
            lam, _ = choose_lambda_cv(
                X0,
                T0,
                Y0,
                lambda_grid=lambda_grid,
                n_splits=cv_folds,
                rng_seed=seed + r,
            )
            lambda_selected.append(lam)

            gamma_hat, _ = choose_gamma_cv(
                target=target,
                sources=sources,
                lam=lam,
                gamma_grid=gamma_grid,
                n_splits=cv_folds,
                rng_seed=seed + 5000 + r,
            )
            gamma_selected.append(gamma_hat)

            # target-only
            model_t = fit_adjusted_lasso(X0, T0, Y0, lam=lam)
            estimates["target"].append(estimate_tau(model_t))

            # naive pooling
            model_n = fit_on_combined([target] + sources, lam=lam)
            estimates["naive"].append(estimate_tau(model_n))

            # oracle pooling：只用前 Ka 个 informative source
            oracle_sources = sources[:Ka]
            model_o = fit_on_combined([target] + oracle_sources, lam=lam)
            estimates["oracle"].append(estimate_tau(model_o))

            # TLAL: KDE sample-level weight
            tau_hat, pi, diag = tlal_kde_sample_weight(
                target=target,
                sources=sources,
                lam=lam,
                gamma=gamma_hat,
            )
            estimates["tlal"].append(tau_hat)

        # 汇总
        for method, arr in estimates.items():
            arr = np.array(arr, dtype=float)
            bias = np.mean(arr - 1.0)
            sd = np.std(arr, ddof=1)
            mse = np.mean((arr - 1.0) ** 2)

            rows.append({
                "Case": case_name,
                "Ka": Ka,
                "tau": tau,
                "Method": method,
                "Bias": bias,
                "SD": sd,
                "MSE": mse,
                "LambdaMean": float(np.mean(lambda_selected)),
                "GammaMean": float(np.mean(gamma_selected)),
            })

        print(
            f"{case_name}, Ka={Ka}, tau={tau} done in "
            f"{time.time() - start:.2f}s; "
            f"lambda_mean={np.mean(lambda_selected):.4f}"
        )

    return pd.DataFrame(rows)
