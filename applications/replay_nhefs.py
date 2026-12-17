"""Optional Gram-matrix replay of the historical NHEFS coordinate descent."""
from unittest.mock import patch

import numpy as np
from numba import njit

from applications import nhefs_analysis
from applications.nhefs import main


@njit
def sweeps(gram, rhs, cross, treatment_gram, treatment_rhs, mu_alpha, lam, max_iter, tol):
    coef = np.zeros(len(rhs))
    for _ in range(max_iter):
        old = coef.copy()
        old_unpenalized = mu_alpha.copy()
        mu_alpha = np.linalg.solve(treatment_gram, treatment_rhs - cross @ coef)
        adjusted_rhs = rhs - mu_alpha @ cross
        for j in range(len(coef)):
            partial = adjusted_rhs[j] - np.dot(gram[j], coef) + gram[j, j] * coef[j]
            denom = max(gram[j, j], 1e-12)
            coef[j] = np.sign(partial) * max(abs(partial) - lam, 0.0) / denom
        old_size = np.sqrt(np.sum(old**2) + np.sum(old_unpenalized**2))
        step = np.sqrt(np.sum((coef-old)**2) + np.sum((mu_alpha-old_unpenalized)**2))
        if step <= tol * (1.0 + old_size):
            break
    return mu_alpha, coef


def fit(X, T, y, lam, sample_weight=None, max_iter=2000, tol=1e-7):
    n = len(y)
    w = np.maximum(np.ones(n) if sample_weight is None else sample_weight, 1e-10)
    w = w / (np.mean(w) + 1e-12)
    Z = np.column_stack((np.ones(n), T))
    treatment_gram = Z.T @ (w[:, None] * Z) / n
    if np.linalg.matrix_rank(treatment_gram) < 2:
        return historical_fit(X, T, y, lam, sample_weight, max_iter, tol)
    treatment_rhs = Z.T @ (w * y) / n
    weighted_x = w[:, None] * X
    mu_alpha, coef = sweeps(
        X.T @ weighted_x / n, X.T @ (w * y) / n,
        Z.T @ weighted_x / n, treatment_gram, treatment_rhs,
        np.linalg.solve(treatment_gram, treatment_rhs), lam, max_iter, tol,
    )
    return {"intercept": float(mu_alpha[0]), "alpha": float(mu_alpha[1]), "beta": coef}


historical_fit = nhefs_analysis.fit_adjusted_lasso


if __name__ == "__main__":
    with patch.object(nhefs_analysis, "fit_adjusted_lasso", fit):
        # The replay entry point uses the historical module's CV and bootstrap.
        main()
