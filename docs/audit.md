# Research and reproduction audit

## Provenance and scope

The latest PDF located in the thesis project is the 0518-named build, modified on 22 May 2026. Its LaTeX project, thesis-era code, figures and tables were cross-checked against a second local thesis directory. The 0424 build predates the empirical chapter materials. The local source and output establish a latest recovered version. Formal submission records were unavailable.

| Evidence | Release location and role |
|---|---|
| `code/simulation_complete.py` | Byte-preserved in `legacy/`. Its design and estimators are exposed through `experiments/` and `tlal/`. |
| `code/plot_results_v2.py` | Byte-preserved historical plotting entry point. Reads `results_kde_sample.csv` and emits the v3 panels cited in chapter 4. |
| `code/empirical_nhefs_tlal_v1.py` | Byte-preserved in `legacy/`. The numerical path is exposed through `applications/`. |
| `result/results_kde_sample.csv` | Historical simulation summary in `results/historical/`. The figure is redrawn from all rows. |
| NHEFS historical tables and draws | Bytes preserved in `results/historical/`. Bootstrap draws contain method, estimate and replicate ID. No participant IDs are needed. |
| Other simulation scripts | Earlier or parallel variants. `simulation_main.py` produces `results.csv`. `simulation_fullstudy.py` varies sample size, dimension and source count and uses a different penalized fit and selection benchmark. |

The public tree includes reusable estimators, entry points, configuration, numeric tests, historical summaries, aggregate empirical diagnostics, a fresh NHEFS replay and simulation smoke results, source snapshots and a redrawn simulation figure. The release excludes the thesis and defense files, scans, signatures, author and adviser records, original datasets, record-level weight files, papers, caches and local logs. Terms for redistributing the specific NHEFS CSV were not established. The application can download the public teaching extract. The historical point estimates and aggregate results are sufficient for inspection without redistributing the data.

## Simulation

- The target estimand is the common additive treatment coefficient, equal to one by construction. Every domain has independent Bernoulli(0.5) assignment and standard normal errors. The target covariance is AR(1) with correlation 0.5 and the first ten slopes alternate between +1 and -1. The exact parameter and mean shifts are in `experiments/design.py`. Coefficient perturbations are dense in the shifted domains.
- The four estimators use the same simulated target and source draws and share the target-CV penalty. Naive pooling gives all observations equal weights. Oracle pooling receives the first $K_a$ sources, whose low-shift membership is known from the simulation design. This membership provides extra information. Oracle excludes higher-shift sources even when their slopes match, so it need not have minimum MSE.
- Ordinary Lasso penalizes covariates only. The earlier chapter 3 Markdown drafts describe SURE and iterative reweighting. Neither Adaptive Lasso's coefficient-specific penalty nor a SURE correction enters either recovered final analysis. Simulation domain scores use target prediction errors and an exponential decay controlled by $\gamma$. The code additionally floors scores at 0.001 before normalization and floors KDE bandwidths at 0.05.
- Within each gamma fold the target pilot, density ratios and domain risks use training rows. Lambda is selected on all target folds first and then reused in gamma CV. This procedure tunes the estimator and does not provide an independent performance estimate for the selected hyperparameters. Reported MSE uses the externally known truth. Residual densities use in-sample residuals and source KDE denominators include the evaluated point.
- Source weights have mean approximately $\pi_k$ within source $k$. The source's aggregate pre-normalization weight is approximately $n_k\pi_k$. Because every simulated source has the same size, total source mass is approximately 180 while target mass is 120. Direct pooling uses source mass 1080. The comparison evaluates the full procedures, including this change in total source leverage.
- `Bias` is signed mean error, `SD` is the sample standard deviation (denominator $B-1$), and `MSE` is mean squared error around one (denominator $B$). Variance is `SD^2` and RMSE is `sqrt(MSE)`. The archived CSV satisfies $\mathrm{MSE}=\mathrm{Bias}^2+(199/200)\mathrm{SD}^2$ within $1.4\times10^{-16}$. `LambdaMean` and `GammaMean` average selected values across draws. Raw Monte Carlo draws and original package locks were unavailable.
- Seed rule is `42 + 1000*Ka + 100*int(10*tau) + replication_index`, with separate fold seeds. This yields shared seeds across cases and overlapping seed sequences between adjacent shift levels. Interpret the setting summaries as dependent; no between-setting uncertainty is inferred from the aggregate table.

## NHEFS

The complete-case analysis has 1,566 participants in domains of sizes 525, 410, 396 and 235. Outcome is `wt82_71`, treatment is `qsmk` and the fixed design uses 16 features including education, smoking and activity measures, squares and interactions. Transforms use the pooled complete cases before splitting domains, CV and bootstrap. The conditional inference implied by this workflow holds scaling fixed. This is a modest-dimensional example and the standardizer sees target validation covariates.

The released archive reveals a chapter 5 discrepancy. Source risks are reported but global clipped density ratios alone feed the empirical weighted fit. There is no gamma selection. Pooled source weights average one, while target weights are one. The empirical solver uses weighted coordinate descent and a separate KDE floor. The empirical bootstrap samples full analytic rows with replacement, re-forms age groups, reselects lambda and refits. Duplicate participants can appear in different CV folds inside a bootstrap replicate. SE uses sample SD of accepted draws and the 95% endpoints use empirical 2.5% and 97.5% quantiles. All 200 archived replicate IDs have all three methods. The historical code skips failed resamples, so new runs report the completed count.

The age split gives disjoint age ranges, so cross-age transfer depends on model extrapolation. The application uses outcome regression without propensity weighting or independent treatment-overlap diagnostics. A constant effect, conditional exchangeability, treatment positivity, consistency and a usable complete-case population are required for the target causal interpretation. The decrease in SE cannot distinguish reduced variance from bias introduced by pooling.

## Commands and files

See the [README](../README.md) for full commands. `results/historical/` contains the original simulation summary, empirical point-and-interval table, draw-level bootstrap estimates, domain counts and aggregated weight diagnostics. The run directories are ignored and are written independently of historical tables.

## Verification

See [run record](verification.md) for executed commands, environment and comparisons. A useful next study would compare TLAL to uniformly downweighted pooling at matched total source mass, quantify paired Monte Carlo uncertainty, and use nested training-only transformations with cross-fitted pilot residuals. The empirical analysis would benefit from overlap, effect-modification and missing-outcome sensitivity checks.
