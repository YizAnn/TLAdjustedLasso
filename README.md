# TL-Adjusted Lasso for target-domain treatment effects

[中文说明](README_CN.md) · [Research and reproduction audit](docs/audit.md)

A research codebase for a 2026 undergraduate statistics thesis at Beijing Normal University. The study asks whether related source samples can improve treatment-effect estimation when the target sample is small and its covariates are high-dimensional. In A/B testing, pre-treatment covariates can improve precision under random assignment. Reusing earlier experiments or data from other populations adds a separate question about how well their outcome relationships transfer.

## Estimator

The simulation fits an additive outcome model with a common treatment coefficient $\alpha$. Its weighted Adjusted Lasso objective is

$$
\min_{a,\alpha,\beta}
\frac{1}{2\sum_i w_i}\sum_i w_i(Y_i-a-\alpha T_i-X_i^\top\beta)^2
+\lambda\lVert\beta\rVert_1 .
$$

The intercept and treatment coefficient are unpenalized. Fit a pilot in each domain, estimate one-dimensional Gaussian KDEs on their residuals, and clip each source observation's ratio $\hat f_0(r_i^k)/\hat f_k(r_i^k)$ to $[0.05,20]$. Write $q_i^k$ for the clipped ratio and $\bar q_k$ for its source mean. The simulation uses

$$
s_k=\max\{10^{-3},\bar q_k\exp[-\gamma(R_k-\min_j R_j)]\},\qquad
w_i^k=\frac{s_k}{\sum_j s_j}\frac{q_i^k}{\bar q_k},
$$

where $R_k$ is the source pilot's outcome prediction MSE in the target training data. Target weights are one. Target-domain prediction CV chooses $\lambda$ and then $\gamma$. Weighting adds an observation-level and a domain-level adjustment to direct pooling. The NHEFS implementation uses a distinct global normalization of the density ratios.

## Historical results

![Historical MSE across coefficient, covariate mean and mixed shifts](figures/simulation-mse.png)

The figure redraws all 54 settings from the recovered thesis-era summary. At the lowest tested shift, naive pooling beats TLAL in all nine case-by-source-count settings. TLAL beats naive pooling in 15 of 18 coefficient-shift settings and 15 of 18 mixed-shift settings. When only covariate means shift and outcome slopes are shared, naive pooling beats TLAL in all 18 settings. Oracle pooling uses the true lower-shift source set. In coefficient shift with one lower-shift source at shift strength 1.2, MSE is 0.4570 for naive pooling, 0.0952 for TLAL, 0.0844 for Oracle and 0.0636 for target only. These comparisons describe the recovered simulation grid.

The NHEFS example studies weight change in kilograms after smoking cessation, targeting participants aged 50 and above. The archived estimates and the standard deviations of their 200 bootstrap draws are:

| Method | Estimate (kg) | Bootstrap SE | 95% percentile interval |
|---|---:|---:|---:|
| Target only | 2.866 | 0.716 | [1.428, 4.046] |
| Naive pooling | 3.347 | 0.457 | [2.619, 4.386] |
| Sample-weighted TLAL | 3.172 | 0.445 | [2.512, 4.271] |

A causal interpretation requires consistency, conditional exchangeability, positivity and an adequate outcome model for the complete-case target population. Borrowing across age groups further relies on outcome-model compatibility. A fresh numerical replay reproduced all 600 method-by-bootstrap estimates within 2.4e-13 kg. The estimates assume a common additive treatment coefficient. Narrower bootstrap intervals describe sampling variability under this workflow and cannot establish a reduction in confounding or transfer bias.

## Run

Use Python 3.10 and install the tested dependencies at the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m experiments.simulate --out runs/simulation-quick
python -m experiments.simulate --full --out runs/simulation-full
python -m applications.nhefs --download --data data/nhefs_complete.csv --out runs/nhefs-quick
python -m applications.nhefs --full --data data/nhefs_complete.csv --out runs/nhefs-full
python -m experiments.plot_mse
```

The quick simulation runs the first two draws of one historical setting. The full run covers 54 settings and 10,800 draws, each with repeated CV fits. For a full-size cell, add e.g. `--case Case1_param_shift --ka 1 --tau 0.2`. A simulation run writes the accumulated table after each completed cell. The NHEFS quick run uses five bootstrap draws to check the pipeline. The [verification record](docs/verification.md) gives the optional accelerated full replay and numerical tolerances. Compare the input checksum to the archived input in [study.json](configs/study.json). Data sources are the [What If textbook materials](https://miguelhernan.org/whatifbook) and the [causaldata teaching extract](https://search.r-project.org/CRAN/refmans/causaldata/html/00Index.html), downloaded as CSV from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/articles/data.html).

## References and citation

The residual KDE is inspired by RIW-TL. This implementation evaluates both densities at the source pilot residual and estimates an unpenalized treatment coefficient in a pooled adjustment model.

- Bloniarz, Liu, Zhang, Sekhon and Yu (2016), *Lasso adjustments of treatment effect estimates in randomized experiments*. [PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC4941428/)
- Lin (2013), *Agnostic notes on regression adjustments to experimental data*. [The Annals of Applied Statistics](https://doi.org/10.1214/12-AOAS583)
- Zhao et al. (2026), *Residual Importance Weighted Transfer Learning for High-dimensional Linear Regression*. [JASA](https://doi.org/10.1080/01621459.2026.2623997)
- Li, Cai and Li (2022), *Transfer Learning for High-Dimensional Linear Regression*. [JRSS B](https://academic.oup.com/jrsssb/article/84/1/149/7056104)
- Hernán and Robins (2020), *Causal Inference: What If*. [Book and data](https://miguelhernan.org/whatifbook)
- Cite this undergraduate thesis code using [CITATION.cff](CITATION.cff).
