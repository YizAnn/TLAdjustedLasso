# Reproduction record

The checks below used Windows x64, Python 3.10.11, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3, scikit-learn 1.7.2 and Matplotlib 3.10.9. Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` for the replay configuration.

## Archival checks

- The recovered PDFs have 28 pages (April build) and 31 pages (May build). Extracted cover text in both matches the LaTeX author field, university and title. The May PDF contains the empirical table with the three point estimates, standard errors and percentile intervals.
- All 216 simulation summary rows have distinct setting and method keys and satisfy the finite-sample bias–variance identity for 200 draws.
- Recomputing the standard deviation and percentile intervals from the archived NHEFS bootstrap table matches all three archived summary rows. This check uses 200 archived draws per method.
- The downloaded Rdatasets CSV matches the local input byte-for-byte. SHA-256 is recorded in `configs/study.json`.

## Fresh simulation

Command: `python -m experiments.simulate --out runs/simulation-quick`

This exercises the exact design and tuning grids for coefficient shift, one low-shift source, shift strength 0.2 and the first two replications. The fresh summary is included in `results/reproduced/simulation-quick.csv`. The MSE values for target only, naive pooling, Oracle pooling and TLAL were 0.077504, 0.031632, 0.013600 and 0.055781. The original historical script and the new entry point agreed within 1e-12 across all methods and fields on this two-draw prefix. The historical comparison uses 200 draws in each of the 54 settings.

## Tests

Run `python -m unittest discover -s tests -v` for the treatment and intercept penalty checks, weighted scale invariance, the analytic soft-threshold solution, weighting normalization, RNG repeatability and historical table identities.

## Fresh NHEFS replays

The original solver completed the download-and-quick command in the README. It selected lambda 0.06 and returned all five requested draws. The unrounded point estimates agreed with the recovered table within 2.4e-14.

For the full replay, the optional audit runner speeds up coordinate descent by precomputing the weighted Gram matrix, then compiling the same sequence of coordinate updates. It preserves the penalty, initialization, stopping tolerance, data, fold seeds and bootstrap draws. The historical solver remains the default.

```bash
python -m pip install numba==0.61.2 llvmlite==0.44.0
python -m applications.replay_nhefs --data data/nhefs_complete.csv --full --out runs/nhefs-audit
```

The accelerated run selected lambda 0.06 and completed 200/200 replicates. All 600 method-by-replicate estimates matched the archive within 2.4e-13 kg. Maximum absolute discrepancies were 2.4e-14 kg for the point estimates, 5.5e-15 kg for the bootstrap SEs and 2.4e-14 kg for the interval endpoints. The original-solver quick run and accelerated full run matched over their five common draws within 3.0e-14 kg. Fresh draws and summaries are in `results/reproduced/`.

The full simulation grid was not rerun. An attempt at its first 200-draw cell was stopped before producing a summary. Historical simulation rankings remain supported by the archived 54-cell table and the quick run establishes parity with the archived program on its two-draw prefix.
