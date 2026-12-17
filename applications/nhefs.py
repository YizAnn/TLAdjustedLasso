"""Reproduce the thesis NHEFS analysis from a local complete-case CSV."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from applications.nhefs_analysis import (
    bootstrap_uncertainty, choose_lambda_cv, fit_all_methods, prepare_design, split_domains,
)

DATA_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "master/csv/causaldata/nhefs_complete.csv"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/study.json").read_text())["nhefs"]
    if args.download and not args.data.exists():
        with urlopen(DATA_URL, timeout=60) as response:
            payload = response.read()
        args.data.parent.mkdir(parents=True, exist_ok=True)
        with args.data.open("xb") as output:
            output.write(payload)
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    print(f"Input SHA-256 {digest}. Historical byte match: {digest == cfg['sha256']}")
    df, columns = prepare_design(pd.read_csv(args.data))
    target, sources, domains = split_domains(df, columns)
    grid = np.array(cfg["lambda_grid"])
    lam = choose_lambda_cv(*target, grid, seed=cfg["seed"])
    points, diagnostics, _ = fit_all_methods(target, sources, lam)
    requested = cfg["bootstrap"] if args.full else 5
    boot, summary = bootstrap_uncertainty(df, columns, grid, B=requested, seed=cfg["seed"])
    result = points.merge(summary, on="method", validate="one_to_one")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("estimates", result), ("bootstrap", boot), ("domains", domains), ("weight_diagnostics", diagnostics)):
        frame.to_csv(args.out / f"{name}.csv", index=False)
    print(f"lambda={lam:g}, bootstrap replicates completed={boot.bootstrap_id.nunique()}/{requested}")
    print(result.to_string(index=False))
    if boot.bootstrap_id.nunique() != requested:
        raise SystemExit("Some bootstrap replicates failed; inspect the saved partial results.")


if __name__ == "__main__":
    main()
