"""Run a prefix, a selected cell, or the full recovered simulation design."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.design import run_one_setting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--ka", type=int)
    parser.add_argument("--tau", type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/study.json").read_text())["simulation"]
    cases, counts, shifts = (cfg.pop(key) for key in ("cases", "Ka", "tau"))
    for name, value, choices in (("case", args.case, cases), ("ka", args.ka, counts), ("tau", args.tau, shifts)):
        if value is not None and value not in choices:
            parser.error(f"invalid {name}; choose from {choices}")
    cases = [args.case] if args.case else cases if args.full else cases[:1]
    counts = [args.ka] if args.ka else counts if args.full else counts[:1]
    shifts = [args.tau] if args.tau else shifts if args.full else shifts[:1]
    if not args.full:
        cfg["rep"] = 2
    for key in ("lambda_grid", "gamma_grid"):
        cfg[key] = np.array(cfg[key])
    args.out.mkdir(parents=True, exist_ok=True)
    frames = []
    for case in cases:
        for count in counts:
            for shift in shifts:
                frames.append(run_one_setting(case, count, [shift], **cfg))
                pending = args.out / "simulation.pending"
                pd.concat(frames, ignore_index=True).to_csv(pending, index=False)
                pending.replace(args.out / "simulation.csv")


if __name__ == "__main__":
    main()
