#!/usr/bin/env python3
"""VQC residual refinement vs classical ablation on identical cost J.

Problems: Ex1 fractional (alpha=0.5,beta=1.5), Ex2 integer (exact e^{xt}),
nonlinear manufactured (alpha=0.5,beta=1.5 and alpha=1,beta=2; exact
e^{x+t}).  Writes results/prototype/prototype.json + prototype_summary.csv.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qrpsm import optimise, problems  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "prototype"


def build(spec, cfg):
    kw = dict(n_grid=cfg["n_grid"], x_min=cfg["x_min"],
              lambda_side=cfg["lambda_side"])
    if spec["kind"] == "ex1":
        return problems.Ex1Problem(spec["alpha"], spec["beta"],
                                   M=spec["M"], **kw)
    if spec["kind"] == "ex2":
        return problems.Ex2Problem(spec["alpha"], spec["beta"], **kw)
    if spec["kind"] == "nonlinear":
        return problems.NonlinearProblem(spec["alpha"], spec["beta"],
                                         M=spec["M"], **kw)
    raise ValueError(spec)


def main():
    cfg = json.loads((ROOT / "configs" / "default.json").read_text())
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = {"config": cfg, "problems": {}}
    summary_rows = []
    for spec in cfg["problems"]:
        problem = build(spec, cfg)
        R = problem.Phi.shape[0]
        print(f"\n=== {problem.name}  (R={R} coefficients) ===")
        entry = {"spec": spec,
                 "reference_kind": (
                     "high-order series M=16 (no closed-form fractional "
                     "exact)" if spec["kind"] == "ex1" else
                     "manufactured exact (M_ref=16 series; e^{x+t} at "
                     "alpha=1,beta=2)" if spec["kind"] == "nonlinear"
                     else "exact e^{xt}")}
        classical = optimise.summarise(problem, np.ones(R))
        entry["classical_rpsm_initial"] = classical
        print(f"classical RPSM : cost={classical['cost']:.6e} "
              f"resRMS={classical['residual_rms']:.6e} "
              f"errRMS={classical['error_rms_vs_reference']:.6e}")
        runs = {}
        runs["vqc"] = optimise.train_vqc(
            problem, seed=cfg["seed"], **cfg["vqc"])
        # identical feasible box: |delta| <= 2*scale is the VQC range
        bound = 2.0 * cfg["vqc"]["scale"]
        runs["classical_adam"] = optimise.train_classical_adam(
            problem, bound=bound, **cfg["classical_adam"])
        runs["classical_lbfgsb"] = optimise.train_classical_lbfgsb(
            problem, bound=bound, **cfg["classical_lbfgsb"])
        for method, run in runs.items():
            summary = optimise.summarise(problem, run["coeffs"])
            entry[method] = {**run, "summary": summary}
            print(f"{method:16s}: cost={summary['cost']:.6e} "
                  f"resRMS={summary['residual_rms']:.6e} "
                  f"errRMS={summary['error_rms_vs_reference']:.6e} "
                  f"errMax={summary['error_max_vs_reference']:.6e} "
                  f"wall={run['wall_seconds']:.1f}s")
            summary_rows.append(dict(
                problem=problem.name, method=method,
                cost=summary["cost"], residual_rms=summary["residual_rms"],
                error_rms=summary["error_rms_vs_reference"],
                error_max=summary["error_max_vs_reference"],
                wall_seconds=run["wall_seconds"],
                coeffs=";".join(f"{c:.6f}" for c in summary["coeffs"])))
        summary_rows.append(dict(
            problem=problem.name, method="classical_rpsm_initial",
            cost=classical["cost"], residual_rms=classical["residual_rms"],
            error_rms=classical["error_rms_vs_reference"],
            error_max=classical["error_max_vs_reference"], wall_seconds=0.0,
            coeffs=";".join(["1.000000"] * R)))
        results["problems"][problem.name] = entry
    results["wall_seconds"] = time.time() - t0
    (RESULTS / "prototype.json").write_text(json.dumps(results, indent=2))
    with open(RESULTS / "prototype_summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nwrote {RESULTS}/prototype.json in "
          f"{results['wall_seconds']:.1f}s")


if __name__ == "__main__":
    main()
