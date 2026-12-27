#!/usr/bin/env python3
"""Long ablation: VQC vs classical Adam vs L-BFGS-B, identical cost J and
feasible box, all four prototype problems, more iterations.
Usage: python3 scripts/ablation_long.py [--quick]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import environment_info, problems, run_problem, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    steps = 50 if args.quick else 1000
    out = {"environment": environment_info(), "steps": steps, "runs": []}
    for make in [lambda: problems.Ex1Problem(0.5, 1.5, M=5),
                 lambda: problems.Ex2Problem(1.0, 2.0),
                 lambda: problems.NonlinearProblem(0.5, 1.5, M=5),
                 lambda: problems.NonlinearProblem(1.0, 2.0, M=5)]:
        out["runs"].append(run_problem(make(), vqc_steps=steps))
    save_json("ablation_long", out)


if __name__ == "__main__":
    main()
