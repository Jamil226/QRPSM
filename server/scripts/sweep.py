#!/usr/bin/env python3
"""(alpha,beta) sweep: Ex1 and nonlinear manufactured, M=5.
Usage: python3 scripts/sweep.py [--quick]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import environment_info, problems, run_problem, save_json  # noqa: E402

PAIRS = [(1.0, 2.0), (0.75, 1.75), (0.5, 1.5), (0.25, 1.25)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    steps = 30 if args.quick else 200
    pairs = PAIRS[:2] if args.quick else PAIRS
    out = {"environment": environment_info(), "steps": steps, "runs": []}
    for alpha, beta in pairs:
        for make in [lambda a=alpha, b=beta: problems.Ex1Problem(a, b, M=5),
                     lambda a=alpha, b=beta: problems.NonlinearProblem(
                         a, b, M=5)]:
            print(f"\n--- sweep alpha={alpha} beta={beta} ---")
            out["runs"].append(run_problem(make(), vqc_steps=steps))
    save_json("sweep", out)


if __name__ == "__main__":
    main()
