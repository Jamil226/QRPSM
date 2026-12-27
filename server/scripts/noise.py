#!/usr/bin/env python3
"""Noise study on Ex2 (alpha=1,beta=2): finite shots and depolarising noise.
Usage: python3 scripts/noise.py [--quick]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import environment_info, problems, run_problem, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    steps = 30 if args.quick else 200
    out = {"environment": environment_info(), "steps": steps, "runs": []}
    configs = [dict(shots=None, noise_p=0.0),
               dict(shots=1000, noise_p=0.0),
               dict(shots=10000, noise_p=0.0),
               dict(shots=None, noise_p=0.001),
               dict(shots=None, noise_p=0.01),
               dict(shots=None, noise_p=0.05)]
    if args.quick:
        configs = configs[:2] + configs[4:5]
    for cfg in configs:
        print(f"\n--- noise config {cfg} ---")
        entry = run_problem(problems.Ex2Problem(1.0, 2.0),
                            vqc_steps=steps, classical=False, **cfg)
        entry["noise_config"] = cfg
        out["runs"].append(entry)
    save_json("noise", out)


if __name__ == "__main__":
    main()
