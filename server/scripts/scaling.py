#!/usr/bin/env python3
"""Scaling: qubits/coefficients M = 4,6,8,10,12 (Ex1 fractional) + timing
of one parameter-shift gradient vs qubit count up to 16.
Usage: python3 scripts/scaling.py [--quick]"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SEED, environment_info, problems, run_problem, save_json  # noqa: E402
from qrpsm import optimise  # noqa: E402


def gradient_timing(n_qubits, n_layers=2, repeats=3):
    import pennylane as qml
    circuit = optimise.make_circuit(n_qubits, n_layers)
    rng = np.random.default_rng(SEED)
    theta = rng.normal(1.0, 0.3, size=n_layers * n_qubits * 2 + n_qubits)
    from pennylane import numpy as pnp
    theta = pnp.array(theta, requires_grad=True)
    times = []
    for _ in range(repeats):
        t0 = time.time()
        grad = qml.grad(lambda th: sum(circuit(th)))(theta)
        times.append(time.time() - t0)
    return dict(n_qubits=n_qubits, n_params=int(theta.size),
                grad_norm=float(np.linalg.norm(np.array(grad))),
                seconds_per_gradient=times,
                mean_seconds=float(np.mean(times)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="fewer steps / smaller sizes (smoke test)")
    args = ap.parse_args()
    steps = 30 if args.quick else 200
    Ms = [4, 6] if args.quick else [4, 6, 8, 10, 12]
    out = {"environment": environment_info(), "steps": steps, "runs": [],
           "gradient_timing": []}
    for M in Ms:
        print(f"\n--- scaling M={M} qubits={M} ---")
        out["runs"].append(run_problem(
            problems.Ex1Problem(0.5, 1.5, M=M), vqc_steps=steps))
    for n in ([4, 8] if args.quick else [4, 6, 8, 10, 12, 14, 16]):
        timing = gradient_timing(n)
        print(timing)
        out["gradient_timing"].append(timing)
    save_json("scaling", out)


if __name__ == "__main__":
    main()
