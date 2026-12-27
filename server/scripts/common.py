"""Shared helpers for server runs. Results go to ../results/*.json."""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Muse VM local PennyLane install, if present (harmless on server)

from qrpsm import optimise, problems  # noqa: E402,F401

RESULTS = ROOT / "results"
SEED = 20261227


def save_json(name, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"seed": SEED, **payload}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"wrote {path}")
    return path


def environment_info():
    info = {"python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__}
    for mod in ["scipy", "matplotlib", "pennylane"]:
        try:
            module = __import__(mod)
            info[mod] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            info[mod] = f"NOT AVAILABLE: {exc}"
    try:
        import subprocess
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True,
            timeout=30).stdout
    except Exception as exc:  # noqa: BLE001
        info["nvidia_smi"] = f"not available: {exc}"
    return info


def run_problem(problem, vqc_steps=200, vqc_lr=0.05, scale=0.5,
                n_layers=2, shots=None, noise_p=0.0, classical=True):
    R = problem.Phi.shape[0]
    entry = {"problem": problem.name, "n_coefficients": R,
             "classical_rpsm_initial": optimise.summarise(
                 problem, np.ones(R))}
    run = optimise.train_vqc(problem, n_layers=n_layers, steps=vqc_steps,
                             lr=vqc_lr, scale=scale, seed=SEED,
                             shots=shots, noise_p=noise_p)
    entry["vqc"] = {**run, "summary": optimise.summarise(
        problem, run["coeffs"])}
    if classical:
        bound = 2.0 * scale
        for name, fn in [
                ("classical_adam", lambda: optimise.train_classical_adam(
                    problem, steps=vqc_steps, lr=0.05, bound=bound)),
                ("classical_lbfgsb", lambda: optimise.train_classical_lbfgsb(
                    problem, maxiter=vqc_steps, bound=bound))]:
            run_c = fn()
            entry[name] = {**run_c, "summary": optimise.summarise(
                problem, run_c["coeffs"])}
    for method in ["classical_rpsm_initial", "vqc", "classical_adam",
                   "classical_lbfgsb"]:
        if method in entry:
            s = entry[method] if method == "classical_rpsm_initial" \
                else entry[method]["summary"]
            print(f"{problem.name} {method}: cost={s['cost']:.6e} "
                  f"resRMS={s['residual_rms']:.6e} "
                  f"errRMS={s['error_rms_vs_reference']:.6e}")
    return entry


def timed(fn):
    t0 = time.time()
    out = fn()
    return out, time.time() - t0
