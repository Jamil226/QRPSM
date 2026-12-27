#!/usr/bin/env python3
"""GPU production run using PennyLane lightning.gpu (cuStateVec).

Leaves the original package code, configs, seeds, and CPU results bundle
untouched. Writes all outputs under gpu_run/ and bundles them into
qrpsm-server-results-gpu.zip.

Note: depolarising-noise runs (noise_p > 0) automatically fall back to
CPU default.mixed inside qrpsm.optimise.make_circuit because
lightning.gpu is a pure statevector simulator.
"""
import json
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

GPU_ROOT = Path(__file__).resolve().parent
PKG_ROOT = GPU_ROOT.parents[0]
sys.path.insert(0, str(PKG_ROOT))

from qrpsm import optimise, problems  # noqa: E402

SEED = 20261227
DEVICE = "lightning.gpu"
RESULTS_GPU = GPU_ROOT / "results"
RESULTS_CPU = PKG_ROOT / "results"
LOGS_GPU = GPU_ROOT / "logs"


def env_info():
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "device_requested": DEVICE,
        "mixed_noise_device": "default.mixed (CPU)",
    }
    for mod in ["scipy", "matplotlib", "pennylane", "pennylane_lightning",
                "pennylane_lightning_gpu"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            info[mod] = f"NOT AVAILABLE: {exc}"
    try:
        info["nvidia_smi"] = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True,
            timeout=30).stdout
    except Exception as exc:  # noqa: BLE001
        info["nvidia_smi"] = f"not available: {exc}"
    return info


def save_json(name, payload):
    RESULTS_GPU.mkdir(parents=True, exist_ok=True)
    payload = {"seed": SEED, "device": DEVICE, **payload}
    path = RESULTS_GPU / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"wrote {path}", flush=True)
    return path


def run_problem(problem, vqc_steps=200, vqc_lr=0.05, scale=0.5,
                n_layers=2, shots=None, noise_p=0.0, classical=True):
    actual_dev = "default.mixed" if noise_p > 0 else DEVICE
    R = problem.Phi.shape[0]
    entry = {
        "problem": problem.name,
        "n_coefficients": R,
        "actual_device": actual_dev,
        "classical_rpsm_initial": optimise.summarise(problem, np.ones(R)),
    }
    run = optimise.train_vqc(
        problem, n_layers=n_layers, steps=vqc_steps, lr=vqc_lr,
        scale=scale, seed=SEED, shots=shots, noise_p=noise_p,
        device_name=DEVICE,
    )
    entry["vqc"] = {**run, "summary": optimise.summarise(problem, run["coeffs"])}
    if classical:
        bound = 2.0 * scale
        for name, fn in [
            ("classical_adam", lambda: optimise.train_classical_adam(
                problem, steps=vqc_steps, lr=0.05, bound=bound)),
            ("classical_lbfgsb", lambda: optimise.train_classical_lbfgsb(
                problem, maxiter=vqc_steps, bound=bound)),
        ]:
            run_c = fn()
            entry[name] = {**run_c,
                           "summary": optimise.summarise(problem, run_c["coeffs"])}
    for method in ["classical_rpsm_initial", "vqc", "classical_adam",
                   "classical_lbfgsb"]:
        if method in entry:
            s = (entry[method] if method == "classical_rpsm_initial"
                 else entry[method]["summary"])
            wall_s = ("" if method == "classical_rpsm_initial"
                      else f" wall={entry[method]['wall_seconds']:.3f}s")
            print(f"{problem.name} [{actual_dev}] {method}: "
                  f"cost={s['cost']:.6e} resRMS={s['residual_rms']:.6e} "
                  f"errRMS={s['error_rms_vs_reference']:.6e}{wall_s}",
                  flush=True)
    return entry


def gradient_timing(n_qubits, n_layers=2, repeats=3):
    import pennylane as qml
    from pennylane import numpy as pnp

    circuit = optimise.make_circuit(n_qubits, n_layers, device_name=DEVICE)
    rng = np.random.default_rng(SEED)
    theta = pnp.array(
        rng.normal(1.0, 0.3, size=n_layers * n_qubits * 2 + n_qubits),
        requires_grad=True,
    )
    # One warmup call to exclude CUDA context/kernel init from timing
    _ = circuit(theta)
    times = []
    for _ in range(repeats):
        t0 = time.time()
        grad = qml.grad(lambda th: sum(circuit(th)))(theta)
        times.append(time.time() - t0)
    return dict(
        n_qubits=n_qubits,
        n_params=int(theta.size),
        grad_norm=float(np.linalg.norm(np.array(grad))),
        seconds_per_gradient=times,
        mean_seconds=float(np.mean(times)),
        device=DEVICE,
    )


def run_scaling(env):
    print("\n===== scaling (GPU) =====", flush=True)
    t0 = time.time()
    out = {"environment": env, "steps": 200, "runs": [],
           "gradient_timing": [], "gradient_timing_extended": []}
    for M in [4, 6, 8, 10, 12]:
        print(f"\n--- scaling M={M} qubits={M} ---", flush=True)
        out["runs"].append(run_problem(
            problems.Ex1Problem(0.5, 1.5, M=M), vqc_steps=200))
    for n in [4, 6, 8, 10, 12, 14, 16]:
        t = gradient_timing(n, repeats=3)
        print(t, flush=True)
        out["gradient_timing"].append(t)
    for n in [18, 20, 22]:
        t = gradient_timing(n, repeats=3)
        print(t, flush=True)
        out["gradient_timing_extended"].append(t)
    out["script_wall_seconds"] = time.time() - t0
    save_json("scaling", out)
    return out


def run_noise(env):
    print("\n===== noise (GPU where pure statevector; default.mixed for p>0) =====",
          flush=True)
    t0 = time.time()
    out = {"environment": env, "steps": 200, "runs": []}
    configs = [
        dict(shots=None, noise_p=0.0),
        dict(shots=1000, noise_p=0.0),
        dict(shots=10000, noise_p=0.0),
        dict(shots=None, noise_p=0.001),
        dict(shots=None, noise_p=0.01),
        dict(shots=None, noise_p=0.05),
    ]
    for cfg in configs:
        print(f"\n--- noise config {cfg} ---", flush=True)
        entry = run_problem(problems.Ex2Problem(1.0, 2.0),
                            vqc_steps=200, classical=False, **cfg)
        entry["noise_config"] = cfg
        out["runs"].append(entry)
    out["script_wall_seconds"] = time.time() - t0
    save_json("noise", out)
    return out


def run_sweep(env):
    print("\n===== sweep (GPU) =====", flush=True)
    t0 = time.time()
    pairs = [(1.0, 2.0), (0.75, 1.75), (0.5, 1.5), (0.25, 1.25)]
    out = {"environment": env, "steps": 200, "runs": []}
    for alpha, beta in pairs:
        for make in [
            lambda a=alpha, b=beta: problems.Ex1Problem(a, b, M=5),
            lambda a=alpha, b=beta: problems.NonlinearProblem(a, b, M=5),
        ]:
            print(f"\n--- sweep alpha={alpha} beta={beta} ---", flush=True)
            out["runs"].append(run_problem(make(), vqc_steps=200))
    out["script_wall_seconds"] = time.time() - t0
    save_json("sweep", out)
    return out


def run_ablation_long(env):
    print("\n===== ablation_long (GPU) =====", flush=True)
    t0 = time.time()
    out = {"environment": env, "steps": 1000, "runs": []}
    for make in [
        lambda: problems.Ex1Problem(0.5, 1.5, M=5),
        lambda: problems.Ex2Problem(1.0, 2.0),
        lambda: problems.NonlinearProblem(0.5, 1.5, M=5),
        lambda: problems.NonlinearProblem(1.0, 2.0, M=5),
    ]:
        out["runs"].append(run_problem(make(), vqc_steps=1000))
    out["script_wall_seconds"] = time.time() - t0
    save_json("ablation_long", out)
    return out


def compare_with_cpu():
    print("\n===== CPU vs GPU comparison =====", flush=True)
    comp = {}
    for name in ["scaling", "noise", "sweep", "ablation_long"]:
        cpu_p = RESULTS_CPU / f"{name}.json"
        gpu_p = RESULTS_GPU / f"{name}.json"
        if not cpu_p.exists() or not gpu_p.exists():
            continue
        cpu = json.loads(cpu_p.read_text())
        gpu = json.loads(gpu_p.read_text())
        rows = []
        for rc, rg in zip(cpu["runs"], gpu["runs"]):
            sc = rc["vqc"]["summary"]
            sg = rg["vqc"]["summary"]
            wc = rc["vqc"]["wall_seconds"]
            wg = rg["vqc"]["wall_seconds"]
            rows.append({
                "problem": rg["problem"],
                "n_coefficients": rg["n_coefficients"],
                "noise_config": rg.get("noise_config"),
                "actual_device": rg.get("actual_device"),
                "abs_diff_cost": abs(sg["cost"] - sc["cost"]),
                "abs_diff_resRMS": abs(sg["residual_rms"] - sc["residual_rms"]),
                "abs_diff_errRMS": abs(sg["error_rms_vs_reference"]
                                       - sc["error_rms_vs_reference"]),
                "cpu_vqc_wall_s": wc,
                "gpu_vqc_wall_s": wg,
                "speedup_x": wc / wg if wg > 0 else None,
            })
        comp[name] = rows
        for r in rows:
            tag = f"{r['problem']}(R={r['n_coefficients']})"
            if r["noise_config"]:
                tag += f" {r['noise_config']}"
            print(f"  {name} {tag} [{r['actual_device']}]: "
                  f"|dcost|={r['abs_diff_cost']:.2e} "
                  f"cpu={r['cpu_vqc_wall_s']:.2f}s gpu={r['gpu_vqc_wall_s']:.2f}s "
                  f"speedup={r['speedup_x']:.2f}x", flush=True)
        if name == "scaling":
            gt = []
            for gc, gg in zip(cpu["gradient_timing"], gpu["gradient_timing"]):
                gt.append({
                    "n_qubits": gg["n_qubits"],
                    "cpu_mean_s": gc["mean_seconds"],
                    "gpu_mean_s": gg["mean_seconds"],
                    "speedup_x": gc["mean_seconds"] / gg["mean_seconds"],
                    "abs_diff_grad_norm": abs(gg["grad_norm"] - gc["grad_norm"]),
                })
                print(f"  grad_timing n={gg['n_qubits']:2d}: "
                      f"|dnorm|={abs(gg['grad_norm']-gc['grad_norm']):.2e} "
                      f"cpu={gc['mean_seconds']:.4f}s "
                      f"gpu={gg['mean_seconds']:.4f}s "
                      f"speedup={gc['mean_seconds']/gg['mean_seconds']:.2f}x",
                      flush=True)
            comp["gradient_timing_comparison"] = gt
    save_json("cpu_vs_gpu_comparison", comp)


def main():
    RESULTS_GPU.mkdir(parents=True, exist_ok=True)
    LOGS_GPU.mkdir(parents=True, exist_ok=True)
    env = env_info()
    (GPU_ROOT / "environment_gpu.txt").write_text(json.dumps(env, indent=2))

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    t0 = time.time()
    log_path = LOGS_GPU / "run_gpu.log"
    with open(log_path, "w") as lf:
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout = Tee(orig_out, lf)
        sys.stderr = Tee(orig_err, lf)
        try:
            print(json.dumps({k: v for k, v in env.items()
                              if k != "nvidia_smi"}, indent=2))
            run_scaling(env)
            run_noise(env)
            run_sweep(env)
            run_ablation_long(env)
            compare_with_cpu()
            print(f"\ntotal GPU suite wall seconds: {time.time() - t0:.1f}")
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

    zip_path = PKG_ROOT / "qrpsm-server-results-gpu.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in [RESULTS_GPU, LOGS_GPU]:
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(GPU_ROOT))
        zf.write(GPU_ROOT / "environment_gpu.txt", "environment_gpu.txt")
    print(f"Done in {time.time() - t0:.1f}s. GPU bundle: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
