#!/usr/bin/env python3
"""Improved GPU VQC solver for QRPSM using PennyLane lightning.gpu + adjoint.

Key algorithmic improvements over the baseline prototype (leaving all original
package files, configs, and baseline bundles untouched):
  1. Symmetric exact-box parametrisation: c = 1 + bound * z(theta), bound=1.0
     (feasible box c in [0, 2], identical to classical ablation; eliminates the
     asymmetric z0 truncation that blocked baseline VQC on ex1, ex2, and nl).
  2. Deeper hardware-efficient ansatz: n_layers=4 (RY/RZ + CNOT ring + final RY)
     warm-started near c = 1 (final RY centred at pi/2 so <Z_i> ~ 0).
  3. Exact GPU adjoint differentiation (lightning.gpu, diff_method='adjoint').
  4. Two-stage optimizer (cosine-annealed Adam -> L-BFGS-B on theta) with
     multi-start (3 deterministic seeds, best J kept).

For noise.py (finite shots / depolarising channels, where adjoint does not
apply), we apply the symmetric box (bound=1.0) + cosine-annealed Adam on
lightning.gpu (p=0) and default.mixed (p>0).
"""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

IMP_ROOT = Path(__file__).resolve().parent
PKG_ROOT = IMP_ROOT.parents[0]
sys.path.insert(0, str(PKG_ROOT))

from qrpsm import optimise, problems  # noqa: E402

SEEDS = [20261227, 20261228, 20261229]
BASE_SEED = 20261227
DEVICE = "lightning.gpu"
OUT_RES = IMP_ROOT / "results"
OUT_LOGS = IMP_ROOT / "logs"


def make_adjoint_circuit(n_qubits, n_layers=4, device_name=DEVICE):
    import pennylane as qml

    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, diff_method="adjoint")
    def circuit(theta):
        body = theta[:n_layers * n_qubits * 2].reshape(n_layers, n_qubits, 2)
        final = theta[n_layers * n_qubits * 2:]
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(body[layer, i, 0], wires=i)
                qml.RZ(body[layer, i, 1], wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
        for i in range(n_qubits):
            qml.RY(final[i], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def train_vqc_improved_single(problem, n_layers=4, bound=1.0,
                              adam_steps=200, adam_lr=0.08,
                              lbfgsb_maxiter=300, seed=BASE_SEED):
    import pennylane as qml
    from pennylane import numpy as pnp

    rng = np.random.default_rng(seed)
    R = problem.Phi.shape[0]
    circuit = make_adjoint_circuit(R, n_layers=n_layers, device_name=DEVICE)

    n_params = n_layers * R * 2 + R
    # Warm start near c = 1 (<Z_i> ~ 0): small entangling angles + final RY ~ pi/2
    theta0 = np.zeros(n_params, dtype=float)
    theta0[:n_layers * R * 2] = rng.normal(0.0, 0.25, size=n_layers * R * 2)
    theta0[n_layers * R * 2:] = np.pi / 2.0 + rng.normal(0.0, 0.15, size=R)

    Dt0, Dx0, src = problem.Dt0, problem.Dx0, problem.source
    DtPhi, DxPhi = problem.DtPhi, problem.DxPhi
    u0, Phi, Ux0, UxPhi = problem.u0, problem.Phi, problem.Ux0, problem.UxPhi
    S0, SPhi, starget = problem.S0, problem.SPhi, problem.side_target
    lam = problem.lambda_side
    nonlinear = problem.nonlinear

    def cost_theta(theta):
        z = qml.math.stack(circuit(theta))
        c = 1.0 + bound * z
        res = (Dt0 + c @ DtPhi) - (Dx0 + c @ DxPhi) - src
        if nonlinear:
            u = u0 + c @ Phi
            ux = Ux0 + c @ UxPhi
            res = res - u * ux
        side = (S0 + c @ SPhi) - starget
        return pnp.mean(res ** 2) + lam * pnp.mean(side ** 2)

    grad_fn = qml.grad(cost_theta)

    def val_and_grad(th_np):
        th = pnp.array(th_np, requires_grad=True)
        v = float(cost_theta(th))
        g = np.array(grad_fn(th), dtype=float)
        return v, g

    t0 = time.time()
    # Stage 1: Cosine-annealed Adam
    th = theta0.copy()
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    history = []
    lr_min = 0.002
    for step in range(1, adam_steps + 1):
        val, g = val_and_grad(th)
        history.append(val)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        mhat = m / (1.0 - 0.9 ** step)
        vhat = v / (1.0 - 0.999 ** step)
        lr_t = lr_min + 0.5 * (adam_lr - lr_min) * (
            1.0 + np.cos(np.pi * step / adam_steps))
        th = th - lr_t * mhat / (np.sqrt(vhat) + 1e-8)

    adam_final_cost = history[-1]
    adam_end_idx = len(history) - 1

    # Stage 2: L-BFGS-B polishing directly on theta with exact adjoint gradients
    def callback(xk):
        history.append(float(cost_theta(pnp.array(xk, requires_grad=False))))

    res_opt = minimize(
        val_and_grad, th, jac=True, method="L-BFGS-B",
        options=dict(maxiter=lbfgsb_maxiter, ftol=1e-15, gtol=1e-12),
        callback=callback,
    )
    th_final = res_opt.x
    z_final = np.array(circuit(pnp.array(th_final, requires_grad=False)),
                       dtype=float)
    c_final = 1.0 + bound * z_final
    wall = time.time() - t0
    final_cost = problem.cost(c_final)
    history.append(final_cost)

    return dict(
        method="vqc_gpu_improved",
        seed=seed,
        coeffs=c_final.tolist(),
        z_final=z_final.tolist(),
        history=history,
        adam_steps=adam_steps,
        adam_final_cost=float(adam_final_cost),
        adam_end_idx=adam_end_idx,
        lbfgsb_nit=int(res_opt.nit),
        lbfgsb_nfev=int(res_opt.nfev),
        lbfgsb_success=bool(res_opt.success),
        lbfgsb_message=str(res_opt.message),
        n_qubits=R,
        n_layers=n_layers,
        n_params=n_params,
        bound=bound,
        diff_method="adjoint",
        device=DEVICE,
        wall_seconds=wall,
        summary=optimise.summarise(problem, c_final),
    )


def train_vqc_improved_multistart(problem, n_layers=4, bound=1.0,
                                  adam_steps=200, adam_lr=0.08,
                                  lbfgsb_maxiter=300, seeds=SEEDS):
    runs = []
    t0 = time.time()
    for s in seeds:
        r = train_vqc_improved_single(
            problem, n_layers=n_layers, bound=bound,
            adam_steps=adam_steps, adam_lr=adam_lr,
            lbfgsb_maxiter=lbfgsb_maxiter, seed=s,
        )
        runs.append(r)
    best = min(runs, key=lambda x: x["summary"]["cost"])
    best["total_multistart_wall_seconds"] = time.time() - t0
    best["all_seed_costs"] = [
        {"seed": r["seed"], "cost": r["summary"]["cost"],
         "adam_cost": r["adam_final_cost"], "lbfgsb_nit": r["lbfgsb_nit"],
         "wall_seconds": r["wall_seconds"]}
        for r in runs
    ]
    return best


def train_vqc_noisy_improved(problem, n_layers=2, bound=1.0, steps=300,
                             lr=0.06, shots=None, noise_p=0.0,
                             seed=BASE_SEED):
    import pennylane as qml
    from pennylane import numpy as pnp

    rng = np.random.default_rng(seed)
    R = problem.Phi.shape[0]
    dev_name = "default.mixed" if noise_p > 0 else DEVICE
    circuit = optimise.make_circuit(R, n_layers=n_layers,
                                    device_name=dev_name,
                                    shots=shots, noise_p=noise_p, seed=seed)
    n_params = n_layers * R * 2 + R
    theta0 = np.zeros(n_params, dtype=float)
    theta0[:n_layers * R * 2] = rng.normal(0.0, 0.25, size=n_layers * R * 2)
    theta0[n_layers * R * 2:] = np.pi / 2.0 + rng.normal(0.0, 0.15, size=R)

    Dt0, Dx0, src = problem.Dt0, problem.Dx0, problem.source
    DtPhi, DxPhi = problem.DtPhi, problem.DxPhi
    S0, SPhi, starget = problem.S0, problem.SPhi, problem.side_target
    lam = problem.lambda_side

    def cost_theta(theta):
        z = pnp.array(circuit(theta))
        c = 1.0 + bound * z
        res = (Dt0 + c @ DtPhi) - (Dx0 + c @ DxPhi) - src
        side = (S0 + c @ SPhi) - starget
        return pnp.mean(res ** 2) + lam * pnp.mean(side ** 2)

    theta = pnp.array(theta0, requires_grad=True)
    grad_fn = qml.grad(cost_theta)
    m = np.zeros_like(theta0)
    v = np.zeros_like(theta0)
    history = [float(cost_theta(theta))]
    t0 = time.time()
    lr_min = 0.005
    for step in range(1, steps + 1):
        g = np.array(grad_fn(theta), dtype=float)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        mhat = m / (1.0 - 0.9 ** step)
        vhat = v / (1.0 - 0.999 ** step)
        lr_t = lr_min + 0.5 * (lr - lr_min) * (
            1.0 + np.cos(np.pi * step / steps))
        theta = pnp.array(
            np.array(theta) - lr_t * mhat / (np.sqrt(vhat) + 1e-8),
            requires_grad=True,
        )
        history.append(float(cost_theta(theta)))
    wall = time.time() - t0
    z_final = np.array(circuit(theta), dtype=float)
    c_final = 1.0 + bound * z_final
    return dict(
        method="vqc_gpu_noisy_improved",
        device=dev_name,
        coeffs=c_final.tolist(),
        z_final=z_final.tolist(),
        history=history,
        steps=steps,
        bound=bound,
        shots=shots,
        noise_p=noise_p,
        wall_seconds=wall,
        summary=optimise.summarise(problem, c_final),
    )


def save_json(name, payload):
    OUT_RES.mkdir(parents=True, exist_ok=True)
    p = OUT_RES / f"{name}.json"
    p.write_text(json.dumps(payload, indent=2, default=float))
    print(f"wrote {p}", flush=True)


def run_problem_full(problem, baseline_entry=None):
    R = problem.Phi.shape[0]
    init = optimise.summarise(problem, np.ones(R))
    cl_lbfgs = optimise.train_classical_lbfgsb(problem, maxiter=1000, bound=1.0)
    cl_sum = optimise.summarise(problem, cl_lbfgs["coeffs"])
    imp = train_vqc_improved_multistart(problem)
    s = imp["summary"]
    gap = abs(s["cost"] - cl_sum["cost"])
    b_str = ""
    if baseline_entry is not None:
        bc = baseline_entry["vqc"]["summary"]["cost"]
        ratio = bc / max(s["cost"], 1e-30)
        b_str = f" | baseline_VQC={bc:.6e} ({ratio:.2f}x lower)"
    print(
        f"{problem.name} (R={R}): "
        f"init={init['cost']:.6e} | "
        f"VQC_imp={s['cost']:.6e} (resRMS={s['residual_rms']:.4e}, "
        f"errRMS={s['error_rms_vs_reference']:.4e}, "
        f"wall={imp['total_multistart_wall_seconds']:.2f}s) | "
        f"LBFGS_ref={cl_sum['cost']:.6e} (gap={gap:.2e}){b_str}",
        flush=True,
    )
    return {
        "problem": problem.name,
        "n_coefficients": R,
        "classical_rpsm_initial": init,
        "vqc_improved": imp,
        "classical_lbfgsb_ref": {**cl_lbfgs, "summary": cl_sum},
        "baseline_vqc_cost": (baseline_entry["vqc"]["summary"]["cost"]
                              if baseline_entry is not None else None),
    }


def load_baseline(name):
    p = PKG_ROOT / "gpu_run" / "results" / f"{name}.json"
    if not p.exists():
        p = PKG_ROOT / "results" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    OUT_RES.mkdir(parents=True, exist_ok=True)
    OUT_LOGS.mkdir(parents=True, exist_ok=True)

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
    log_path = OUT_LOGS / "run_improved.log"
    with open(log_path, "w") as lf:
        orig_out, orig_err = sys.stdout, sys.stderr
        sys.stdout = Tee(orig_out, lf)
        sys.stderr = Tee(orig_err, lf)
        try:
            # 1. Ablation (4 prototype problems)
            print("\n===== 1. IMPROVED ABLATION (4 problems, GPU adjoint, 3-seed multistart) =====",
                  flush=True)
            b_abl = load_baseline("ablation_long")
            abl_probs = [
                problems.Ex1Problem(0.5, 1.5, M=5),
                problems.Ex2Problem(1.0, 2.0),
                problems.NonlinearProblem(0.5, 1.5, M=5),
                problems.NonlinearProblem(1.0, 2.0, M=5),
            ]
            abl_runs = [
                run_problem_full(p, b_abl["runs"][i] if b_abl else None)
                for i, p in enumerate(abl_probs)
            ]
            save_json("ablation_improved", {"runs": abl_runs})

            # 2. Sweep ((alpha, beta) x {Ex1, Nonlinear})
            print("\n===== 2. IMPROVED (alpha, beta) SWEEP =====", flush=True)
            b_sw = load_baseline("sweep")
            sw_runs = []
            idx = 0
            for alpha, beta in [(1.0, 2.0), (0.75, 1.75), (0.5, 1.5), (0.25, 1.25)]:
                for p in [problems.Ex1Problem(alpha, beta, M=5),
                          problems.NonlinearProblem(alpha, beta, M=5)]:
                    sw_runs.append(run_problem_full(
                        p, b_sw["runs"][idx] if b_sw else None))
                    idx += 1
            save_json("sweep_improved", {"runs": sw_runs})

            # 3. Scaling (M = 4, 6, 8, 10, 12) + adjoint gradient timing (4..22)
            print("\n===== 3. IMPROVED SCALING (M=4..12) + ADJOINT TIMING (4..22) =====",
                  flush=True)
            b_sc = load_baseline("scaling")
            sc_runs = [
                run_problem_full(
                    problems.Ex1Problem(0.5, 1.5, M=M),
                    b_sc["runs"][i] if b_sc else None,
                )
                for i, M in enumerate([4, 6, 8, 10, 12])
            ]
            import pennylane as qml
            from pennylane import numpy as pnp
            adj_timing = []
            for n in [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]:
                c = make_adjoint_circuit(n, n_layers=4, device_name=DEVICE)
                rng = np.random.default_rng(BASE_SEED)
                th = pnp.array(rng.normal(0.5, 0.3, size=4 * n * 2 + n),
                               requires_grad=True)
                gfn = qml.grad(lambda x: pnp.sum(qml.math.stack(c(x))))
                _ = gfn(th)
                ts = []
                for _ in range(3):
                    ts0 = time.time()
                    g = gfn(th)
                    ts.append(time.time() - ts0)
                rec = dict(n_qubits=n, n_layers=4, n_params=int(th.size),
                           mean_seconds=float(np.mean(ts)),
                           seconds_per_gradient=ts,
                           grad_norm=float(np.linalg.norm(np.array(g))),
                           diff_method="adjoint", device=DEVICE)
                print(f"  adjoint n={n:2d} (params={th.size:3d}): "
                      f"mean={rec['mean_seconds']:.4f}s", flush=True)
                adj_timing.append(rec)
            save_json("scaling_improved",
                      {"runs": sc_runs, "adjoint_gradient_timing": adj_timing})

            # 4. Improved Noise Study (symmetric box bound=1.0 + cosine Adam)
            print("\n===== 4. IMPROVED NOISE STUDY (Ex2, bound=1.0, cosine Adam) =====",
                  flush=True)
            b_ns = load_baseline("noise")
            ns_runs = []
            configs = [
                dict(shots=None, noise_p=0.0),
                dict(shots=1000, noise_p=0.0),
                dict(shots=10000, noise_p=0.0),
                dict(shots=None, noise_p=0.001),
                dict(shots=None, noise_p=0.01),
                dict(shots=None, noise_p=0.05),
            ]
            for i, cfg in enumerate(configs):
                prob = problems.Ex2Problem(1.0, 2.0)
                r = train_vqc_noisy_improved(prob, steps=300, **cfg)
                bc = b_ns["runs"][i]["vqc"]["summary"]["cost"] if b_ns else None
                ratio = f" ({bc / r['summary']['cost']:.2f}x lower)" if bc else ""
                print(f"  ex2 {cfg} [{r['device']}]: "
                      f"cost={r['summary']['cost']:.6e} "
                      f"resRMS={r['summary']['residual_rms']:.4e} "
                      f"errRMS={r['summary']['error_rms_vs_reference']:.4e} "
                      f"wall={r['wall_seconds']:.2f}s{ratio}", flush=True)
                ns_runs.append({
                    "problem": prob.name,
                    "noise_config": cfg,
                    "classical_rpsm_initial": optimise.summarise(prob, np.ones(4)),
                    "vqc_improved": r,
                    "baseline_vqc_cost": bc,
                })
            save_json("noise_improved", {"runs": ns_runs})

            print(f"\nTOTAL IMPROVED GPU WALL SECONDS: {time.time() - t0:.1f}",
                  flush=True)
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err

    zip_path = PKG_ROOT / "qrpsm-server-results-gpu-improved.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in [OUT_RES, OUT_LOGS]:
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(IMP_ROOT))
    print(f"Done in {time.time() - t0:.1f}s. Bundle: {zip_path}", flush=True)


if __name__ == "__main__":
    main()
