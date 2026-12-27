"""VQC parametrisation of coefficient corrections + classical ablation.

Coefficients: c = 1 + scale * (z(theta) - z(theta0)), where z_i = <Z_i>
from a hardware-efficient ansatz (RY/RZ layers + CNOT ring), one qubit per
coefficient.  By construction c(theta0) = 1 exactly: the quantum stage is
warm-started at the classical RPSM coefficients and only refines them.

Classical ablation optimises the correction delta = c - 1 directly on the
identical cost J, from delta = 0, with the same number of Adam steps
(and, separately, scipy L-BFGS-B).  No quantum-advantage claim is made;
the comparison is reported as measured.
"""
from __future__ import annotations

import time

import numpy as np


def make_circuit(n_qubits, n_layers=2, device_name="default.qubit",
                 shots=None, noise_p=0.0, seed=20261227):
    import pennylane as qml

    if noise_p > 0:
        device_name = "default.mixed"
    dev = qml.device(device_name, wires=n_qubits, shots=shots,
                     seed=seed) if shots else qml.device(device_name,
                                                          wires=n_qubits)

    @qml.qnode(dev, diff_method="parameter-shift")
    def circuit(theta):
        # theta = [layer params (n_layers, n_qubits, 2), final RY (n_qubits,)]
        # The final local RY layer gives each <Z_i> independent control
        # after the entangling layers.
        body = theta[:n_layers * n_qubits * 2].reshape(n_layers, n_qubits, 2)
        final = theta[n_layers * n_qubits * 2:]
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(body[layer, i, 0], wires=i)
                qml.RZ(body[layer, i, 1], wires=i)
                if noise_p > 0:
                    qml.DepolarizingChannel(noise_p, wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
        for i in range(n_qubits):
            qml.RY(final[i], wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return circuit


def train_vqc(problem, n_layers=2, steps=150, lr=0.05, scale=0.5,
              seed=20261227, shots=None, noise_p=0.0,
              device_name="default.qubit"):
    """Adam on theta with parameter-shift gradients. Returns dict."""
    import pennylane as qml
    from pennylane import numpy as pnp

    rng = np.random.default_rng(seed)
    R = problem.Phi.shape[0]
    circuit = make_circuit(R, n_layers, device_name, shots, noise_p, seed)
    # theta0 centred at 1 rad, NOT near 0: at theta0 ~ 0, <Z_i> ~ 1 is
    # saturated and corrections scale*(z-z0) can only decrease c_i.
    theta0 = rng.normal(1.0, 0.3, size=n_layers * R * 2 + R)
    z0 = np.array(circuit(theta0), dtype=float)

    # Pre-extract matrices as plain arrays; cost written with pennylane
    # numpy so autograd/parameter-shift can differentiate through z.
    Dt0, Dx0, src = problem.Dt0, problem.Dx0, problem.source
    DtPhi, DxPhi = problem.DtPhi, problem.DxPhi
    u0, Phi, Ux0, UxPhi = problem.u0, problem.Phi, problem.Ux0, problem.UxPhi
    S0, SPhi, starget = problem.S0, problem.SPhi, problem.side_target
    lam = problem.lambda_side
    nonlinear = problem.nonlinear

    def cost_theta(theta):
        z = pnp.array(circuit(theta))
        c = 1.0 + scale * (z - pnp.array(z0))
        res = (Dt0 + c @ DtPhi) - (Dx0 + c @ DxPhi) - src
        if nonlinear:
            u = u0 + c @ Phi
            ux = Ux0 + c @ UxPhi
            res = res - u * ux
        side = (S0 + c @ SPhi) - starget
        return pnp.mean(res ** 2) + lam * pnp.mean(side ** 2)

    theta = pnp.array(theta0.ravel(), requires_grad=True)
    grad_fn = qml.grad(cost_theta)
    # Manual Adam with lr decay lr_t = lr / (1 + step/100): constant-lr
    # Adam oscillates badly on the nonlinear problems.
    m_adam = np.zeros_like(theta0)
    v_adam = np.zeros_like(theta0)
    history = [float(cost_theta(theta))]
    t_start = time.time()
    for step in range(1, steps + 1):
        grad = np.array(grad_fn(theta), dtype=float)
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * grad ** 2
        mhat = m_adam / (1 - 0.9 ** step)
        vhat = v_adam / (1 - 0.999 ** step)
        lr_t = lr / (1.0 + step / 100.0)
        theta = pnp.array(np.array(theta) - lr_t * mhat
                          / (np.sqrt(vhat) + 1e-8), requires_grad=True)
        history.append(float(cost_theta(theta)))
    wall = time.time() - t_start
    z_final = np.array(circuit(theta), dtype=float)
    c_final = 1.0 + scale * (z_final - z0)
    return dict(method="vqc", coeffs=c_final.tolist(),
                theta=np.array(theta).tolist(), theta0=theta0.ravel().tolist(),
                z0=z0.tolist(), z_final=z_final.tolist(),
                history=history, steps=steps, lr=lr, scale=scale,
                n_qubits=R, n_layers=n_layers, n_params=int(theta.size),
                shots=shots, noise_p=noise_p, wall_seconds=wall,
                circuit_evals_estimate=int(steps * (2 * theta.size + 1)))


def train_classical_adam(problem, steps=150, lr=0.02, bound=None):
    """Adam on delta = c - 1 directly, analytic gradient, same step count."""
    R = problem.Phi.shape[0]
    delta = np.zeros(R)
    m = np.zeros(R)
    v = np.zeros(R)
    b1, b2, eps = 0.9, 0.999, 1e-8
    history = [problem.cost(1.0 + delta)]
    t_start = time.time()
    for step in range(1, steps + 1):
        _, grad = problem.cost_and_grad(1.0 + delta)
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        mhat = m / (1 - b1 ** step)
        vhat = v / (1 - b2 ** step)
        lr_t = lr / (1.0 + step / 100.0)  # same decay as VQC Adam
        delta = delta - lr_t * mhat / (np.sqrt(vhat) + eps)
        if bound is not None:
            delta = np.clip(delta, -bound, bound)
        history.append(problem.cost(1.0 + delta))
    return dict(method="classical_adam", coeffs=(1.0 + delta).tolist(),
                history=history, steps=steps, lr=lr, bound=bound,
                wall_seconds=time.time() - t_start)


def train_classical_lbfgsb(problem, maxiter=150, bound=None):
    from scipy.optimize import minimize

    R = problem.Phi.shape[0]
    history = [problem.cost(np.ones(R))]

    def fg(delta):
        cost, grad = problem.cost_and_grad(1.0 + delta)
        return cost, grad

    def callback(delta):
        history.append(problem.cost(1.0 + delta))

    t_start = time.time()
    bounds = [(-bound, bound)] * R if bound is not None else None
    result = minimize(fg, np.zeros(R), jac=True, method="L-BFGS-B",
                      bounds=bounds,
                      options=dict(maxiter=maxiter), callback=callback)
    return dict(method="classical_lbfgsb",
                coeffs=(1.0 + result.x).tolist(), history=history,
                steps=int(result.nit), maxiter=maxiter, bound=bound,
                n_function_evals=int(result.nfev),
                success=bool(result.success), message=str(result.message),
                wall_seconds=time.time() - t_start)


def summarise(problem, coeffs):
    c = np.asarray(coeffs, dtype=float)
    err = problem.error_vs(c, problem.reference)
    return dict(cost=problem.cost(c),
                residual_rms=problem.residual_rms(c),
                side_rms=float(np.sqrt(np.mean(
                    problem.side_mismatch(c) ** 2))),
                error_rms_vs_reference=err["rms"],
                error_max_vs_reference=err["max"],
                coeffs=c.tolist())
