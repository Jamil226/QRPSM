# Paste this whole file into Antigravity on the RTX 5000 server

You are running a prepared research-code package on this server
(RTX 5000 GPU, 64 GB RAM, 32 GB VRAM). Do exactly the steps below, in
order. Do not modify the scientific code, the seeds, the configs, or the
experiment definitions. If a step fails, record the exact error in the
log and continue with the remaining steps where possible; do not invent
results.

## Context (one paragraph)

QRPSM = quantum-assisted residual power series method for space-time
fractional PDEs, extending Bayrak & Demir (2018). The package contains a
PennyLane variational-quantum-circuit (VQC) refinement of truncated
fractional-series coefficients, benchmarked against classical optimisers
on the identical residual cost functional. Your job is only to set up
the environment, run the packaged experiments at production size, and
return the results bundle. No quantum-advantage claim is to be made;
report numbers as measured.

## Step 1 — Unpack and inspect

1. Unzip `qrpsm-server-package.zip` into a fresh folder, e.g.
   `~/qrpsm-server-package/`, and `cd` into it.
2. Confirm these exist: `qrpsm/` (package), `scripts/` (scaling.py,
   noise.py, sweep.py, ablation_long.py, run_all_server.py, common.py),
   `configs/default.json`, `requirements.txt`, this file.
3. Print: `python3 --version`, `nvidia-smi`, `free -g`, `df -h .`

## Step 2 — Environment

1. Create a virtual environment: `python3 -m venv .venv`
   then activate it: `source .venv/bin/activate`
   (On Windows PowerShell instead: `.venv\Scripts\Activate.ps1` — check
   the OS first and use the matching commands throughout.)
2. Upgrade pip: `python -m pip install --upgrade pip`
3. Install requirements: `python -m pip install -r requirements.txt`
   This installs numpy, scipy, matplotlib, pennylane, sympy.
   The experiments run on CPU statevector simulation by default
   (`default.qubit` / `default.mixed`); that is expected — do not try
   to force GPU execution or install CUDA quantum backends unless
   PennyLane already provides one in the installed version. Record in
   the log whether any GPU backend was used.
4. Smoke test (must pass before production runs):
   `python scripts/run_all_server.py --quick`
   This runs every experiment at tiny size and produces
   `qrpsm-server-results.zip`. If it fails, fix only environment
   problems (missing packages, Python version), never the science code,
   and re-run the smoke test.

## Step 3 — Production runs

Run, with the venv active:

```
python scripts/run_all_server.py
```

This runs, in order:
- `scripts/scaling.py` — M = 4, 6, 8, 10, 12 qubits/coefficients
  (Example 1 fractional), plus parameter-shift gradient timing for
  4–16 qubits.
- `scripts/noise.py` — Example 2 with shots = exact / 1000 / 10000 and
  depolarising noise p = 0 / 0.001 / 0.01 / 0.05.
- `scripts/sweep.py` — (alpha, beta) = (1,2), (0.75,1.75), (0.5,1.5),
  (0.25,1.25) for Example 1 and the nonlinear manufactured example.
- `scripts/ablation_long.py` — 1000-iteration VQC vs classical Adam vs
  L-BFGS-B on the identical cost, all four prototype problems.

Expected runtime: roughly 1–4 hours on CPU depending on core count
(the 1000-step ablation dominates). Let it run to completion; do not
reduce steps, sizes, or seeds to make it faster. If it is still running
after 6 hours, stop it, keep whatever `results/*.json` files exist, and
report exactly which scripts completed.

## Step 4 — Verify the bundle

`run_all_server.py` already creates `qrpsm-server-results.zip`.
Verify it contains exactly this structure (list it with
`python -m zipfile -l qrpsm-server-results.zip`):

```
results/scaling.json
results/noise.json
results/sweep.json
results/ablation_long.json
figures/            (may be empty)
logs/run_all.log
environment.txt
```

Check each JSON loads (`python -c "import json,glob; [json.load(open(f)) for f in glob.glob('results/*.json')]; print('ok')"`)
and that `environment.txt` records the Python, numpy, scipy, matplotlib
and PennyLane versions plus `nvidia-smi` output.

## Step 5 — Report back

Return `qrpsm-server-results.zip` to the user, together with a short
plain-text summary containing:
1. Environment: OS, Python version, PennyLane version, GPU seen by
   nvidia-smi, whether simulations ran on CPU or GPU.
2. For each of the four scripts: completed or failed, wall time, and
   the headline numbers printed (cost / residual RMS / error RMS for
   VQC vs classical Adam vs L-BFGS-B).
3. Any errors, warnings, or deviations from these instructions,
   verbatim where relevant.
4. Confirmation that seeds/configs were not changed.

Do not edit, summarise away, or cherry-pick the raw JSON results; the
zip is the deliverable.
