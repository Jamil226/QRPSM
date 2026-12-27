# QRPSM server-results audit — gpu_run vs gpu_improved

Audited 2026-12-27. Sources: `qrpsm-server-package/gpu_run/` (5 JSONs,
`run_gpu.py`, `environment_gpu.txt`), `gpu_improved/` (4 JSONs,
`run_improved.py`, `logs/run_improved.log`, `make_figures.py`, 5 PNGs),
shared `qrpsm/{problems,optimise}.py`, the project claim gate,
and (internal project notes) (+ the
`code/results/prototype.json` it points to). One independent check was run locally by the auditor (tight-tolerance
classical re-optimisation, §7); it is labelled as such wherever used.

**Headline verdict.** The improved solver is a genuine, large improvement
*over the baseline VQC* (up to 710× lower J), and it reliably reaches the
classical box optimum on the linear problems. But **quantum advantage
end-to-end vs the best classical method is not supported — it is
refuted by the data plus one tolerance check.** Every case where the
improved VQC "beats" the classical L-BFGS-B reference does so only
because that reference was run with SciPy default stopping tolerances
while the VQC's own L-BFGS-B polish used ftol=1e-15/gtol=1e-12. With
matched tight tolerances, plain classical L-BFGS-B on c (single start,
~0.005–0.011 s) matches or beats the improved VQC (29–48 s multistart)
on **every** problem tested, including all three apparent quantum wins.
Per claim gate §6.6 this is the "only matches classical optimisation"
branch at best: claim formulation, warm-start refinement, nonlinear
reach and residual certification — **not quantum advantage** — and the
classical baseline must not be hidden or left at default tolerance.

---

## 1. Environment and provenance

- Server: NVIDIA RTX 5000 Ada Generation, 32,760 MiB VRAM (12,282 MiB in
  use at snapshot, other processes resident — timings are not from an
  idle GPU), driver 620.70.10, CUDA UMD 13.5, Linux 7.0.0-44-generic
  x86_64, Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2,
  PennyLane 0.45.1.
- Device `lightning.gpu` for all pure-statevector runs;
  `default.mixed` (CPU density matrix) for depolarising p>0.
  **Inconsistency to fix before reporting:** `environment_gpu.txt` says
  `pennylane_lightning_gpu: NOT AVAILABLE` and
  `pennylane_lightning: unknown`, yet `lightning.gpu` ran. In PennyLane
  0.45 the GPU backend ships inside `pennylane-lightning`; the env probe
  imports the wrong module name. Record the real backend version.
- `gpu_improved/` has **no environment file** (only the log; total wall
  1045.2 s). Same machine presumed, not documented. No code version/hash
  anywhere (claim gate §6.1 partially failed).
- `cpu_vs_gpu_comparison.json` compares against `results/*.json` (CPU
  bundle) that is **not in the returned package**; CPU hardware/env for
  those numbers is undocumented here.
- Problem definition (identical everywhere, `problems.py`): cost
  J(c) = mean(Res²) + λ_side·mean(side²), λ_side=10, 13×13 collocation
  grid x∈[0.05,1], t∈[0,1]; error RMS/max on 41×41 grid vs reference
  (Ex.1/nonlinear fractional: M=16 series, not exact; Ex.2 and
  integer-order: exact e^{xt}/e^{x+t}). One qubit per coefficient
  (R = M, except Ex.2 R=4 fixed). Side term is identically zero for
  Ex.1/nonlinear (SPhi=0), so λ_side only matters for Ex.2.
- Prototype baseline (draft-notes): single seed 20261227, 4–5 qubits,
  CPU statevector, 200 Adam steps, 2 layers, scale 0.5, no shots/noise.
  `gpu_run` reproduces it exactly on GPU (identical J to ~1e-16).

## 2. gpu_run (baseline VQC): exact numbers

Protocol: seed 20261227 only; 2-layer RY/RZ+CNOT-ring+final-RY ansatz,
n_params = 5R (R=5→25, R=4→20); c = 1 + 0.5·(z(θ)−z(θ₀)),
θ₀∼N(1,0.3) so c(θ₀)=1 exactly; Adam lr 0.05, lr_t=lr/(1+step/100),
parameter-shift gradients, exact statevector (shots=None, p=0) except
noise study. Classical Adam: same steps, lr 0.05, δ=c−1 clipped to
[−1,1]. Classical L-BFGS-B: maxiter = VQC steps, bounds c∈[0,2],
**SciPy default ftol/gtol**, single start δ=0.

### 2.1 ablation_long (1000 steps; VQC wall 32.5–48.8 s, classical ≤0.035 s)

| Problem | R | J init (c=1) | VQC J | Adam J | L-BFGS-B J | VQC/best classical | errRMS init→VQC→best class. |
|---|---|---|---|---|---|---|---|
| ex1 α.5 β1.5 | 5 | 1.23437 | 0.522841 | 0.302415 | 0.302415 | **1.73× worse** | 0.00705→0.16824→0.27726 |
| ex2 α1 β2 | 4 | 8.407e-3 | 8.918e-4 | 7.788e-4 | 7.788e-4 | **1.15× worse** | 0.00615→0.00604→0.00100 |
| nonlinear α.5 β1.5 | 5 | 0.111578 | 1.103e-3 | 4.584e-4 | 1.556e-5 | **70.9× worse** | 0.00705→0.00297→0.00060 |
| nonlinear α1 β2 | 5 | 3.746e-5 | 6.351e-7 | 6.850e-7 | 3.453e-6 | **0.93× (beats Adam)** | 8.65e-4→1.22e-4→1.59e-4 |

Circuit-eval estimates: 51,000 (R=5) / 41,000 (R=4) per VQC run.
The only baseline-VQC win over best classical anywhere in gpu_run is
nonlinear α=1 ablation (0.93× vs 1000-step Adam; L-BFGS-B there is
default-tolerance-limited, §7).

### 2.2 sweep (200 steps, R=5, VQC wall ≈9.5–9.7 s each)

(α,β) ∈ {(1,2),(0.75,1.75),(0.5,1.5),(0.25,1.25)} × {Ex.1, nonlinear}.
VQC/best-classical J ratios: Ex.1: 1.95×, 4.46×, 1.73×, 4.37× worse;
nonlinear: **0.34×** (α=1, J=6.577e-7 vs Adam 1.915e-6), 139×, 133×,
13.7× worse. So baseline VQC beats best classical only at integer order
nonlinear, and loses by 1–2 orders of magnitude at fractional nonlinear
orders where L-BFGS-B finds boundary coefficients (e.g. c₅=2.0) the
scale-0.5 parametrisation cannot reach. Classical walls 0.001–0.007 s
vs VQC ≈9.6 s (≈3,000–13,000× slower).

### 2.3 scaling (Ex.1 α.5 β1.5, M=R=4,6,8,10,12; 200 steps)

J_init rises 1.063→1.294→1.315→1.316→1.316 while init errRMS *falls*
0.0282→0.00158→5.92e-5→1.58e-6→3.15e-8 (series converges in solution,
not in this residual). VQC J: 0.480, 0.556, 0.529, 0.589, 0.547
(non-monotone, 1.59–1.95× worse than classical 0.302415 at every M);
VQC errRMS 0.139–0.204 at all M. VQC wall 6.48→12.93→21.62→32.24→
45.04 s; classical Adam/L-BFGS-B ≤0.005 s at all M, J=0.302415 flat
(optimum c=[1.6487,0,…,0] for every M≥4).
Parameter-shift gradient timing (2 layers, mean of 3, 1 warmup):
n=4:0.0463 s, 6:0.0628, 8:0.1072, 10:0.1600, 12:0.2247, 14:0.2970,
16:0.3986, 18:0.5731, 20:1.0869, 22:4.8868 s. No memory reported
(claim gate §6.3 failed); no gradient-variance/barren-plateau diagnostic
— only ‖grad‖ at one θ per n (1.25–2.93) (§6.5 failed).

### 2.4 noise (Ex.2, R=4, 200 steps, single seed, no repeats)

| Config | Device | VQC J | errRMS | wall |
|---|---|---|---|---|
| exact (shots=None,p=0) | lightning.gpu | 9.013e-4 | 0.00632 | 6.63 s |
| shots=1000 | lightning.gpu | 9.353e-4 | 0.00834 | 9.72 s |
| shots=10000 | lightning.gpu | 9.128e-4 | 0.00933 | 11.70 s |
| p=0.001 | default.mixed CPU | 9.077e-4 | 0.00647 | 37.86 s |
| p=0.01 | default.mixed CPU | 9.752e-4 | 0.00794 | 37.89 s |
| p=0.05 | default.mixed CPU | 1.394e-3 | 0.01388 | 37.91 s |

Depolarising channel applied after each RY/RZ in the 2 layers (not after
CNOTs/final RY); p>0 runs are exact density-matrix expectations
(shots=None) — no combined shots+noise run exists. Shot runs: one
realisation each; 10000 shots landing *worse* in errRMS than 1000 is
single-seed noise, not a trend. No classical comparator in noise study.

### 2.5 cpu_vs_gpu

Statevector results identical CPU↔GPU (|ΔJ| ≤ 4.4e-16; shot runs differ
by sampling, |ΔJ| 2.0e-5 @1000, 6.3e-5 @10000). VQC wall speedup GPU vs
CPU: scaling 1.57×(M=4)→2.18×(M=12); sweep 1.55–1.58×; ablation_long
1.54–1.60×; noise exact 1.53×, shots 1.22–1.25×, p>0 (CPU both sides)
1.01× as expected. Gradient timing speedup: 1.01×(n=4), 1.71, 1.69,
1.81, 2.16, 3.07, **11.12×(n=16)** — the n=16 CPU value (4.43 s) jumps
4.9× from n=14 while GPU grows smoothly; treat 11.1× as a CPU-side
artefact (cache/memory), not a GPU result. No CPU timing beyond n=16.

## 3. gpu_improved: exact numbers

Protocol (details §5): 4 layers, n_params=9R (R=5→45, R=4→36);
c = 1 + 1.0·z(θ) ∈ [0,2]^R; θ₀ body ∼N(0,0.25), final RY π/2+N(0,0.15)
(so c≈1 only approximately — initial J up to 2.00 vs J_init 0.112 on
nonlinear α.5, and 0.321 vs 3.75e-5 on nonlinear α1); cosine Adam
lr 0.08→0.002, 200 steps, adjoint gradients; then L-BFGS-B on θ,
maxiter 300, ftol=1e-15, gtol=1e-12; **3 seeds (20261227/28/29),
best-of-3 reported**, all seed costs disclosed in JSON. Classical
reference: L-BFGS-B on c, maxiter 1000, bounds [0,2], **default
tolerances**, single start. No classical Adam in gpu_improved at all.

### 3.1 ablation_improved (= sweep rows for α.5/α1 nonlinear, deterministic repeats)

| Problem | VQC-imp J (best of 3) | seed spread max/min | Adam-stage J (best seed) | L-BFGS-B ref J | VQC/ref | wall total (3 seeds) vs ref |
|---|---|---|---|---|---|---|
| ex1 α.5 | 0.302415 | 1.000 | 0.302427 | 0.302415 | 1.000 | 36.27 s vs 0.0014 s |
| ex2 α1 | 7.788e-4 | 1.000 | 8.170e-4 | 7.788e-4 | 1.000 | 11.92 s vs 0.0007 s |
| nonlinear α.5 | 1.622e-5 | 3.80 (median 3.643e-5) | 2.041e-3 | 1.556e-5 | 1.043 | 47.42 s vs 0.0030 s |
| nonlinear α1 | 7.969e-9 | 5.17 (median 1.579e-8) | 1.072e-6 | 3.453e-6 | **0.00231** | 47.93 s vs 0.0007 s |

Improvement vs baseline VQC (ablation_long, 1000 steps): 1.73×, 1.15×,
68.0×, 79.7×. Note most of the nonlinear gain arrives in the
**classical L-BFGS-B polish on θ**, not the Adam stage: Adam→final is
125.8× (α.5) and 134.5× (α1); the Adam stage alone (2.04e-3 / 1.07e-6)
is worse than baseline-VQC-final on α.5 and worse than 1000-step
classical Adam (6.85e-7) on α1. L-BFGS-B-on-θ hits the 300-iteration
cap (success=False) on both nonlinear problems, all seeds.

### 3.2 sweep_improved (R=5; baseline = 200-step gpu_run sweep)

| (α,β) | Ex.1 VQC-imp J | vs baseline | vs L-BFGS-B ref | Nonlinear VQC-imp J | vs baseline | vs ref |
|---|---|---|---|---|---|---|
| (1,2) | 1.486e-9 | 709.6× lower | **0.00113×** | 7.969e-9 | 82.5× lower | **0.00231×** |
| (0.75,1.75) | 2.592e-4 | 4.46× | 1.000× | 1.598e-6 | 115.1× | 1.211× |
| (0.5,1.5) | 0.302415 | 1.73× | 1.000× | 1.622e-5 | 127.1× | 1.043× |
| (0.25,1.25) | 0.0917513 | 4.37× | 1.000× | 5.683e-6 | 156.0× | **0.0878×** |

Seed spread max/min: Ex.1 ≤2.04×; nonlinear 3.80–5.17× (best-of-3
flatters the typical seed by up to ~2× vs median). Walls 28.99–48.07 s
(3 seeds) vs classical ref 0.0005–0.0031 s (1.5e4–6.8e4× slower).
errRMS: improved VQC beats init everywhere except fractional Ex.1,
where minimising J *destroys* accuracy: α.5 err 0.00705→0.27726 (39×
worse), α.25 0.00368→0.19257 (52×), α.75 0.00439→0.00880 (2×); only
α=1 Ex.1 improves (8.65e-4→5.85e-6). Nonlinear err improves at all
orders (11.9×–46.7× vs init). This residual-vs-error decoupling at
fractional Ex.1 is a property of the functional/basis, shared exactly
by classical optimum — it must be reported, not hidden behind J.

### 3.3 scaling_improved (Ex.1 α.5, M=4..12) + adjoint timing

VQC-imp J = 0.302415 at **every** M (ΔJ ≤ 6.1e-8 vs classical ref),
c=[1.6487,0,…,0], errRMS 0.27726 flat — while init errRMS falls to
3.15e-8 at M=12. Extra coefficients are zeroed; "scaling accuracy" does
not improve with M, it is pinned to a degenerate optimum ~10^7× worse
in error than the unrefined M=12 series. Walls (3 seeds): 27.68, 29.91,
70.56, 88.80, 124.72 s vs classical 0.0005–0.0020 s. Best-of-3 masks
failures: at M=8/10/12 one seed in three stalls at J=0.332/0.331/0.339
(~10% above optimum); only best/median look clean.
Adjoint gradient timing (4 layers, mean of 3): n=4:0.0105 s, 6:0.0139,
8:0.0209, 10:0.0286, 12:0.0369, 14:0.0497, 16:0.0721, 18:0.1720,
20:0.5864, 22:3.2421 s; fit T∝2^{0.91n} for n≥16. Vs parameter-shift
(2 layers) adjoint is 4.4× faster at n=4 rising to 5.5× at n=16, then
3.3×/1.85×/1.51× at 18/20/22 — despite double depth. **But adjoint
differentiation is a classical-simulator technique, unavailable on
quantum hardware** (parameter-shift is the hardware gradient); this is
a simulation-cost result, not a quantum-hardware scaling result. The
two timings also use different θ distributions (N(0.5,0.3) vs N(1,0.3))
and objective (Σz). Exponential wall in n is simulator statevector
cost, exactly as expected; nothing here evidences hardware scaling.

### 3.4 noise_improved (Ex.2, R=4, 2 layers retained, bound=1.0,
cosine Adam lr 0.06→0.005, 300 steps, single seed, no L-BFGS-B polish)

| Config | J | errRMS | wall | vs baseline VQC J |
|---|---|---|---|---|
| exact | 7.792e-4 | 0.00106 | 9.94 s | 1.16× lower |
| shots=1000 | 2.169e-3 | 0.01975 | 14.44 s | **2.32× worse** |
| shots=10000 | 9.801e-4 | 0.00150 | 17.23 s | **1.07× worse** |
| p=0.001 | 7.792e-4 | 0.00106 | 57.01 s | 1.16× lower |
| p=0.01 | 7.790e-4 | 0.00103 | 57.00 s | 1.25× lower |
| p=0.05 | 7.792e-4 | 0.00107 | 57.07 s | 1.79× lower |

Two opposite stories. (i) Depolarising: J invariant to ~2e-7 relative
across p∈[0,0.05] — the optimiser re-compensates the channel shrinkage
because the target z is interior, the ansatz is over-parametrised
(20 params, 4 outputs), expectations are exact (density matrix), and
the final RY layer is noiseless. Plausible, but it is *re-optimisation
under known exact noise*, not hardware robustness; single seed, no
shots combined. (ii) Finite shots: improved is **worse than baseline**
at both shot counts (bound 1.0 doubles coefficient sensitivity to shot
noise vs scale 0.5; variance ×4), errRMS 0.0198 at 1000 shots is 3.2×
worse than even the unrefined RPSM init (0.00615). Shot budget is also
large: 300 steps × 41 parameter-shift circuits × 1000/10000 shots
≈ 1.23e7 / 1.23e8 shots per run. Noise robustness claim: **not
supported for shots; narrowly supported for exact-expectation
depolarising re-optimisation on one 4-qubit problem, one seed.**

## 4. VQC vs classical Adam vs L-BFGS-B — summary ratios (identical J)

- Baseline VQC (gpu_run): worse than best classical in 15 of 17
  ablation/sweep/scaling comparisons (typical 1.5–4.5×, worst 139×);
  wins only nonlinear α=1 (0.93× ablation-long, 0.34× sweep-200, both
  vs Adam; the L-BFGS-B comparator there is tolerance-limited).
- Improved VQC vs *default-tolerance* L-BFGS-B ref: ties (1.000×) on
  all linear fractional + Ex.2, 1.04–1.21× worse on nonlinear
  α.5/α.75, apparent wins 0.00113× (Ex.1 α1), 0.00231× (nonlinear α1),
  0.0878× (nonlinear α.25). §7 shows all three wins are artefacts.
- Improved VQC has **no classical-Adam comparator** in gpu_improved;
  from gpu_run, classical Adam (200–1000 steps, ≤0.035 s) already
  reaches J within ~1.0–2.4× of improved-VQC-final on nonlinear α.5
  (4.58e-4 @1000 steps vs 1.62e-5) and beats its Adam stage.
- Cost: improved VQC total wall exceeds classical ref by
  1.5e4–8.6e4× in every comparison. There is no regime in this data
  where VQC wins on J *and* cost, or on J at any cost vs tight classical.

## 5. Methodology audit: what changed gpu_run → gpu_improved

Read from `run_gpu.py`+`qrpsm/optimise.py` vs `run_improved.py`:

| Aspect | gpu_run baseline | gpu_improved | Fair? |
|---|---|---|---|
| Parametrisation | c=1+0.5(z−z₀), reachable width-1 asymmetric box, often excluding optimum (c₅=2, c₂..₅=0 unreachable) | c=1+1.0·z, exact box [0,2]^R = classical box | Fix is correct and is the single biggest cause of improvement; it is a classical parametrisation fix, not quantum |
| Ansatz | 2 layers, 5R params | 4 layers, 9R params (same gate pattern) | More classical optimisation variables |
| Init | θ₀∼N(1,0.3), c(θ₀)=1 exact warm start | body N(0,0.25), final RY≈π/2, c≈1 only approx. (J₀ up to 8500× J_init) | Warm-start claim weakened; histories start far above init |
| Gradient | parameter-shift (hardware-valid) | adjoint (simulator-only) for ablation/sweep/scaling; parameter-shift retained in noise | Headline numbers are not hardware-realistic gradients |
| Optimiser | Adam only, lr.05 decay, 200/1000 steps | cosine Adam 200 (lr.08→.002) **+ L-BFGS-B polish on θ, maxiter 300, ftol1e-15/gtol1e-12** | Polish contributes 100–2600× of J reduction on nonlinear/integer cases |
| Seeds | 1 (20261227) | 3, best-of-3 reported, all disclosed | Best-of-3 without classical multistart = asymmetric; spread up to 5.2× |
| Classical baseline | Adam (matched steps) + L-BFGS-B maxiter=steps, default tol, 1 start | **Adam dropped**; L-BFGS-B maxiter 1000, **default tol**, 1 start | **Weakened/asymmetric**: VQC polish tol 1e-15 vs classical default (~2.2e-9 ftol); no classical multistart/tight-tol/least-squares |
| Loss weights/grid | λ_side=10, 13×13, x≥0.05 | identical | Fair |
| Noise protocol | 200 steps, scale.5 | 300 steps, bound1.0, cosine lr.06, warm init | Not like-for-like vs baseline; shots got worse anyway |
| Baseline comparator in figs | — | ablation baseline = 1000-step, sweep/scaling baseline = 200-step | Mixed budgets across figures; must be stated per figure |

Cherry-picking: seeds are consecutive/deterministic and all seed costs
are disclosed (good practice), but reporting best-of-3 as *the* result
while classical gets one default-tolerance start is selection asymmetry.
Duplicate deterministic reruns (nonlinear α1 and Ex.1 α.5 appear in both
ablation and sweep with identical J) are not independent replicates.

## 6. Claim-gate application (§6 of intake packet)

1. Provenance: **partial** — env for gpu_run only, backend version
   mis-probed, no code hash, CPU bundle absent, gpu_improved env absent.
2. Identical-functional ablation: J/grid/truncation identical ✓;
   stopping rules and budgets **not** identical ✗ (tolerances, polish,
   multistart, dropped Adam).
3. Scaling: truncation/qubits/params/J/wall together ✓; memory ✗;
   error-vs-M shows degenerate optimum (must be shown).
4. Shots/noise separate from statevector ✓; explicit counts ✓;
   single seed, no variance, no shots+noise combined ✗.
5. Trainability: **absent** — no gradient variance at any n ✗.
6. Claim gate: VQC does not win vs best classical at equal/better cost
   in any regime (§7). → Middle branch: formulation, warm-start
   refinement, nonlinear reach, residual certification. **No quantum
   advantage claim.** Classical baseline stays visible, at tight tolerance.
7. Figures: 600 DPI ✓ (§8); labels contain claims that fail the gate
   ("beats ref.", "Global box optimum", "Scaling Accuracy") ✗ until rebuilt.
8. Editorial pass: only after the above; title/abstract/Highlights must
   not carry advantage language.

## 7. Independent tight-classical check (auditor-run, local CPU)

Same `problems.py` J, box [0,2]^R, L-BFGS-B from c=1 with
ftol=1e-18/gtol=1e-14 (and cross-checked with `scipy least_squares`,
identical J), vs improved VQC best-of-3:

| Problem | Default-tol ref J (as reported) | Tight classical J | Improved VQC J | Tight wall | VQC wall (3 seeds) |
|---|---|---|---|---|---|
| Ex.1 α1 β2 | 1.315e-6 | **1.486e-9** | 1.486e-9 | 0.005 s | 35.79 s |
| Nonlinear α1 β2 | 3.453e-6 | **1.544e-9** | 7.969e-9 | 0.010 s | 47.93 s |
| Nonlinear α.25 | 6.472e-5 | **4.111e-6** | 5.683e-6 | 0.011 s | 47.41 s |
| Nonlinear α.5 | 1.556e-5 | 1.556e-5 | 1.622e-5 | 0.008 s | 47.42 s |
| Nonlinear α.75 | 1.320e-6 | 1.320e-6 | 1.598e-6 | 0.008 s | 48.07 s |
| Ex.1 α.5 / Ex.2 | = VQC | = VQC | = ref | ≤0.004 s | 36.27 / 11.92 s |

Tight classical **equals** the VQC on Ex.1 α1 (same c to 4 dp:
[1, 0.9987, 1.020, 0.8394, 1.6704]) and **beats** it 5.2× (nonlinear α1,
errRMS 6.07e-6 vs 1.85e-5) and 1.38× (nonlinear α.25). A 21-start tight
multistart (≤0.24 s) finds nothing better. Conclusion: the VQC's
apparent wins = over-parametrised θ (45 vars for 5 coefficients) +
tight-tolerance L-BFGS-B polish exploring a flat c₄/c₅ valley that
default-tolerance L-BFGS-B on c stops short of. Fully reproducible
classically in milliseconds. Any manuscript table/figure using the
default-tolerance reference as "the classical optimum" would be
referee-fatal.

## 8. Where does quantum genuinely help, per this data?

- **Nonlinear:** the formulation reaches the (near-)optimal residual on
  nonlinear problems at all α — but so does tight classical, faster and
  slightly better. Genuine content: global residual minimisation handles
  the coupled nonlinear case where sequential RPSM extraction does not;
  that is a property of the functional, not of the quantum parametrisation.
- **Spectrum/coefficients:** improved parametrisation reaches boundary
  coefficients (0 and 2) the baseline could not — a box-parametrisation
  fix. The coefficient spectra themselves (e.g. c=[1.65,0,0,0,0]) expose
  functional degeneracy at fractional orders, which is scientifically
  interesting and must be discussed honestly.
- **Noise:** exact-expectation depolarising re-optimisation invariance
  (p≤0.05, 4 qubits) is a real, narrow observation; finite-shot
  behaviour is worse than baseline. No hardware-noise conclusion available.
- **Scaling:** adjoint simulator gradients are 1.5–5.5× faster than
  parameter-shift simulation; statevector cost still grows ~2^{0.91n}.
  Accuracy does not scale (flat degenerate J, errRMS 0.277 at all M).
- **Nowhere** is there end-to-end advantage over best classical in J,
  error, wall time, or shot cost.

## 9. Inconsistent / too-good numbers flagged

1. "Beats ref." wins (710×/83×/156× vs baseline; below ref diamond in
   fig2): tolerance artefact, §7. Too good because comparator stopped early.
2. Depolarising J invariant to 2e-7 relative at p=0.05: explained by
   exact-expectation re-compensation (§3.4), but will read as a bug to
   referees unless the mechanism + noiseless final layer are stated.
3. `pennylane_lightning_gpu NOT AVAILABLE` vs lightning.gpu results (§1).
4. CPU gradient 11.1× speedup at n=16: CPU-side jump, undocumented CPU.
5. Scaling J identical at all M presented as success: it is the
   degenerate optimum; init error improves 10^6× over same range.
6. Shot-noise errRMS non-monotone (1000 vs 10000) in baseline;
   improved 1000-shot errRMS worse than no refinement. Single-seed.
7. Improved histories start at J up to 8500× J_init — "warm start"
   language must be qualified (approximate, not exact like baseline).
8. L-BFGS-B-on-θ success=False (300-cap) on all nonlinear seeds, yet
   final J quoted without that caveat in log/figures.

## 10. Figures (PIL + visual inspection)

All five: true 600 DPI PNG (dpi metadata 600.0), ~6600×2500–4250 px,
STIX serif, no label overlap at native size, professional palette.
**But** designed at figsize ≈11.2 in wide; elsarticle 5p two-column
text width ≈6.5 in (figure*), single column ≈3.14 in. At figure* width
fonts scale ×0.58: 11.2 pt titles→6.5 pt, 10.5 pt labels→6.1 pt,
8.0–8.8 pt legends/badges→4.6–5.1 pt — below readable/professional
standard. They cannot be dropped in as-is; rebuild at final size
(6.5 in or 3.14 in) with ≥8 pt effective fonts, or split panels.
Content verdicts:

- **fig1 ablation before/after (6641×4191): REBUILD.** Panel (d)
  "(beats ref.)" badge is the tolerance artefact; x-axis conflates
  baseline 1000 Adam steps with improved 200 Adam + ≤300 L-BFGS-B
  iterations of different cost; best-of-3 only, no seed spread.
  Rebuild with tight classical reference line and seed band.
- **fig2 sweep improvement (6651×2781): REBUILD.** Ref diamonds sitting
  above improved points at (1,2)/(0.25,1.25 nonlinear) encode the
  artefact; ratio badges (710×/156×…) compare against the handicapped
  baseline parametrisation. With tight ref, diamonds coincide with or
  sit below improved points — honest version still shows baseline→
  improved progress.
- **fig3 scaling+adjoint (6711×2541): REBUILD / split.** (a) "Scaling
  Accuracy" + "Eliminated truncation gap" + "Global box optimum" are
  misleading (flat degenerate J, errRMS 0.277, optimality unproven as
  labelled — though J is convex for linear Ex.1, say so or drop
  "global"); add errRMS-vs-M to show init improving. (b) adjoint fit is
  the most defensible panel; label adjoint as simulator-only, add
  repeat spread (3 repeats), drop or justify 2^{0.91n} fit range.
  Panel (b) alone, rebuilt single-column, is keepable in substance.
- **fig4 noise before/after (6591×2481): REBUILD.** (a) honestly shows
  improved worse at finite shots — keep that honesty; "Variance ∝
  bound² (4× at 10³ shots)" annotation asserts a mechanism from one
  seed. (b) "Invariant … (−44% at p=0.05)" mixes comparators (−44% is
  vs baseline, not vs p=0). Needs multi-seed bands before any claim.
- **fig5 coefficient spectrum (6651×4253): REBUILD, concept keepable.**
  Cleanest visual; reachable-interval bars explain the baseline handicap
  well. But panel (d) ref c₅=1.0 vs improved 1.42 again encodes the
  tolerance artefact (tight ref c₅≈1.63, c₄≈0.86). Rebuild with tight
  reference; consider dropping to 2 panels for two-column fit.

Selection for elsarticle two-column: at most 2–3 rebuilt figures —
sweep (honest ref), scaling/adjoint panel (b) + error-vs-M, coefficient
spectrum (2-panel). Ablation histories and noise belong in supplement
until multi-seed data exist. Prefer vector PDF for line art; if PNG,
600 DPI at final printed size.

## 11. Required before manuscript integration

1. Re-run classical references at tight tolerance (+ least_squares
   cross-check) and add classical Adam; report VQC vs best classical.
2. Report median/worst seed alongside best-of-3; multi-seed (≥5) noise
   and shot runs with variance; combined shots+noise if robustness claimed.
3. State adjoint = simulator-only; parameter-shift numbers are the
   hardware-relevant gradient cost. State shot budgets in total shots.
4. Show errRMS alongside J everywhere, especially fractional Ex.1 and
   scaling, where J-optimal ≠ accurate.
5. Fix provenance: backend version, gpu_improved environment, code hash,
   CPU bundle or drop cpu_vs_gpu claims beyond GPU timings.
6. Rebuild figures at final column size with corrected references/labels.
7. No quantum-advantage language anywhere (title/abstract/Highlights);
   frame per claim-gate middle branch.
