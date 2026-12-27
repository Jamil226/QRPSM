import json,sys,time,numpy as np
sys.path.insert(0,'server-results/qrpsm-server-package')
from qrpsm.problems import Ex1Problem,Ex2Problem,NonlinearProblem
from scipy.optimize import minimize
probs=[]
for a,b in [(1,2),(.75,1.75),(.5,1.5),(.25,1.25)]:
    probs.append((f"ex1_alpha{a}_beta{b}",Ex1Problem(a,b,M=5)))
    probs.append((f"nonlinear_alpha{a}_beta{b}",NonlinearProblem(a,b,M=5)))
probs.append(("ex2_alpha1.0_beta2.0",Ex2Problem()))
out={}
for name,p in probs:
    R=p.R if hasattr(p,'R') else len(p.Phi)
    t=time.time()
    r=minimize(lambda c:p.cost_and_grad(c),np.ones(R),jac=True,method='L-BFGS-B',bounds=[(0,2)]*R,options=dict(maxiter=1000,ftol=1e-18,gtol=1e-14))
    wall=time.time()-t
    err=p.error_vs(r.x,p.reference)
    out[name]=dict(cost=float(r.fun),coeffs=r.x.tolist(),wall=wall,error_rms=float(err['rms']) if isinstance(err,dict) else float(err[0]),residual_rms=float(p.residual_rms(r.x)))
    print(name,f"J={r.fun:.6e} err={out[name]['error_rms']:.4e} wall={wall:.4f} c={np.round(r.x,4)}")
json.dump(out,open('server-results/tight_classical.json','w'),indent=1)
