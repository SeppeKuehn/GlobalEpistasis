"""
Species removal vs species addition (cf. Reddy & Desai 2021).

Every enumerated pair (background S, augmented community S u {j}) supplies BOTH
experiments, so no extra simulation is needed beyond the addition assay:

  addition :  x = F(S)        y = F(S u j) - F(S)
  removal  :  x = F(S u j)    y = F(S) - F(S u j)

The x axis for removal is the function of the *intact* community, the one containing j.
That is the analogue of "background fitness" in a reversion experiment: the state you
measure before the perturbation.

Under the resource-partitioning argument, with alpha_j the share of resource claimed by j,

  addition slope = -alpha_j
  removal  slope = +alpha_j / (1 - alpha_j)

i.e. opposite in sign and larger in magnitude, and both lines cross zero at the same
point C0 * phi_j. This differs from the Reddy-Desai result, where a mutation and its
reversion share the same negative slope.

Communities are rebuilt from epistasis_results.csv, so these are the same 14 x 10 targets
shown in the competition figure.
"""
import itertools, os, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.integrate import solve_ivp

K_M, C0, X0, TMAX, EPS, N = 0.01, 1.0, 1e-4, 100.0, 1e-6, 10

def _find(f):
    for p in (f, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", f)):
        if os.path.exists(p): return p
    raise FileNotFoundError(f)

def odes(t, y, mu, be, Y):
    C, B, *X = y
    g = mu*(C/(K_M+C))*np.asarray(X); u = g/Y
    return np.concatenate(([-u.sum(), (be*u).sum()], g))

def run(inc, mu, be, Y):
    inc = np.asarray(inc, bool); Yv = Y.copy(); Yv[~inc] = 1.0
    y0 = np.zeros(2+N); y0[0] = C0; y0[2:][inc] = X0
    ev = lambda t, y, *a: y[0]-EPS; ev.terminal, ev.direction = True, -1
    return solve_ivp(odes,(0,TMAX),y0,args=(mu*inc,be*inc,Yv),events=ev,
                     atol=1e-8,rtol=1e-6).y[1,-1]

def job(a):
    cid, j, mu, be, Y, alpha = a
    others = [i for i in range(N) if i != j]
    F, dF = [], []
    for m in itertools.product([0,1], repeat=len(others)):
        inc = np.zeros(N,bool); inc[others] = np.array(m,bool)
        f = run(inc,mu,be,Y); inc[j] = True
        F.append(f); dF.append(run(inc,mu,be,Y)-f)
    F, dF = np.asarray(F), np.asarray(dF)
    k = F > 0; F, dF = F[k], dF[k]         # drop the empty background / lone-j pair
    Fp = F + dF                            # intact community, containing j
    pa = np.polyfit(F, dF, 1)              # addition
    pr = np.polyfit(Fp, -dF, 1)            # removal
    return dict(community=cid, species=j, alpha=alpha,
                add_slope=pa[0], add_pred=-alpha,
                rem_slope=pr[0], rem_pred=alpha/(1-alpha),
                add_r2=np.corrcoef(F,dF)[0,1]**2,
                rem_r2=np.corrcoef(Fp,-dF)[0,1]**2,
                add_x0=-pa[1]/pa[0], rem_x0=-pr[1]/pr[0])

if __name__ == "__main__":
    res = pd.read_csv(_find("epistasis_results.csv"))
    args = []
    for cid, g in res.groupby("community"):
        g = g.sort_values("species")
        mu, be, Y = g["mu"].values, g["beta"].values, g["Y"].values
        for _, r in g.iterrows():
            args.append((cid, int(r["species"]), mu, be, Y, r["alpha_theory"]))
    with Pool(min(10, os.cpu_count())) as p:
        rows = p.map(job, args)
    pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "removal_vs_addition.csv"), index=False)
    print("wrote removal_vs_addition.csv", len(rows), "targets")
