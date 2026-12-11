"""Per-target r^2 and RMSE(linear)/RMSE(quadratic) for the SI sweep figures.
Reproduces the communities of the notebook cells exactly (rng seed = row + 42)."""
import itertools, os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.integrate import solve_ivp

K_M, C0, X0, TMAX, EPS = 0.01, 1.0, 1e-4, 100.0, 1e-6
SIGMA = np.sqrt(np.log(1 + 0.20**2))
MU_RANGES = [(0.5,0.8),(0.4,0.9),(0.3,1.0),(0.1,1.2)]

def community(row, n):
    rng = np.random.default_rng(row + 42)
    mu   = rng.uniform(*MU_RANGES[row], n)
    beta = rng.uniform(0.1, 1.0, n)
    Y    = rng.lognormal(mean=0.0, sigma=SIGMA, size=n)
    return mu, beta, Y

def odes(t, y, mu, be, Y, n):
    C, B, *X = y
    g = mu * (C/(K_M+C)) * np.asarray(X); u = g/Y
    return np.concatenate(([-u.sum(), (be*u).sum()], g))

def run(inc, mu, be, Y, n):
    inc = np.asarray(inc, bool)
    y0 = np.zeros(2+n); y0[0] = C0; y0[2:][inc] = X0
    ev = lambda t,y,*a: y[0]-EPS; ev.terminal = True
    sol = solve_ivp(odes,(0,TMAX),y0,args=(mu*inc,be*inc,Y,n),events=ev,atol=1e-8,rtol=1e-6)
    return sol.y[1,-1], sol

def job(a):
    row, j, n = a
    mu, be, Y = community(row, n)
    _, sol = run(np.ones(n,bool), mu, be, Y, n)          # alpha_j from the full community
    alpha = ((sol.y[2+j,-1]-X0)/Y[j])/C0
    others = [i for i in range(n) if i != j]
    F, dF = [], []
    for m in itertools.product([0,1], repeat=len(others)):
        inc = np.zeros(n,bool); inc[others] = np.array(m,bool)
        f,_ = run(inc,mu,be,Y,n); inc[j] = True
        fp,_ = run(inc,mu,be,Y,n)
        F.append(f); dF.append(fp-f)
    F, dF = np.asarray(F), np.asarray(dF); k = F > 0; F, dF = F[k], dF[k]
    p1 = np.polyfit(F,dF,1); p2 = np.polyfit(F,dF,2)
    rl = np.sqrt(np.mean((dF-np.polyval(p1,F))**2))
    rq = np.sqrt(np.mean((dF-np.polyval(p2,F))**2))
    return dict(row=row, species=j, n_species=n, mu=mu[j], beta=be[j], Y=Y[j],
                alpha=alpha, slope=p1[0], r2=np.corrcoef(F,dF)[0,1]**2,
                rmse_ratio=rl/rq if rq>0 else np.nan)

if __name__ == "__main__":
    n = int(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", f"si_stats_{n}sp.csv")
    args = [(r,j,n) for r in range(len(MU_RANGES)) for j in range(n)]
    with Pool(min(10,os.cpu_count())) as p:
        rows = p.map(job, args)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows), "targets")
