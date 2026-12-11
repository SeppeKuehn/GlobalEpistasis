"""
Matched-parameter comparison of three interaction structures.

Every model uses the SAME drawn community (same mu_i, beta_i, Y_i for a given seed),
the same Monod constant, the same total supplied resource and the same integration
settings. The only difference between models is the interaction structure:

  competition  : all strains draw on one shared pool of size C0
  niche        : two guilds of five, each with a private pool of size C0/2
  facilitation : one shared pool; when strain 0 is present it multiplies every other
                 strain's beta by (1 + boost)

so any difference in the diagnostics is attributable to structure, not parameters.
"""
import itertools, os, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.integrate import solve_ivp

N, K_M, C0, X0, TMAX, EPS = 10, 0.01, 1.0, 1e-4, 200.0, 1e-6
BOOST, FACIL = 0.8, 0
GA, GB = np.arange(0,5), np.arange(5,10)          # five and five: no inert strains

def community(seed):
    r=np.random.default_rng(seed)
    mu=r.uniform(0.5,0.8,N); beta=r.uniform(0.1,1.0,N)
    Y=r.lognormal(0.0,np.sqrt(np.log(1+0.20**2)),N)
    return mu,beta,Y

def run_comp(inc,mu,beta,Y):
    inc=np.asarray(inc,bool); Yv=Y.copy(); Yv[~inc]=1.0
    def od(t,y):
        C,B,*X=y; X=np.asarray(X); g=(mu*inc)*(C/(K_M+C))*X; u=g/Yv
        return np.concatenate(([-u.sum(),((beta*inc)*u).sum()],g))
    y0=np.zeros(2+N); y0[0]=C0; y0[2:][inc]=X0
    ev=lambda t,y:y[0]-EPS; ev.terminal,ev.direction=True,-1
    return solve_ivp(od,(0,TMAX),y0,events=ev,atol=1e-8,rtol=1e-6).y[1,-1]

def run_niche(inc,mu,beta,Y):
    inc=np.asarray(inc,bool); Yv=Y.copy(); Yv[~inc]=1.0
    mA=np.zeros(N); mA[GA]=1; mB=np.zeros(N); mB[GB]=1
    def od(t,y):
        CA,CB,B,*X=y; X=np.asarray(X)
        gA=(mu*inc*mA)*(CA/(K_M+CA))*X; gB=(mu*inc*mB)*(CB/(K_M+CB))*X
        uA,uB=gA/Yv,gB/Yv
        return np.concatenate(([-uA.sum(),-uB.sum(),((beta*inc)*(uA+uB)).sum()],gA+gB))
    y0=np.zeros(3+N); y0[0]=y0[1]=C0/2; y0[3:][inc]=X0     # same TOTAL resource
    ev=lambda t,y:(y[0]+y[1])-EPS; ev.terminal,ev.direction=True,-1
    return solve_ivp(od,(0,TMAX),y0,events=ev,atol=1e-8,rtol=1e-6).y[2,-1]

def run_facil(inc,mu,beta,Y):
    inc=np.asarray(inc,bool); Yv=Y.copy(); Yv[~inc]=1.0
    def od(t,y):
        C,B,*X=y; X=np.asarray(X); eb=(beta*inc).copy()
        if inc[FACIL] and X[FACIL]>1e-5:
            om=np.ones(N,bool); om[FACIL]=False; eb[om]*=(1+BOOST)
        g=(mu*inc)*(C/(K_M+C))*X; u=g/Yv
        return np.concatenate(([-u.sum(),(eb*u).sum()],g))
    y0=np.zeros(2+N); y0[0]=C0; y0[2:][inc]=X0
    ev=lambda t,y:y[0]-EPS; ev.terminal,ev.direction=True,-1
    return solve_ivp(od,(0,TMAX),y0,events=ev,atol=1e-8,rtol=1e-6).y[1,-1]

RUN={'comp':run_comp,'niche':run_niche,'facil':run_facil}

def local_spread(x,y,k=10):
    o=np.argsort(x); ys=y[o]; n=len(ys); dev=np.empty(n)
    for i in range(n):
        lo,hi=max(0,i-k//2),min(n,i+k//2+1)
        nb=np.delete(ys[lo:hi],min(i-lo,hi-lo-1)); dev[i]=abs(ys[i]-np.median(nb))
    iqr=np.subtract(*np.percentile(y,[75,25]))
    return np.median(dev)/iqr if iqr>1e-12 else np.nan

def job(a):
    model,seed,focal=a
    mu,beta,Y=community(seed); run=RUN[model]
    others=[i for i in range(N) if i!=focal]; F,dF=[],[]
    for m in itertools.product([0,1],repeat=len(others)):
        inc=np.zeros(N,bool); inc[others]=np.array(m,bool)
        f=run(inc,mu,beta,Y); inc[focal]=True
        F.append(f); dF.append(run(inc,mu,beta,Y)-f)
    F,dF=np.asarray(F),np.asarray(dF); k=F>0; F,dF=F[k],dF[k]
    if np.ptp(dF)<1e-12: return None
    p1=np.polyfit(F,dF,1); p2=np.polyfit(F,dF,2)
    rl=np.sqrt(np.mean((dF-np.polyval(p1,F))**2)); rq=np.sqrt(np.mean((dF-np.polyval(p2,F))**2))
    fwd=local_spread(F,dF); rev=local_spread(dF,F)
    return dict(model=model,seed=seed,focal=focal,slope=p1[0],
                r2=np.corrcoef(F,dF)[0,1]**2,curv=rq/rl,S=fwd,
                asym=rev/fwd if fwd and fwd>0 else np.nan)

if __name__=='__main__':
    args=[(m,s,f) for m in RUN for s in range(30) for f in range(N)]
    with Pool(min(10,os.cpu_count())) as p: rows=[r for r in p.map(job,args) if r]
    pd.DataFrame(rows).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", 'matched30.csv'),index=False); print('done',len(rows),'plots')
