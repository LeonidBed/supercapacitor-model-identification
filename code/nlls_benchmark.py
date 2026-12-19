"""Paired synthetic benchmark. No laboratory data or fit of archive data.
The NLLS method is a comparator; the integral estimate is independent.
Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/nlls_benchmark.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import robust_identification as ri
import time

ROOT=Path(__file__).resolve().parents[1]
N=150
SEED=20261221
rng=np.random.default_rng(SEED)
# Same 4245 time stamps and two offsets as the published Fisher calculation.
gs=np.r_[ri.tp,ri.tf,ri.T+ri.x]
gl=ri.t
records=[(gs,ri.IS,ri.T),(gl,ri.IL,1e9)]
ns=len(gs)
# Positivity enforced in log coordinates, broad bounds common to every start.
lo=np.array([1e-5,1e-5,.005,.2,.001,.05])
hi=np.array([2.,2.,2000.,100.,100.,20000.])
nominal=np.array([.08,.05,2.,8.,3.,300.])
random_lo=np.array([.02,.01,.5,4.,.5,40.])
random_hi=np.array([.2,.15,20.,15.,8.,1000.])
# Common fixed starts, generated once, not chosen using true parameters.
starts=[nominal,*np.exp(rng.uniform(np.log(random_lo),np.log(random_hi),(2,6)))]
def center(v):
    a,b=v[:ns],v[ns:]
    return np.concatenate([a-a.mean(axis=0),b-b.mean(axis=0)],axis=0)
def pulse(g,I,T,p):
    def H(z):
        return np.where(z>=0,ri.G(np.maximum(z,0),p),0.)
    return I*(H(g)-H(g-T))
def signal(p):
    return np.concatenate([pulse(g,I,T,p) for g,I,T in records])
def jac(p):
    return np.vstack([I*(ri.stepJ(g,p)-ri.stepJ(g-T,p)) for g,I,T in records])
# Verify analytic log-coordinate Jacobian independently by centered differences.
for p in (ri.REF,ri.PERT,ri.CLOSE):
    h=1e-5
    jj=jac(p)
    fd=np.column_stack([(signal(p*np.exp(h*np.eye(6)[i]))-signal(p*np.exp(-h*np.eye(6)[i])))/(2*h) for i in range(6)])
    err=np.linalg.norm(jj-fd,axis=0)/np.linalg.norm(fd,axis=0)
    assert max(err)<3e-5,err
print("Analytic Jacobian checked; nominal/random starts",np.array(starts),flush=True)

def fit(y,sigma,start):
    if start is None or not np.isfinite(start).all() or (start<=0).any():
        return None
    loglo,loghi=np.log(lo),np.log(hi)
    x0=np.clip(np.log(start),loglo+1e-7,loghi-1e-7)
    yc=center(y)
    a=time.perf_counter()
    try:
        sol=least_squares(lambda lp:(center(signal(np.exp(lp)))-yc)/sigma,
                          x0,jac=lambda lp:center(jac(np.exp(lp)))/sigma,
                          bounds=(loglo,loghi),method='trf',x_scale='jac',
                          max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-8)
        return dict(p=np.exp(sol.x),converged=bool(sol.success),boundary=bool(np.any(sol.x-loglo<1e-4) or np.any(loghi-sol.x<1e-4)),
                    cost=2*sol.cost,nfev=sol.nfev,seconds=time.perf_counter()-a)
    except (ValueError,FloatingPointError,RuntimeError) as e:
        return None

def valid(q):
    return q is not None and q['converged'] and not q['boundary'] and np.isfinite(q['p']).all()

def stats(p,q):
    if q is None:
        return {}
    return {n:v for n,v in zip(ri.NAMES,q['p'])}|dict(converged=q['converged'],boundary=q['boundary'],valid=valid(q),cost=q['cost'],nfev=q['nfev'],seconds=q['seconds'])

def ir_record(p,y,q,sig):
    if not np.isfinite(q).all():
        return None
    return dict(p=q,converged=True,boundary=False,cost=np.sum((center(signal(q)-y)/sig)**2),nfev=0,seconds=np.nan)

def benchmark():
    rows=[]
    for scenario,p in [('reference',ri.REF),('perturbed',ri.PERT)]:
        truth=signal(p)
        offsets=np.r_[np.full(ns,.002),np.full(len(gl),-.001)]
        for sigmv in [.1,.5,1.]:
            sig=sigmv/1000
            y=truth+offsets+rng.normal(0,sig,(N,len(truth)))
            ypre=y[:,:len(ri.tp)]
            yf=y[:,len(ri.tp):len(ri.tp)+len(ri.tf)]
            yp=y[:,len(ri.tp)+len(ri.tf):ns]/ri.IS
            yl=y[:,ns:]/ri.IL
            jump=(yf.mean(axis=1)-ypre.mean(axis=1))/ri.IS
            var=ypre.var(axis=1,ddof=1)/ri.IS**2
            integ=ri.run(yp,yl,jump,np.zeros(N),'raw',passes=3)[3]
            integ_eiv=ri.run(yp,yl,jump,var,'corrected',passes=3)[3]
            for j in range(N):
                f=[fit(y[j],sig,s) for s in starts]
                # Minimum cost among converged interior results. If none, flag as invalid.
                chosen=min([q for q in f if valid(q)],key=lambda q:q['cost'],default=None)
                # No fallback to generic start: report loss of availability explicitly.
                hybrid=fit(y[j],sig,integ[j])
                for method,q in [('integral',ir_record(p,y[j],integ[j],sig)),('integral_EIV',ir_record(p,y[j],integ_eiv[j],sig)),('NLLS_one',f[0]),('NLLS_three',chosen),('NLLS_integral',hybrid)]:
                    row=dict(scenario=scenario,noise_mV=sigmv,replicate=j,method=method,valid=False,converged=False,boundary=False)
                    row.update(stats(p,q))
                    if q is not None and method=='NLLS_three':
                        row['seconds']=sum(z['seconds'] for z in f if z is not None)
                        row['nfev']=sum(z['nfev'] for z in f if z is not None)
                    rows.append(row)
            print('done',scenario,sigmv,flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'data/nlls_replicates.csv',index=False)
    out=[]
    for (sc,noise,method),d in df.groupby(['scenario','noise_mV','method'],sort=False):
        p=ri.REF if sc=='reference' else ri.PERT
        st=d[d.valid];a=st[ri.NAMES].to_numpy()
        row=dict(scenario=sc,noise_mV=noise,method=method,n=len(d),valid_pct=100*len(st)/len(d),converged_pct=100*d.converged.mean(),boundary_pct=100*d.boundary.mean(),
                 median_nfev=st.nfev.median(),median_seconds=st.seconds.median() if st.seconds.notna().any() else np.nan)
        e=100*(a/p-1)
        for i,n in enumerate(ri.NAMES):
            z=e[:,i]
            row.update({n+'_bias_pct':np.median(z) if len(z) else np.nan,n+'_medAE_pct':np.median(abs(z)) if len(z) else np.nan,n+'_SD_pct':np.std(z,ddof=1) if len(z)>1 else np.nan,n+'_RMSE_pct':np.sqrt(np.mean(z*z)) if len(z) else np.nan})
        row['median_reduced_chisq']=st.cost.median()/(len(gs)+len(gl)-8)
        # Independent noiseless prediction under different supplied pulse.
        tt=np.arange(.25,180,.5);u=pulse(tt,.05,60,p)
        row['holdout_RMSE_med_mV']=np.median([1000*np.sqrt(np.mean((pulse(tt,.05,60,v)-u)**2)) for v in a]) if len(a) else np.nan
        out.append(row)
    res=pd.DataFrame(out)
    res.to_csv(ROOT/'data/nlls_summary.csv',index=False)
    print(res[['scenario','noise_mV','method','valid_pct','tauR_medAE_pct','tauR_SD_pct','tauR_RMSE_pct','tauR_bias_pct','median_nfev','holdout_RMSE_med_mV']].to_string(index=False),flush=True)
    # Paired same realizations for comparison of initialization, no survivorship surprise.
    paired=[]
    for (sc,noise),d in df.groupby(['scenario','noise_mV']):
        d=d.set_index(['replicate','method'])
        t=d['tauR'].unstack(); good=d['valid'].unstack()
        p=(ri.REF if sc=='reference' else ri.PERT)[2]
        for a,b in [('integral','NLLS_integral'),('NLLS_one','NLLS_integral'),('NLLS_three','NLLS_integral')]:
            k=good[a]&good[b]
            ea=100*(t.loc[k,a]/p-1);eb=100*(t.loc[k,b]/p-1)
            paired.append(dict(scenario=sc,noise_mV=noise,method_a=a,method_b=b,n=int(k.sum()),medAE_a=np.median(abs(ea)),medAE_b=np.median(abs(eb)),fraction_improved=np.mean(abs(eb)<abs(ea))))
    pd.DataFrame(paired).to_csv(ROOT/'data/nlls_paired.csv',index=False)

if __name__=='__main__':
    benchmark()
