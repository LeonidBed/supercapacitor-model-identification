"""Synthetic two-record sequential experiment: block means, weak pulse moments,
algebraic updates and independent switching jump. No nonlinear fit."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import erfcx
from scipy.optimize import brentq
P=Path(__file__).resolve().parents[1]; DATA=P/'data'
# Import ONLY definitions; avoid running previous calculations at import.
# Shared methods in practical_identification.py are reproduced here in a standalone form.
true=np.array([.059801,.043969,3.881,7.571,2.779,507.79])
names=['R0','dR','tauR','C0','dC','tauC']
def aux(cpar):
    c0,dc,tc=cpar;ci=c0+dc;return 1/ci,1/c0-1/ci,ci/(c0*tc)
def R(t,rr,dr,tr):return rr+dr*(-(erfcx(np.sqrt(t/tr))-1))
def G(t,p):
    c,d,l=aux(p[3:]);return R(t,*p[:3])+c*t+d*(-np.expm1(-l*t))/l
def cap_est(t,y,m=4):
    t=t.reshape(m,-1); means=y.reshape(m,-1).mean(axis=1);h=t[1,0]-t[0,0]
    s=np.diff(means,n=2);q=s[1:].sum()/s[:-1].sum()
    if not(0<q<1):return None
    l=-np.log(q)/h
    H=(-np.expm1(-l*t)/l).mean(axis=1)
    _,c,d=np.linalg.lstsq(np.c_[np.ones(m),t.mean(axis=1),H],means,rcond=None)[0]
    if min(c,d)<=0:return None
    return np.array([1/(c+d),1/c-1/(c+d),(c+d)/(c*l)])
def weak_ops(t,T):
    dt=t[1]-t[0];post=len(t)*dt; M=[];Mp=[]
    for h in np.geomspace(max(10*dt,.05),post/5,9):
        for x in np.geomspace(1.03*h,post-h,15):
            u=(t-x)/h;m=abs(u)<1;v=u[m]
            a=np.zeros(len(t));b=a.copy()
            a[m]=(1-v*v)**4*dt;b[m]=-8*v*(1-v*v)**3/h*dt
            M.append(a);Mp.append(b)
    M=np.array(M);Mp=np.array(Mp);w=1/np.sqrt(np.sum(Mp*Mp,axis=1))
    Q=np.linalg.qr((w[:,None]*M)@np.c_[np.ones(len(t)),t**(-.5)-(t+T)**(-.5)])[0]
    P0=np.eye(len(Q))-Q@Q.T
    return P0@(w[:,None]*M),-P0@(w[:,None]*Mp)
def r_est(t,y,T,l,L,D):
    # same covariance structure as uncorrected weak estimator, with variable lambda
    g=-np.expm1(-l*t)/l
    v=L@g;v=v/np.linalg.norm(v);a=L@y;b=D@y
    a-=v*(v@a);b-=v*(v@b)
    alpha=(a@b)/(a@a)
    if not np.isfinite(alpha) or alpha<=0:return None
    H=erfcx(np.sqrt(alpha*t))-erfcx(np.sqrt(alpha*(t+T)))
    coef=np.linalg.lstsq(np.c_[np.ones(len(t)),g,H],y,rcond=None)[0]
    if coef[2]<=0:return None
    return np.array([coef[2],1/alpha])
# Independent input records (zero initial memory), 0.1 A for 20 s plus 30 s measured
# relaxation, long 0.017 A for 600 s, 1200 equally spaced points.
# For R0: 40 pre-switch and 5 post-switch observations; known ideal switching time.
T=20.;Is=.1;Il=.017;dt=.01
x=(np.arange(3000)+.5)*dt;t=(np.arange(1200)+.5)*.5;tf=(np.arange(5)+.5)*.0002
L,D=weak_ops(x,T)
rng=np.random.default_rng(418122026); n=2000
# Optional exact conditional monotone estimator via a positive contrast.
# Construct a finite-difference filter (1-E_h)(E_h-q)^2, where E_h is a shift.
# Use discrete equal-width bins. For numerical ratio evaluation evaluate same sample times.
h=2.;lag=1.;xx=np.arange(.105,.505,.01)
starts=np.r_[np.arange(4)*h,lag+np.arange(4)*h]
indices=np.rint((starts[:,None]+xx[None,:])/dt-.5).astype(int)
tx=x[indices]
def ratio_est(y,l):
    q=np.exp(-l*h); weights=np.array([q*q,-q*q-2*q,1+2*q,-1])
    m=y[indices].mean(axis=1);p1=weights@m[:4];p2=weights@m[4:]
    if not(0<p2<p1):return None
    ratio=p2/p1
    def moments(tau):
        z=(erfcx(np.sqrt(tx/tau))-erfcx(np.sqrt((tx+T)/tau))).mean(axis=1)
        return weights@z[:4],weights@z[4:]
    def f(logtau):
        a,b=moments(np.exp(logtau));return b/a-ratio
    lo,hi=np.log(.001),np.log(1e4)
    if f(lo)*f(hi)>=0:return None
    tau=np.exp(brentq(f,lo,hi,xtol=1e-10)); dr=p1/moments(tau)[0]
    return np.array([dr,tau]) if dr>0 else None
def summarise(a,p,base):
    ok=np.isfinite(a).all(axis=1); b=base|{'valid_pct':100*ok.mean()}
    for k,z in enumerate(names):
        if ok.any():
            v=a[ok,k];b[z+'_median']=np.median(v);b[z+'_medAE_pct']=100*np.median(abs(v/p[k]-1));b[z+'_q025'],b[z+'_q975']=np.percentile(v,[2.5,97.5])
    return b
rows=[];holdout=[]
for scenario,p in [('reference',true),('perturbed',true*np.array([1.25,.7,1.7,.85,1.2,.6]))]:
    for sig in [0,.01,.1,.5,1.]:
        nu=sig/1000
        # Simulate independent constant offsets. They cancel in contrasts and in the jump.
        off_short=.002;off_long=-.001
        yp=G(x+T,p)-G(x,p)+off_short/Is+rng.normal(0,nu/Is,(n,len(x)))
        yl=G(t,p)+off_long/Il+rng.normal(0,nu/Il,(n,len(t)))
        ypre=off_short+rng.normal(0,nu,(n,40))
        yfront=Is*G(tf,p)+off_short+rng.normal(0,nu,(n,5))
        jump=(yfront.mean(axis=1)-ypre.mean(axis=1))/Is
        for method in ['weak','positive contrast']:
            result=np.full((n,6),np.nan);convergence=np.full((n,3),np.nan)
            for j in range(n):
                cp=cap_est(t,yl[j]) # initial slow estimate; intercept absorbs constant R
                if cp is None:continue
                for k in range(3):
                    l=aux(cp)[2]
                    rp=r_est(x,yp[j],T,l,L,D) if method=='weak' else ratio_est(yp[j],l)
                    if rp is None:break
                    cpnew=cap_est(t,yl[j]-R(t,0,*rp))
                    if cpnew is None:break
                    convergence[j,k]=abs(aux(cpnew)[2]/l-1)
                    cp=cpnew
                else:
                    rp0=jump[j]-(G(tf,np.r_[0.,rp,cp])).mean()
                    if rp0>0:result[j]=np.r_[rp0,rp,cp]
            rows.append(summarise(result,p,dict(scenario=scenario,sigma_mV=sig,method=method,passes=3,n=n,
               final_lambda_change_median_pct=100*np.nanmedian(convergence[:,2]))))
            # Independent synthetic prediction: pulse 50 mA for 60 s, 60..180s relaxation.
            # Absolute voltage RMS to noiseless truth; no re-identification using this record.
            times=np.arange(.25,180,.5); Ttest=60; canonical=.05*(G(times,p)-np.where(times>=Ttest,G(np.maximum(times-Ttest,0),p),0))
            jgood=np.flatnonzero(np.isfinite(result).all(axis=1)); errs=[]
            for j in jgood:
                pp=result[j]; yhat=.05*(G(times,pp)-np.where(times>=Ttest,G(np.maximum(times-Ttest,0),pp),0))
                errs.append(np.sqrt(np.mean((yhat-canonical)**2))*1000)
            holdout.append(dict(scenario=scenario,sigma_mV=sig,method=method,valid_pct=100*len(jgood)/n,
              holdout_RMSE_median_mV=np.median(errs) if errs else np.nan,
              holdout_RMSE_q975_mV=np.quantile(errs,.975) if errs else np.nan))
            print(scenario,sig,method,rows[-1]['valid_pct'],rows[-1].get('tauR_medAE_pct'),rows[-1].get('tauC_medAE_pct'),holdout[-1]['holdout_RMSE_median_mV'],flush=True)
pd.DataFrame(rows).to_csv(DATA/'joint_analytic.csv',index=False)
pd.DataFrame(holdout).to_csv(DATA/'joint_holdout.csv',index=False)
