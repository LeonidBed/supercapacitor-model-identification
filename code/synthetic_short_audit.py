"""Reproducible numerical audit: exact forward response, linear coefficient
recovery, direct three-increment capacitance formulas, no nonlinear fit."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import erfcx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]
DATA=P/'data'; FIG=P/'figures'
DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
rng=np.random.default_rng(20261218)
NMC=3000
truth=np.array([.059801,.043969,3.881,7.571,2.779,507.79])
R0,DR,TR,C0,DC,TC=truth
CI=C0+DC
c=1/CI; d=1/C0-c; lam=CI/(C0*TC)
def R(t,rr=R0,dr=DR,tr=TR):
    return rr+dr*(1-erfcx(np.sqrt(np.maximum(np.asarray(t),0)/tr)))
def B(t):
    t=np.asarray(t)
    return c*t+d/lam*(-np.expm1(-lam*t))
def G(t):return R(t)+B(t)
def r_from_coeff(co,W):
    co=np.atleast_2d(co)
    b0,b1,b2,b3=(co[:,k]/W**(k/2) for k in range(4))
    with np.errstate(invalid='ignore',divide='ignore'):
        tr=2*b1/(3*b3)
        dr=b1*np.sqrt(np.pi*tr)/2
        c0_est=1/(b2+dr/tr)
    out=np.array([b0,dr,tr,c0_est]).T
    good=np.all(np.isfinite(out)&(out>0),axis=1)&(b1>0)&(b3>0)
    out[~good]=np.nan
    return out
def cap_from_ends(t,values,rp):
    # values normalized by known current; t four equal-spaced times
    rp=np.atleast_2d(rp);v=np.atleast_2d(values)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        gr=rp[:,0,None]+rp[:,1,None]*(1-erfcx(np.sqrt(t[None,:]/rp[:,2,None])))
        w=np.diff(v-gr,axis=1)/(t[1]-t[0])
        q=(w[:,1]-w[:,2])/(w[:,0]-w[:,1])
        l=-np.log(q)/(t[1]-t[0])
        cc=(w[:,1]-q*w[:,0])/(1-q)
        dd=(w[:,0]-cc)*np.exp(l*t[0])*(l*(t[1]-t[0]))/(1-q)
        cstart=1/(cc+dd);cinf=1/cc
        dc=cinf-cstart;tc=(cc+dd)/(cc*l)
    out=np.array([cstart,dc,tc]).T
    good=np.all(np.isfinite(out)&(out>0),axis=1)&(q>0)&(q<1)&(w[:,0]>w[:,1])&(w[:,1]>w[:,2])
    out[~good]=np.nan
    return out
def statistics(arr,ref,names,base):
    ok=np.all(np.isfinite(arr),axis=1)
    res=dict(base,valid_pct=100*ok.mean())
    for j,k in enumerate(names):
        a=arr[ok,j]
        if len(a):
            lo,med,hi=np.percentile(a,[2.5,50,97.5])
            res.update({k+'_q025':lo,k+'_median':med,k+'_q975':hi,k+'_median_abs_rel_pct':100*np.median(np.abs(a/ref[j]-1))})
        else:res.update({k+'_q025':np.nan,k+'_median':np.nan,k+'_q975':np.nan,k+'_median_abs_rel_pct':np.nan})
    return res
rrows=[]; saved={}
for degree in [4,6]:
 for W in [.1,.25,.5,1.,1.5]:
    t=np.arange(1,int(round(W/.0002))+1)*.0002
    X=np.column_stack([(t/W)**(k/2) for k in range(degree+1)])
    pinv=np.linalg.pinv(X);coef=pinv@G(t)
    # Exact multivariate normal for coefficient noise: P epsilon ~ N(0,sigma^2 P P^T).
    # Generate via SVD to avoid numerical loss of positive definiteness.
    u,s,vt=np.linalg.svd(X,full_matrices=False)
    L=vt.T/s
    for I in [.017,.1]:
      for sig in [0,.001,.01,.1,.5,1.0]:
        coeff=coef+(sig/1000/I)*(rng.standard_normal((NMC,degree+1))@L.T)
        r=r_from_coeff(coeff,W)
        row=statistics(r,[R0,DR,TR,C0],['R0','dR','tauR','C0_short'],dict(degree=degree,W_s=W,dt_s=.0002,I_A=I,sigma_mV=sig,condition=np.linalg.cond(X)))
        rrows.append(row)
        if degree==4 and W==1. and I==.1: saved[sig]=r
pd.DataFrame(rrows).to_csv(DATA/'synthetic_short.csv',index=False)
crows=[];joint=[]
for H in [50,120,200,400]:
 t=np.arange(4)*H
 for sig in [0,.001,.01,.1,.5,1.]:
    I=.017
    u=G(t)+rng.normal(0,sig/1000/I,(NMC,4))
    exact=np.broadcast_to(truth[:3],(NMC,3))
    cap=cap_from_ends(t,u,exact)
    crows.append(statistics(cap,truth[3:],['C0','dC','tauC'],dict(H_s=H,T_s=3*H,I_A=I,sigma_mV=sig,R_assumed_exact=True)))
    r=saved[sig][:,:3]
    cp=cap_from_ends(t,u,r)
    combined=np.column_stack([r,cp])
    combined[~np.all(np.isfinite(combined),axis=1)]=np.nan
    joint.append(statistics(combined,truth,['R0','dR','tauR','C0','dC','tauC'],dict(H_s=H,T_s=3*H,I_short_A=.1,W_s=1.,I_long_A=I,sigma_mV=sig)))
pd.DataFrame(crows).to_csv(DATA/'synthetic_cap.csv',index=False)
pd.DataFrame(joint).to_csv(DATA/'synthetic_sequential.csv',index=False)

# Figures (all vector PDF)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.25,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
rs=pd.DataFrame(rrows);cs=pd.DataFrame(crows)
fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
for W in [.25,.5,1.,1.5]:
 q=rs.query('degree==4 and I_A==0.1 and W_s==@W and sigma_mV>0')
 ax[0].semilogx(q.sigma_mV,q.valid_pct,'o-',label=f'$W={W:g}$ с')
ax[0].set(xlabel='СКВ шуму напруги, мВ',ylabel='Частка допустимих оцінок, %',ylim=(-3,103));ax[0].legend(fontsize=8)
for H in [50,120,200,400]:
 q=cs.query('H_s==@H and sigma_mV>0')
 ax[1].semilogx(q.sigma_mV,q.valid_pct,'o-',label=f'$h={H}$ с')
ax[1].set(xlabel='СКВ шуму напруги, мВ',ylabel='Частка допустимих оцінок, %',ylim=(-3,103));ax[1].legend(fontsize=8)
fig.savefig(FIG/'sc_mc_admissibility.pdf');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
for W in [.25,.5,1.,1.5]:
 q=rs.query('degree==4 and I_A==0.1 and W_s==@W and sigma_mV>0')
 ax[0].loglog(q.sigma_mV,q.tauR_median_abs_rel_pct,'o-',label=f'$W={W:g}$ с')
ax[0].set(xlabel='СКВ шуму напруги, мВ',ylabel=r'Медіана $|\widehat\tau_R/\tau_R-1|$, %');ax[0].legend(fontsize=8)
for H in [50,120,200,400]:
 q=cs.query('H_s==@H and sigma_mV>0')
 ax[1].loglog(q.sigma_mV,q.tauC_median_abs_rel_pct,'o-',label=f'$h={H}$ с')
ax[1].set(xlabel='СКВ шуму напруги, мВ',ylabel=r'Медіана $|\widehat\tau_C/\tau_C-1|$, %');ax[1].legend(fontsize=8)
fig.savefig(FIG/'sc_mc_error.pdf');plt.close(fig)
print('R: noiseless and 0.01/0.1 mV, I=100mA degree4')
print(rs.query('degree==4 and I_A==0.1 and W_s in [0.25,0.5,1.,1.5] and sigma_mV in [0,0.01,0.1]')[['W_s','sigma_mV','condition','valid_pct','R0_median','dR_median','tauR_median','tauR_median_abs_rel_pct']].round(4).to_string(index=False))
print('CAP')
print(cs.query('H_s in [50,200,400] and sigma_mV in [0,0.1,1.]')[['H_s','sigma_mV','valid_pct','C0_median','dC_median','tauC_median','tauC_median_abs_rel_pct']].round(4).to_string(index=False))
