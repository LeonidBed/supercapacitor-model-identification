"""Exact sensitivities, candidate-design CRLB, linear weak-form identification and
block-averaged capacitance identification; no nonlinear parameter optimization.
All measurements here are synthetic unless explicitly labeled historical.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import erfcx
from scipy.linalg import eigh
from scipy.stats import trim_mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]; DATA=P/'data'; FIG=P/'figures'
DATA.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
TRUE=np.array([.059801,.043969,3.881,7.571,2.779,507.79])
NAMES=['R0','dR','tauR','C0','dC','tauC']
R0,DR,TR,C0,DC,TC=TRUE
rng=np.random.default_rng(20261219)
NMC=2000
def aux(p):
    r,dr,tr,c0,dc,tc=p
    ci=c0+dc
    return 1/ci,1/c0-1/ci,ci/(c0*tc)
def step(t,p=TRUE,return_sens=False):
    """Step response, analytic derivatives w.r.t. log(original parameters)."""
    t=np.asarray(t,dtype=float); tt=np.maximum(t,0)
    r,dr,tr,c0,dc,tc=p; ci=c0+dc
    c,d,l=aux(p); x=np.sqrt(tt/tr); f=erfcx(x); y=l*tt
    h=-np.expm1(-y)/l
    # stable derivative in lambda
    hl=(np.expm1(-y)+y*np.exp(-y))/l**2
    small=y<.001
    hl[small]=tt[small]**2*(-.5+y[small]/3-y[small]**2/8+y[small]**3/30)
    g=r+dr*(1-f)+c*tt+d*h
    g=np.where(t>=0,g,0)
    if not return_sens:return g
    J=np.column_stack([np.ones_like(t)*r,dr*(1-f),dr*(x*x*f-x/np.sqrt(np.pi)),
        c0*(-tt/ci**2+(-1/c0**2+1/ci**2)*h+d*hl*l*(1/ci-1/c0)),
        dc*(-tt/ci**2+h/ci**2+d*hl*l/ci),
        -d*hl*l])
    J[t<0,:]=0
    return g,J
def pulse(t,I,T,p=TRUE,return_sens=False):
    if return_sens:
        a,da=step(t,p,True); b,db=step(t-T,p,True)
        return I*(a-b),I*(da-db)
    return I*(step(t,p)-step(t-T,p))
# Numerical derivative validation, including times immediately after both switches.
tcheck=np.array([-.1,0.,.0001,.003,.5,3.,10.,100.,155.76,155.8,400.,1200.])
analytic=pulse(tcheck,.017,155.76,TRUE,True)[1]
numeric=np.column_stack([(pulse(tcheck,.017,155.76,TRUE*np.exp(np.eye(6)[j]*1e-5))-pulse(tcheck,.017,155.76,TRUE*np.exp(-np.eye(6)[j]*1e-5)))/(2e-5) for j in range(6)])
assert np.allclose(analytic,numeric,rtol=2e-4,atol=3e-10)
# Project away unknown constant voltage baseline for each record (Schur complement).
def design_fim(records,sigma=.0001):
    J=[]
    for t,I,T in records:
        _,D=pulse(t,I,T,return_sens=True)
        J.append((D-D.mean(axis=0))/sigma)
    J=np.vstack(J)
    _,s,v=np.linalg.svd(J,full_matrices=False)
    cov=(v.T/s**2)@v
    rel=np.sqrt(np.diag(cov))
    return rel,s[0]/s[-1],np.linalg.slogdet(J.T@J)[1],v[-1]
def timegrid(T,relax,n,pre=20):
    n1=(n-pre)//2; n2=n-pre-n1
    return np.r_[np.linspace(-1,-.02,pre), (np.arange(n1)+.5)*T/n1, T+(np.arange(n2)+.5)*relax/n2]
def shortgrid(T,relax,n,pre=20):
    # geometric sampling resolves onset/off; recorded times predetermined
    n1=(n-pre)//2;n2=n-pre-n1
    return np.r_[np.linspace(-1,-.02,pre),np.geomspace(.0005,T*(1-1e-6),n1),T+np.geomspace(.0005,relax,n2)]
N=836; shortn=216; longn=N-shortn
archive_times=np.arange(-9.75,408.,.5)
assert len(archive_times)==N
def design_details(name,records,**base):
    rel,cond,logdet,worst=design_fim(records)
    return dict(name=name,n=sum(len(t) for t,I,T in records),sigma_mV=.1,cond_J=cond,logdet_F=logdet,
        max_CRLB_pct=100*max(rel),peak_U_V=max(float(pulse(np.array([T-1e-8]),I,T)[0]) for t,I,T in records),
        **dict(zip([s+'_CRLB_pct' for s in NAMES],100*rel)),**dict(zip([s+'_weakest_direction' for s in NAMES],worst)),**base)
rows=[design_details('L-like idealized',[(archive_times,.017,155.76)],short_T_s=0,long_T_s=155.76,long_relax_s=252)]
for T in [150,300,600,900]:
    rows.append(design_details('single long',[(timegrid(T,1200,N),.017,T)],short_T_s=0,long_T_s=T,long_relax_s=1200))
for Ts in [.5,1,2,5,10,20]:
 for Tl in [150,300,600,900]:
    for Lr in [250,600,1200]:
        rec=[(shortgrid(Ts,60,shortn),.1,Ts),(timegrid(Tl,Lr,longn),.017,Tl)]
        rows.append(design_details('two records',rec,short_T_s=Ts,long_T_s=Tl,long_relax_s=Lr))
design=pd.DataFrame(rows);design.to_csv(DATA/'fim_designs.csv',index=False)
print('FIM',design.sort_values('max_CRLB_pct').head(5)[['name','short_T_s','long_T_s','long_relax_s','peak_U_V','max_CRLB_pct']].to_string(index=False))
print(design.iloc[:5][['name','long_T_s','max_CRLB_pct']+[k+'_CRLB_pct' for k in NAMES]].to_string(index=False))
# Matrices for reproducible FIM and correlation of short-series coeffs.
def fim_matrix(records,sigma=.0001):
    J=np.vstack([(D-D.mean(axis=0))/sigma for t,I,T in records for D in [pulse(t,I,T,return_sens=True)[1]]])
    return J.T@J
best=design[design.name=='two records'].sort_values('max_CRLB_pct').iloc[0]
recbest=[(shortgrid(best.short_T_s,60,shortn),.1,best.short_T_s),(timegrid(best.long_T_s,best.long_relax_s,longn),.017,best.long_T_s)]
for label,recs in [('L_like',[(archive_times,.017,155.76)]),('best_grid',recbest)]:
    pd.DataFrame(fim_matrix(recs),index=NAMES,columns=NAMES).to_csv(DATA/f'FIM_{label}.csv')
    pd.concat([pd.DataFrame({'record':j+1,'t_s':t,'I_A':I,'T_s':T}) for j,(t,I,T) in enumerate(recs)]).to_csv(DATA/f'grid_{label}.csv',index=False)
X=np.column_stack([(np.arange(1,5001)/5000)**(j/2) for j in range(5)])
V=np.linalg.pinv(X)@np.linalg.pinv(X).T
print('correlation b1,b3',V[1,3]/np.sqrt(V[1,1]*V[3,3]))
# Multi-point capacitance estimator. Use contiguous equal-width bin means;
# means of t and exponential are obtained from exact sampling grid.
# Four blocks (6, 8 variants possible). Assumes resistive contribution available.
# q = ratio of summed second differences (with fixed weights).
def recover_cap(t,y,m):
    # vectorized y (replications, all samples) for already-subtracted R
    t=np.asarray(t);y=np.atleast_2d(y); nb=t.size//m
    t=t[:m*nb].reshape(m,nb); y=y[:,:m*nb].reshape(-1,m,nb)
    h=t[1,0]-t[0,0]
    means=y.mean(axis=2);dif2=np.diff(means,n=2,axis=1)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        q=dif2[:,1:].sum(axis=1)/dif2[:,:-1].sum(axis=1)
        l=-np.log(q)/h
    est=np.full((len(y),3),np.nan)
    valid=np.isfinite(l)&(q>0)&(q<1)
    # Linear recovery of c,d plus nuisance intercept using all bin averages.
    tt=t.mean(axis=1);t0=t[0]
    for j in np.flatnonzero(valid):
        f=-np.expm1(-l[j]*t0).mean()/l[j] # not used, explicit average below
        expmean=np.exp(-l[j]*t).mean(axis=1)
        H=-np.expm1(np.log(expmean))/l[j]
        c,d=np.linalg.lstsq(np.c_[np.ones(m),tt,H],means[j],rcond=None)[0][1:]
        if c>0 and d>0:
            c0=1/(c+d);dc=1/c-c0;tc=(c+d)/(c*l[j]);est[j]=[c0,dc,tc]
    return est
def fourpoint(t,y):
    h=t[1]-t[0]; w=np.diff(y,axis=1)/h
    q=(w[:,1]-w[:,2])/(w[:,0]-w[:,1])
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        l=-np.log(q)/h;c=(w[:,1]-q*w[:,0])/(1-q)
        d=(w[:,0]-c)*l*h/(1-q)
        c0=1/(c+d);dc=1/c-c0;tc=(c+d)/(c*l)
    est=np.c_[c0,dc,tc]
    ok=np.isfinite(est).all(axis=1)&(est>0).all(axis=1)&(c>0)&(d>0)&(q>0)&(q<1)
    est[~ok]=np.nan
    return est
def summary(arr,truth,names,**base):
    ok=np.isfinite(arr).all(axis=1)
    out=dict(base,valid_pct=100*ok.mean())
    for k,ref,name in zip(range(len(truth)),truth,names):
        if ok.any():
            a=arr[ok,k]; lo,med,hi=np.quantile(a,[.025,.5,.975])
            out.update({name+'_median':med,name+'_p025':lo,name+'_p975':hi,name+'_medAE_pct':100*np.median(abs(a/ref-1))})
    return out
def Bcap(t):
    c,d,l=aux(TRUE);return c*t+d/l*(-np.expm1(-l*t))
caprows=[]
for T in [150,600,900]:
    # 1200 independent observations, 0.125,0.5 or 0.75 s cadence;
    # four-point benchmark uses 4 separate observations at equal intervals
    t=(np.arange(1200)+.5)*T/1200; tt=np.linspace(0,T,4)
    for sig in [0,.01,.1,.5,1]:
        y=Bcap(t)+rng.normal(0,sig/1000/.017,(NMC,len(t)))
        y4=Bcap(tt)+rng.normal(0,sig/1000/.017,(NMC,4))
        caprows.append(summary(fourpoint(tt,y4),TRUE[3:],NAMES[3:],method='four point',T_s=T,sigma_mV=sig,n=4))
        for m in [4,6,8]:
            out=recover_cap(t,y,m)
            caprows.append(summary(out,TRUE[3:],NAMES[3:],method=f'{m} means',T_s=T,sigma_mV=sig,n=len(t)))
caps=pd.DataFrame(caprows);caps.to_csv(DATA/'multipoint_cap.csv',index=False)
print('CAP',caps.query('T_s==600 and sigma_mV in [0.1,1]')[['method','sigma_mV','valid_pct','tauC_medAE_pct','dC_medAE_pct']].to_string(index=False))
# Weak-form pulse-step identity (full six-parameter exact equation).
# Normalize time r=t/S, G=A+B*r+K F(r)+E exp(-l*r).
# a=S/tau_R, l=S*lambda. Then (D-a)(D+l)G=p0+p1*r+q*r^-3/2-2*l*q*r^-1/2.
# Compute weak integrals by trapezoid quadrature; never differentiate observed voltages.
# At least two distinct scales of test functions; S=1 s to keep physical time units.
def weak_matrices(t,centers,widths):
    dt=t[1]-t[0];M=[];Mp=[];Mpp=[]
    for h in widths:
      for x in centers(h):
        u=(t-x)/h; m=abs(u)<1; v=u[m]
        f=(1-v*v)**4
        df=-8*v*(1-v*v)**3/h
        ddf=(-8*(1-v*v)**3+48*v*v*(1-v*v)**2)/h**2
        # integrate with dt; test function and first derivative vanish at support edge
        a=np.zeros(len(t));b=a.copy();c=a.copy()
        a[m]=f*dt; b[m]=df*dt;c[m]=ddf*dt
        M.append(a);Mp.append(b);Mpp.append(c)
    return np.array(M),np.array(Mp),np.array(Mpp)
def weak_full(T,dt,sigmas=(0,.001,.01,.1),nmc=NMC):
    t=(np.arange(int(T/dt))+.5)*dt
    # avoid t=0 singularity, logarithmically distributed centers/widths
    # compact supports ranging from 0.1s through ~100s depending on T
    widths=np.geomspace(max(10*dt,.05),T/8,11)
    M,Mp,Mpp=weak_matrices(t,lambda h:np.geomspace(1.03*h,T-h,12),widths)
    P=M@np.c_[np.ones(len(t)),t,t**(-1.5),t**(-.5)]
    # eliminate nuisance polynomial/fractional terms by orthogonal projection,
    # weight rows using nominal white-noise strength for derivative operators.
    w=1/np.sqrt(np.sum(Mpp*Mpp,axis=1)+1e-12)
    PP=w[:,None]*P
    Q=np.linalg.qr(PP)[0]
    proj=np.eye(len(P))-Q@Q.T
    L0=proj@(w[:,None]*M);L1=proj@(w[:,None]*Mp);L2=proj@(w[:,None]*Mpp)
    # y'' + r y' + b y = forcing; r=l-a, b=-a*l
    # L2*y - r L1*y + b L0*y =0 => [L1,-L0] [r,b] = L2
    g=step(t); result=[]
    for sigma in sigmas:
        noisy=g+rng.normal(0,sigma/.1/1000,(nmc,len(t)))
        a1=noisy@L1.T; a2=-noisy@L0.T; rhs=noisy@L2.T
        ep=sigma/.1/1000
        # Correct expected error-in-variables cross-products using known independent noise.
        for correction in [False,True]:
            A=np.stack([a1,a2],axis=2)
            normal=np.einsum('nki,nkj->nij',A,A)
            vector=np.einsum('nki,nk->ni',A,rhs)
            if correction:
                normal-=ep**2*np.array([[np.sum(L1*L1),-np.sum(L1*L0)],[-np.sum(L1*L0),np.sum(L0*L0)]])
                vector-=ep**2*np.array([np.sum(L1*L2),-np.sum(L0*L2)])
            coeff=np.full((nmc,2),np.nan)
            ok=np.linalg.eigvalsh(normal)[:,0]>0
            coeff[ok]=np.linalg.solve(normal[ok],vector[ok,:,None])[:,:,0]
            r,b=coeff.T
            with np.errstate(invalid='ignore',divide='ignore'):
                a=(-r+np.sqrt(r*r-4*b))/2;l=(r+np.sqrt(r*r-4*b))/2
            est=np.full((nmc,6),np.nan)
            for j in np.flatnonzero((a>0)&(l>0)&np.isfinite(a)&np.isfinite(l)):
                # exact four amplitude basis, all observed samples; no fit of time constants
                F=erfcx(np.sqrt(a[j]*t)); H=-np.expm1(-l[j]*t)/l[j]
                rr,dr,c,d=np.linalg.lstsq(np.c_[np.ones(len(t)),1-F,t,H],noisy[j],rcond=None)[0]
                if min(rr,dr,c,d)>0:
                    est[j]=rr,dr,1/a[j],1/(c+d),1/c-1/(c+d),(c+d)/(c*l[j])
            result.append(summary(est,TRUE,NAMES,T_s=T,dt_s=dt,sigma_mV=sigma,method='corrected' if correction else 'weak OLS'))
    return result
# Test full weak method on 600s synthetic response at 17 mA, adjusted noise:
# weak_full normalization uses 100 mA for computational benchmark (synthetic only;
# peak ~7V at 600s, not a permissible real cell test). Relabel equivalent normalized noise.
# Choose 120/600s at 0.017A in revised calculation below; override scale in function.
# More practical method: cap block estimate + EXACT weak equation for short pulse
# with lambda supplied, independent slow amplitude as nuisance.
def weak_short(T=10,post=30,dt=.01,lam=None,sigmas=(0,.01,.1,.5,1),nmc=NMC):
    # P(x)=G(x+T)-G(x), x>0; derivative equals a P + constant + exp(-lambda x) + k h(x)
    # constant/exp independent amplitude nuisance; h(x)=x^-1/2-(x+T)^-1/2.
    if lam is None:lam=aux(TRUE)[2]
    t=(np.arange(int(post/dt))+.5)*dt
    widths=np.geomspace(max(10*dt,.05),post/5,9)
    M,Mp,_=weak_matrices(t,lambda h:np.geomspace(1.03*h,post-h,15),widths)
    P=M@np.c_[np.ones(len(t)),-np.expm1(-lam*t)/lam,t**(-.5)-(t+T)**(-.5)]
    w=1/np.sqrt(np.sum(Mp*Mp,axis=1)+1e-12)
    Q=np.linalg.qr(w[:,None]*P)[0];proj=np.eye(len(P))-Q@Q.T
    L=proj@(w[:,None]*M);Lprime=proj@(w[:,None]*(-Mp))
    # y'=a*y+forcing -> a = <L*y,Lprime*y>/<L*y,L*y>.
    g=step(t+T)-step(t);out=[]
    for sigma in sigmas:
        ep=sigma/.1/1000
        noisy=g+rng.normal(0,ep,(nmc,len(t)))
        A=noisy@L.T; B=noisy@Lprime.T
        for correct in [False,True]:
            num=np.sum(A*B,axis=1);den=np.sum(A*A,axis=1)
            if correct:
                num-=ep**2*np.sum(L*Lprime);den-=ep**2*np.sum(L*L)
            with np.errstate(divide='ignore',invalid='ignore'):
                aa=num/den
            result=np.full((nmc,2),np.nan)
            for j in np.flatnonzero((aa>0)&(den>0)):
                F=erfcx(np.sqrt(aa[j]*t))-erfcx(np.sqrt(aa[j]*(t+T)))
                c,ac,dr=np.linalg.lstsq(np.c_[np.ones(len(t)),-np.expm1(-lam*t)/lam,F],noisy[j],rcond=None)[0]
                if dr>0:result[j]=dr,1/aa[j]
            out.append(summary(result,TRUE[1:3],NAMES[1:3],T_s=T,post_s=post,dt_s=dt,lambda_assumed=lam,sigma_mV=sigma,method='corrected' if correct else 'weak OLS'))
    return out
# Execute full weak at 120/600s using actual benchmark current 17 mA, noise rescaled.
wf=[]
for Tw,dtw in [(120,.05),(600,.25)]:
    v=weak_full(Tw,dtw,tuple(x*.1/.017 for x in [0,.01,.1,.5]))
    for item in v:item['sigma_mV']*=.017/.1; item['I_A']=.017
    wf+=v
pd.DataFrame(wf).to_csv(DATA/'weak_full.csv',index=False)
print('FULL WEAK',pd.DataFrame(wf)[['T_s','sigma_mV','method','valid_pct','tauR_medAE_pct','tauC_medAE_pct']].to_string(index=False))
ws=[]
for Ts in [1.,5.,10.,20.]:
    ws+=weak_short(T=Ts,post=30,dt=.01)
pd.DataFrame(ws).to_csv(DATA/'weak_pulse.csv',index=False)
print('WEAK PULSE',pd.DataFrame(ws).query('sigma_mV in [0,0.1,0.5]')[['T_s','sigma_mV','method','valid_pct','tauR_medAE_pct','dR_medAE_pct']].to_string(index=False))
# figures
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.25,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
for j,(label,row) in enumerate([('Запис L (ідеалізація)',design.iloc[0]),('Один довгий запис, 900 с',design.iloc[4]),('Два записи (сітка)',best)]):
    ax.bar(np.arange(6)+(j-1)*.25,[row[k+'_CRLB_pct'] for k in NAMES],width=.24,label=label)
ax.set_xticks(range(6),[r'$R_0$',r'$\Delta R$',r'$\tau_R$',r'$C_0$',r'$\Delta C$',r'$\tau_C$'])
ax.set_yscale('log');ax.set_ylabel('Відносна межа стандартної похибки, %');ax.legend(fontsize=8)
fig.savefig(FIG/'sc_fim_bounds.pdf');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(8.5,3.6),layout='constrained')
for method in ['four point','4 means','6 means','8 means']:
    a=caps.query('T_s==600 and method==@method and sigma_mV>0')
    lab={'four point':'4 відліки','4 means':'4 середні','6 means':'6 середніх','8 means':'8 середніх'}[method]
    ax[0].loglog(a.sigma_mV,a.tauC_medAE_pct,'o-',label=lab)
    ax[1].semilogx(a.sigma_mV,a.valid_pct,'o-',label=lab)
ax[0].set(xlabel='СКВ шуму, мВ',ylabel=r'Медіана $|\widehat\tau_C/\tau_C-1|$, %');ax[1].set(xlabel='СКВ шуму, мВ',ylabel='Допустимі оцінки, %',ylim=(-3,103));ax[0].legend(fontsize=8);ax[1].legend(fontsize=8)
fig.savefig(FIG/'sc_multipoint_cap.pdf');plt.close(fig)
