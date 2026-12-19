"""Third-review tests: closed-form EIV, block contrasts, FIM, robustness.
All data here synthetic, no nonlinear parameter fitting. Deterministic seed.
Original methods retained for comparison, paired noise across methods.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import erfcx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]; DATA=P/'data'; FIG=P/'figures'
rng=np.random.default_rng(20261220)
NMC=2000
REF=np.array([.059801,.043969,3.881,7.571,2.779,507.79])
PERT=REF*np.array([1.25,.7,1.7,.85,1.2,.6])
CLOSE=REF.copy(); CLOSE[5]=12*REF[2]
NAMES=['R0','dR','tauR','C0','dC','tauC']
T=20.; IS=.1; IL=.017; DT=.01
# Exact grids of joint_identification.py (baseline times specified explicitly here).
x=(np.arange(3000)+.5)*DT
t=(np.arange(1200)+.5)*.5
tf=(np.arange(5)+.5)*.0002
tp=-(np.arange(40)[::-1]+.5)*.0002
def aux(p):
    c0,dc,tc=np.asarray(p)[...,0],np.asarray(p)[...,1],np.asarray(p)[...,2]
    ci=c0+dc
    return 1/ci,1/c0-1/ci,ci/(c0*tc)
def resist(t,dr,tr):
    return dr*(1-erfcx(np.sqrt(t/tr)))
def G(t,p):
    c,d,l=aux(p[3:]);return p[0]+resist(t,p[1],p[2])+c*t+d*(-np.expm1(-l*t))/l
def weak_ops(x):
    M=[]; Mp=[]
    for h in np.geomspace(.1,6,9):
        for c in np.geomspace(1.03*h,30-h,15):
            u=(x-c)/h; mask=abs(u)<1; v=u[mask]
            a=np.zeros(len(x));b=a.copy()
            a[mask]=(1-v*v)**4*DT;b[mask]=-8*v*(1-v*v)**3/h*DT
            scale=np.linalg.norm(b)
            M.append(a/scale);Mp.append(-b/scale)
    M=np.array(M);D=np.array(Mp)
    Q=np.linalg.qr(M@np.c_[np.ones(len(x)),x**(-.5)-(x+T)**(-.5)])[0]
    P0=np.eye(len(Q))-Q@Q.T
    return P0@M,P0@D
L,D=weak_ops(x)
LL=L@L.T; LD=(L@D.T+D@L.T)/2
trLL=np.trace(LL);trLD=np.trace(LD)
# For each fitted lambda, project g, then subtract traces of projected
# covariance. For rank-one projection vv^T, trace(PXP)=trace(X)-v^TXv.
def cap_est(y,m=4,method='sum',variance=0.):
    y=np.atleast_2d(y); n=len(y); tgrid=t.reshape(m,-1)
    tt=tgrid.mean(axis=1);means=y.reshape(n,m,-1).mean(axis=2)
    s=np.diff(means,n=2,axis=1); u=s[:,:-1];v=s[:,1:]
    if method=='sum':
        num=v.sum(axis=1); den=u.sum(axis=1)
    elif method in ('reg','reg_eiv'):
        num=(u*v).sum(axis=1); den=(u*u).sum(axis=1)
        if method=='reg_eiv':
            vb=np.broadcast_to(variance,(n,))/tgrid.shape[1]
            num+=4*(m-3)*vb;den-=6*(m-3)*vb
    else: raise ValueError(method)
    q=np.divide(num,den,out=np.full(n,np.nan),where=(den>0 if method!='sum' else den!=0))
    ok=(q>0)&(q<1)
    l=np.full(n,np.nan);l[ok]=-np.log(q[ok])/(tt[1]-tt[0])
    out=np.full((n,3),np.nan)
    ids=np.flatnonzero(ok)
    if len(ids):
        li=l[ids]
        # Block mean of exact H evaluated on exact grids.
        H=(-np.expm1(-li[:,None,None]*tgrid[None,:,:])/li[:,None,None]).mean(axis=2)
        yc=means[ids]-means[ids].mean(axis=1,keepdims=True)
        tc=tt-tt.mean();hc=H-H.mean(axis=1,keepdims=True)
        # residualize H (and y) by t; stable linear amplitudes
        ht=hc@tc/(tc@tc);hr=hc-ht[:,None]*tc
        d=np.einsum('ij,ij->i',hr,yc)/np.einsum('ij,ij->i',hr,hr)
        c=yc@tc/(tc@tc)-d*ht
        good=(c>0)&(d>0)&np.isfinite(c)&np.isfinite(d)
        out[ids[good]]=np.c_[1/(c[good]+d[good]),1/c[good]-1/(c[good]+d[good]),(c[good]+d[good])/(c[good]*li[good])]
    return out
def r_est(y,lam,YL,YD,variance,method):
    # y, YL and YD are subsets of same data. lambda can vary by realization.
    g=-np.expm1(-lam[:,None]*x)/lam[:,None]
    v=g@L.T;v/=np.linalg.norm(v,axis=1)[:,None]
    aa=YL-v*np.einsum('ij,ij->i',v,YL)[:,None]
    bb=YD-v*np.einsum('ij,ij->i',v,YD)[:,None]
    den=np.einsum('ij,ij->i',aa,aa);num=np.einsum('ij,ij->i',aa,bb)
    noise_den=variance*(trLL-np.einsum('ij,ij->i',v@LL,v))
    noise_num=variance*(trLD-np.einsum('ij,ij->i',v@LD,v))
    raw_ratio=np.divide(noise_den,den,out=np.full(len(y),np.nan),where=den>0)
    if method=='corrected': den=den-noise_den;num=num-noise_num
    a=np.divide(num,den,out=np.full(len(y),np.nan),where=den>0)
    ok=np.isfinite(a)&(a>0)
    out=np.full((len(y),2),np.nan)
    if ok.any():
        ids=np.flatnonzero(ok);a=a[ids];gc=g[ids]-g[ids].mean(axis=1,keepdims=True)
        H=erfcx(np.sqrt(a[:,None]*x))-erfcx(np.sqrt(a[:,None]*(x+T)))
        H-=H.mean(axis=1,keepdims=True)
        # Remove intercept and exponential from fractional kernel, then linear amplitude.
        H-=gc*(np.einsum('ij,ij->i',gc,H)/np.einsum('ij,ij->i',gc,gc))[:,None]
        dr=np.einsum('ij,ij->i',H,y[ids])/np.einsum('ij,ij->i',H,H)
        good=(dr>0)&np.isfinite(dr)
        out[ids[good]]=np.c_[dr[good],1/a[good]]
    return out,raw_ratio
def initial_memory(t,p,amp=.017,duration=30,gap=10):
    # Actual previous pulse ended gap seconds before t=0. No artificial waveform;
    # previous capacitor charge remains, while remaining relaxation is time-varying.
    return amp*(G(t+gap+duration,p)-G(t+gap,p))
def generate(p,sig,case='ideal'):
    U=sig/1000;n=NMC
    ss=IS;sl=IL
    # Current used by estimator; waveform itself remains ideal known-shape.
    if case=='common_gain':ss*=1.01;sl*=1.01
    if case=='differential_gain':ss*=1.01;sl*=.99
    uu=IS*(G(x+T,p)-G(x,p))+.002
    ul=IL*G(t,p)-.001
    uf=IS*G(tf,p)+.002;up=np.full(len(tp),.002)
    if case=='memory':
        uu+=initial_memory(x+T,p);ul+=initial_memory(t,p)
        uf+=initial_memory(tf,p);up+=initial_memory(tp,p)
    yp=uu+rng.normal(0,U,(n,len(x)))
    yl=ul+rng.normal(0,U,(n,len(t)))
    ypre=up+rng.normal(0,U,(n,len(tp)))
    yf=uf+rng.normal(0,U,(n,len(tf)))
    if case.startswith('quant_'):
        step=float(case.split('_')[1])/1000
        # independent offset of ADC grid per record (uniform phase); same phase within record
        ds=rng.uniform(-step/2,step/2,(n,1));dl=rng.uniform(-step/2,step/2,(n,1))
        yp=np.round((yp+ds)/step)*step-ds
        yf=np.round((yf+ds)/step)*step-ds
        ypre=np.round((ypre+ds)/step)*step-ds
        yl=np.round((yl+dl)/step)*step-dl
    return yp/ss,yl/sl,(yf.mean(axis=1)-ypre.mean(axis=1))/ss,ypre.var(axis=1,ddof=1)/ss**2,U**2/ss**2
def run(yp,yl,jump,var,method,passes=5,capmethod='sum',blocks=4):
    n=len(yp);Yl=yp@L.T;Yd=yp@D.T
    cap=cap_est(yl,blocks,capmethod)
    result={}
    for k in range(1,passes+1):
        valid=np.isfinite(cap).all(axis=1);ids=np.flatnonzero(valid)
        newcap=np.full_like(cap,np.nan); out=np.full((n,6),np.nan)
        if len(ids):
            lam=aux(cap[ids])[2]
            rp,ratio=r_est(yp[ids],lam,Yl[ids],Yd[ids],var[ids],method)
            good=np.isfinite(rp).all(axis=1);ids=ids[good];rp=rp[good]
            if len(ids):
                newcap[ids]=cap_est(yl[ids]-resist(t[None,:],rp[:,0,None],rp[:,1,None]),blocks,capmethod)
                good=np.isfinite(newcap[ids]).all(axis=1)
                ids=ids[good];rp=rp[good];cp=newcap[ids]
                if len(ids):
                    cc,dd,ll=aux(cp)
                    calc=resist(tf[None,:],rp[:,0,None],rp[:,1,None])+cc[:,None]*tf+dd[:,None]*(-np.expm1(-ll[:,None]*tf))/ll[:,None]
                    r0=jump[ids]-calc.mean(axis=1)
                    good=(r0>0)&np.isfinite(r0)
                    out[ids[good]]=np.c_[r0[good],rp[good],cp[good]]
        cap=newcap
        result[k]=out
    return result
def summary(a,p,**kw):
    good=np.isfinite(a).all(axis=1);a=a[good]
    d=kw|dict(valid_pct=100*good.mean(),n=len(good),n_valid=len(a))
    for j,z in enumerate(NAMES):
        e=100*(a[:,j]/p[j]-1)
        for k,v in [('median_bias_pct',np.median(e) if len(e) else np.nan),('medAE_pct',np.median(abs(e)) if len(e) else np.nan),('RMSE_pct',np.sqrt(np.mean(e*e)) if len(e) else np.nan),('sd_pct',np.std(e,ddof=1) if len(e)>1 else np.nan),('q025_pct',np.quantile(e,.025) if len(e) else np.nan),('q975_pct',np.quantile(e,.975) if len(e) else np.nan)]:
            d[z+'_'+k]=v
    return d
# FIM calculations: same expression as previous script, actual midpoint grids.
def stepJ(t,p):
    tt=np.maximum(t,0);r,dr,tr,c0,dc,tc=p;ci=c0+dc;c,d,l=aux(p[3:]);w=np.sqrt(tt/tr);f=erfcx(w);y=l*tt
    h=-np.expm1(-y)/l;hl=(np.expm1(-y)+y*np.exp(-y))/l**2
    small=y<.001;hl[small]=tt[small]**2*(-.5+y[small]/3-y[small]**2/8+y[small]**3/30)
    J=np.column_stack([np.ones_like(tt)*r,dr*(1-f),dr*(w*w*f-w/np.sqrt(np.pi)),c0*(-tt/ci**2+(-1/c0**2+1/ci**2)*h+d*hl*l*(1/ci-1/c0)),dc*(-tt/ci**2+h/ci**2+d*hl*l/ci),-d*hl*l])
    J[t<0]=0;return J
def fim(records,p,sigma=.0001):
    js=[]
    for g,I,T0 in records:
        j=I*(stepJ(g,p)-stepJ(g-T0,p))
        js.append((j-j.mean(axis=0))/sigma)
    J=np.vstack(js);_,s,v=np.linalg.svd(J,full_matrices=False)
    C=(v.T/s**2)@v
    return 100*np.sqrt(np.diag(C)),J.T@J
def longgrid(T,R,n=620):
    return np.r_[np.linspace(-1,-.02,20),(np.arange((n-20)//2)+.5)*T/((n-20)//2),T+(np.arange((n-20)//2)+.5)*R/((n-20)//2)]
def shortgrid(T,R,n=216):
    return np.r_[np.linspace(-1,-.02,20),np.geomspace(.0005,T*(1-1e-6),98),T+np.geomspace(.0005,R,98)]
def frow(r,**kw):
    return kw|dict(zip(NAMES, r))|{'max_CRLB_pct':max(r)}
def fim_tests():
    rows=[];grids=[]
    for name,p in [('reference',REF),('perturbed',PERT),('close',CLOSE)]:
        actual=[(np.r_[tp,tf,T+x],IS,T),(t,IL,1e9)]
        rr,F=fim(actual,p);rows.append(frow(rr,scenario=name,plan='joint_4245'))
        pd.DataFrame(F,index=NAMES,columns=NAMES).to_csv(DATA/f'FIM_joint_{name}.csv')
        # alternative: jump+pre independent baseline from post
        rr2,_=fim([(np.r_[tp,tf],IS,T),(T+x,IS,T),(t,IL,1e9)],p)
        rows.append(frow(rr2,scenario=name,plan='joint_split_baseline'))
        for g,I,T0 in actual:
            if name=='reference':grids.append(pd.DataFrame(dict(record=len(grids)+1,t_s=g,I_A=I,T_s=T0)))
    pd.DataFrame(rows).to_csv(DATA/'fim_joint_exact.csv',index=False)
    pd.concat(grids).to_csv(DATA/'joint_exact_grid.csv',index=False)
    designs=[]
    for name,p in [('reference',REF),('perturbed',PERT),('close',CLOSE)]:
        for ts in [.5,1,2,5,10,20]:
            for tl in [150,300,600,900]:
                for lr in [250,600,1200]:
                    rr,_=fim([(shortgrid(ts,60),IS,ts),(longgrid(tl,lr),IL,tl)],p)
                    designs.append(frow(rr,scenario=name,short_s=ts,long_s=tl,relax_s=lr,peak_V=max(IS*G(np.array(ts),p),IL*G(np.array(tl),p))))
    pd.DataFrame(designs).to_csv(DATA/'fim_plan_robustness.csv',index=False)
    print('FIM actual',pd.DataFrame(rows).to_string(index=False),flush=True)
    for s,d in pd.DataFrame(designs).groupby('scenario'):
        print('FIM best',s,d.sort_values('max_CRLB_pct').iloc[0].to_dict(), '600',d.query('short_s==20 and long_s==600 and relax_s==1200').iloc[0].to_dict(),flush=True)
def block_tests():
    rows=[]
    for sig in [0,.1,.5,1.]:
        for duration in [150,600]:
            # implement local grid of chosen duration by time scaling; use actual t global within cap_est.
            global t
            original=t.copy();t=(np.arange(1200)+.5)*duration/1200
            c,d,l=aux(REF[3:]);y=c*t+d*(-np.expm1(-l*t))/l+rng.normal(0,sig/1000/IL,(NMC,len(t)))
            for m in [4,6,8,12]:
                for method in ['sum','reg','reg_eiv']:
                    a=cap_est(y,m,method,(sig/1000/IL)**2);b=np.c_[np.tile(REF[:3],(NMC,1)),a]
                    rows.append(summary(b,REF,m=m,method=method,noise_mV=sig,duration_s=duration))
            t=original
    pd.DataFrame(rows).to_csv(DATA/'block_estimator_comparison.csv',index=False)
def eiv_diagnostics(p):
    y=G(x+T,p)-G(x,p);lam=aux(p[3:])[2]
    g=-np.expm1(-lam*x)/lam;v=L@g;v/=np.linalg.norm(v)
    aa=L@y;aa-=v*(v@aa);bb=D@y;bb-=v*(v@bb)
    den=aa@aa;num=aa@bb;td=trLL-v@LL@v;tn=trLD-v@LD@v
    out=[]
    for sig in [.1,.5,1.]:
        var=(sig/1000/IS)**2
        out.append(dict(sigma_mV=sig,signal_norm_sq=den,trace_AAt=td,trace_ABt=tn,noise_den_signal_ratio=var*td/den,noise_num_signal_ratio=var*tn/num,tau_ratio_of_expected_moments=(den+var*td)/(num+var*tn)))
    pd.DataFrame(out).to_csv(DATA/'eiv_diagnostics.csv',index=False)
def full_weak_diagnostic():
    # Same compact tests and nuisance projection as the old simultaneous weak test.
    rows=[]
    for duration,dt in [(120,.05),(600,.25)]:
        tt=(np.arange(int(duration/dt))+.5)*dt
        M=[];Mp=[];Mpp=[]
        for h in np.geomspace(max(10*dt,.05),duration/8,11):
            for center in np.geomspace(1.03*h,duration-h,12):
                u=(tt-center)/h; mask=abs(u)<1;v=u[mask]
                a=np.zeros(len(tt));b=a.copy();c=a.copy()
                a[mask]=(1-v*v)**4*dt;b[mask]=-8*v*(1-v*v)**3/h*dt
                c[mask]=(-8*(1-v*v)**3+48*v*v*(1-v*v)**2)/h**2*dt
                M.append(a);Mp.append(b);Mpp.append(c)
        M=np.array(M);Mp=np.array(Mp);Mpp=np.array(Mpp)
        w=1/np.sqrt(np.sum(Mpp*Mpp,axis=1)+1e-12)
        Q=np.linalg.qr((w[:,None]*M)@np.c_[np.ones(len(tt)),tt,tt**(-1.5),tt**(-.5)])[0]
        proj=np.eye(len(Q))-Q@Q.T
        A,B,C=[proj@(w[:,None]*Z) for Z in (M,Mp,Mpp)]
        g=G(tt,REF);X=np.c_[B@g,-A@g];norms=np.linalg.norm(X,axis=0)
        sv=np.linalg.svd(X/norms,compute_uv=False)
        # Fraction of projected signal energy in each regressor due to noise.
        var=(.0001/IL)**2
        rows.append(dict(duration_s=duration,dt_s=dt,cond_normalized=sv[0]/sv[-1],cond_raw=np.linalg.cond(X),noise_to_signal_first=var*np.sum(B*B)/norms[0]**2,noise_to_signal_second=var*np.sum(A*A)/norms[1]**2,noise_to_signal_rhs=var*np.sum(C*C)/np.linalg.norm(C@g)**2))
    pd.DataFrame(rows).to_csv(DATA/'full_weak_diagnostic.csv',index=False)

def experiments():
    rows=[]
    for scenario,p in [('reference',REF),('perturbed',PERT),('close',CLOSE)]:
        for sig in ([0,.1,.5,1.] if scenario!='close' else [0,.1,.5]):
            yp,yl,jump,var,oracle=generate(p,sig)
            for method,vs in [('raw',np.zeros_like(var)),('corrected',var),('corrected_oracle',np.full_like(var,oracle))]:
                estimates=run(yp,yl,jump,vs,'raw' if method=='raw' else 'corrected')
                for k in [1,2,3,5]:
                    r=summary(estimates[k],p,scenario=scenario,noise_mV=sig,case='ideal',method=method,cycles=k);rows.append(r)
                    if k==3:print(scenario,sig,method, r['valid_pct'],r['tauR_medAE_pct'],r['tauR_median_bias_pct'],flush=True)
    for case in ['quant_0.1','quant_0.5','common_gain','differential_gain','memory']:
        yp,yl,jump,var,oracle=generate(REF,.1,case)
        for method,vs in [('raw',np.zeros_like(var)),('corrected',var)]:
            es=run(yp,yl,jump,vs,method,passes=3)
            r=summary(es[3],REF,scenario='reference',noise_mV=.1,case=case,method=method,cycles=3);rows.append(r)
            print(case,method,r['valid_pct'],r['tauR_medAE_pct'],r['tauC_medAE_pct'],flush=True)
    pd.DataFrame(rows).to_csv(DATA/'robust_joint.csv',index=False)
def figures():
    df=pd.read_csv(DATA/'robust_joint.csv');s=df.query("case=='ideal' and cycles==3 and scenario=='reference' and method!='corrected_oracle'")
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.24})
    fig,ax=plt.subplots(1,3,figsize=(10,3.25),layout='constrained')
    for method,sub in s.groupby('method'):
        sub=sub.sort_values('noise_mV');label={'raw':'Без корекції','corrected':'З EIV-корекцією'}[method]
        for a,col in zip(ax,['tauR_median_bias_pct','tauR_medAE_pct','valid_pct']):
            a.plot(sub.noise_mV,sub[col],'-o',label=label);a.set_xlabel('Шум, мВ')
    ax[0].set_ylabel('Медіанне зміщення τR, %');ax[1].set_ylabel('Медіанна |похибка| τR, %');ax[2].set_ylabel('Допустимі оцінки, %');ax[0].axhline(0,color='grey',lw=.8);ax[2].set_ylim(0,105);ax[0].legend(fontsize=9)
    fig.savefig(FIG/'sc_eiv_comparison.pdf');plt.close(fig)
    s=df.query("case=='ideal' and noise_mV==0.1 and method!='corrected_oracle'")
    fig,ax=plt.subplots(1,2,figsize=(8.4,3.4),layout='constrained')
    for (sc,me),sub in s.groupby(['scenario','method']):
        sub=sub.sort_values('cycles');lab={'reference':'I','perturbed':'II','close':'III'}[sc]+(' (EIV)' if me=='corrected' else '')
        ax[0].plot(sub.cycles,sub.tauR_medAE_pct,marker='o',ls='--' if me=='corrected' else '-',label=lab)
        ax[1].plot(sub.cycles,sub.tauC_medAE_pct,marker='o',ls='--' if me=='corrected' else '-',label=lab)
    for a,title in zip(ax,['Медіанна |похибка| τR, %','Медіанна |похибка| τC, %']):a.set(xlabel='Кількість циклів',ylabel=title,xticks=[1,2,3,5])
    ax[0].legend(fontsize=8,ncol=2);fig.savefig(FIG/'sc_cycle_robustness.pdf');plt.close(fig)
if __name__=='__main__':
    fim_tests();block_tests();eiv_diagnostics(REF);full_weak_diagnostic();experiments();figures()
