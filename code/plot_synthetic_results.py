from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];D=P/'data';F=P/'figures'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.25,'savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
d=pd.read_csv(D/'joint_analytic.csv')
fig,ax=plt.subplots(1,2,figsize=(8.3,3.6),layout='constrained')
for scenario,lab in [('reference','Референтний'),('perturbed','Змінений')]:
    a=d.query('scenario==@scenario and method=="weak" and sigma_mV>0')
    ax[0].loglog(a.sigma_mV,a.tauR_medAE_pct,'o-',label=lab+r', $\tau_R$')
    ax[0].loglog(a.sigma_mV,a.tauC_medAE_pct,'s--',label=lab+r', $\tau_C$')
    ax[1].semilogx(a.sigma_mV,a.valid_pct,'o-',label=lab)
ax[0].set(xlabel='СКВ шуму, мВ',ylabel='Медіанна відносна похибка, %');ax[0].legend(fontsize=8)
ax[1].set(xlabel='СКВ шуму, мВ',ylabel='Допустимі оцінки, %',ylim=(0,103));ax[1].legend(fontsize=8)
fig.savefig(F/'sc_joint_analytic.pdf');plt.close(fig)
rs=pd.read_csv(D/'synthetic_short.csv');cs=pd.read_csv(D/'synthetic_cap.csv')
for err in [False,True]:
 fig,ax=plt.subplots(1,2,figsize=(8.5,3.4),layout='constrained')
 for W in [.25,.5,1.,1.5]:
    q=rs.query('degree==4 and I_A==0.1 and W_s==@W and sigma_mV>0')
    fp=ax[0].loglog if err else ax[0].semilogx
    fp(q.sigma_mV,q.tauR_median_abs_rel_pct if err else q.valid_pct,'o-',label=f'$W={W:g}$ с')
 for h in [50,120,200,400]:
    q=cs.query('H_s==@h and sigma_mV>0');fp=ax[1].loglog if err else ax[1].semilogx
    fp(q.sigma_mV,q.tauC_median_abs_rel_pct if err else q.valid_pct,'o-',label=f'$h={h:g}$ с')
 for k,q in enumerate(ax):
    q.set(xlabel='СКВ шуму, мВ',ylabel='Відносна медіанна похибка, %' if err else 'Допустимі оцінки, %');q.legend(fontsize=8)
    if not err:q.set_ylim(-3,103)
 fig.savefig(F/('sc_mc_error.pdf' if err else 'sc_mc_admissibility.pdf'));plt.close(fig)
