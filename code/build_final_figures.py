"""Recreate the final NLLS benchmark figure from the archived paired synthetic trials."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'data/nlls_replicates.csv')
tau_ref=float(pd.read_csv(root/'data/reference_parameters.csv').set_index('parameter').loc['tau_R','value'])
assert len(df)==4500
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(7.1,5.0),sharey=True,layout='constrained')
for i,(noise,noise_name) in enumerate([(0.1,'0,1'),(1.0,'1,0')]):
    for j,(scenario,vec,tau) in enumerate([('reference','I',tau_ref),('perturbed','II',1.7*tau_ref)]):
        a=ax[i,j]
        both=df[(df.scenario==scenario)&(df.noise_mV==noise)&df.valid&df.method.isin(['integral','NLLS_one'])]
        all_e=np.abs(both.tauR.to_numpy()/tau-1)*100
        xlo=max(all_e.min()*.8,1e-7); xhi=all_e.max()*1.08
        for meth,name,color,style in [('integral','ІА','#24578c','-'),('NLLS_one','NLLS','#b45125','--')]:
            d=df[(df.scenario==scenario)&(df.noise_mV==noise)&(df.method==meth)]
            assert len(d)==150
            e=np.sort(np.abs(d[d.valid].tauR.to_numpy()/tau-1)*100)
            x=np.r_[xlo,e,xhi]
            y=np.r_[0,np.arange(1,len(e)+1)/len(d),len(e)/len(d)]
            a.step(x,y,where='post',color=color,ls=style,lw=1.8,label=f'{name} ({len(e)}/150)')
        a.set_xscale('log')
        a.set_xlim(xlo,xhi)
        a.set_ylim(0,1.045)
        a.set_title(f'Вектор {vec}; шум {noise_name} мВ',fontsize=10)
        a.set_xlabel('Абсолютна відносна похибка, %')
        if j==0:a.set_ylabel('Частка всіх реалізацій')
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.grid(True,which='major',alpha=.22)
        a.legend(loc='lower right',frameon=False,fontsize=8)
fig.savefig(root/'figures/sc_nlls_distribution.pdf',bbox_inches='tight')
fig.savefig(root/'figures/sc_nlls_distribution.png',dpi=250,bbox_inches='tight')
