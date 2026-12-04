"""Diagnostic figure; main paper figures are unchanged."""
from pathlib import Path
import json,sys,hashlib,os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/tn0486_mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path.home()/'.agents/skills/figcheck/scripts'))
import overlap

BASE=Path(__file__).parent
a=json.loads((BASE/'ping_sampling_readout.json').read_text())
b=json.loads((BASE/'ping_linear_sampling.json').read_text())
plt.rcParams.update({'font.size':8.5,'axes.labelsize':8.5,'xtick.labelsize':8.5,
    'ytick.labelsize':8.5,'legend.fontsize':8.5,'pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(180/25.4,132/25.4))
fig.subplots_adjust(left=.105,right=.98,bottom=.105,top=.89,wspace=.34,hspace=.48)
colors=['#1764a0','#21856b'];weights=a['weights']
for j,metric in enumerate(('r_sc','empirical_z_r')):
    ax=axs[0,j]
    x=[r['n'] for r in b['ensembles']]
    lo=[r['metrics'][metric]['q05'] for r in b['ensembles']]
    hi=[r['metrics'][metric]['q95'] for r in b['ensembles']]
    med=[r['metrics'][metric]['median'] for r in b['ensembles']]
    ax.fill_between(x,lo,hi,color='0.87',label='Linear reference (5–95%)')
    ax.plot(x,med,color='0.5',ls=':',lw=1)
    for w,c in zip((1,2),colors):
        rr=[r for r in a['summary'] if (r['group'],r['window'],r['weight'])==('minus',w,1.)]
        n=[r['n'] for r in rr];y=[r[metric]['median'] for r in rr]
        yerr=np.array([[r[metric]['median']-r[metric]['min'] for r in rr],
                       [r[metric]['max']-r[metric]['median'] for r in rr]])
        ax.errorbar(np.array(n)+(w-1.5)*.07,y,yerr=yerr,color=c,lw=1,marker='o',ms=3,capsize=2,label=f'PING− window {w}')
    pp=[r for r in a['subsets'] if (r['group'],r['weight'],r['n'])==('plus',1.,2)]
    ax.axhline(np.mean([r[metric] for r in pp]),color='#b45d24',ls='--',lw=1,label='PING+ (two ICs)')
    ax.set_xticks(range(1,7));ax.set_xlabel('Noise realizations averaged')
    ax.set_ylabel('FC–SC correlation' if j==0 else 'Empirical pattern correlation')
    ax.set_xlim(.7,6.3);ax.set_ylim((.15,.68) if j==0 else (0,.23))
    if j==1:ax.set_yticks([0,.05,.1,.15,.2])
    ax.text(0,1.04,'ab'[j],transform=ax.transAxes,weight='bold',fontsize=10)
for w,c in zip((1,2),colors):
    rr=[next(r for r in a['subsets'] if (r['group'],r['window'],r['weight'],r['n'])==('minus',w,v,6)) for v in weights]
    axs[1,0].plot(weights,[r['r_sc'] for r in rr],color=c,marker='o',ms=3,lw=1)
    cr=[next(r for r in a['cross'] if (r['window'],r['weight'])==(w,v)) for v in weights]
    axs[1,1].plot(weights,[r['r'] for r in cr],color=c,marker='o',ms=3,lw=1)
pp=[r for r in a['subsets'] if (r['group'],r['weight'],r['n'])==('plus',1.,2)]
axs[1,0].axhline(np.mean([r['r_sc'] for r in pp]),color='#b45d24',ls='--',lw=1)
for j in (0,1):
    ax=axs[1,j];ax.set_xlabel('Direct-noise observation weight');ax.set_xticks([0,.25,.5,.75,1])
    ax.set_xlim(-.03,1.03);ax.text(0,1.04,'cd'[j],transform=ax.transAxes,weight='bold',fontsize=10)
axs[1,0].set_ylabel('FC–SC correlation');axs[1,0].set_ylim(.55,.79)
axs[1,1].set_ylabel('Cross-model FC correlation');axs[1,1].set_ylim(.28,.55)
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,1.0),ncol=2,frameon=False,
    handlelength=2,columnspacing=1.2)
from matplotlib.text import Text
for label in fig.findobj(Text):
    text=label.get_text()
    for model in ("PING", "SL"):
        for sign, superscript in (("+", "+"), ("−", "-")):
            text=text.replace(model+sign,"$"+chr(92)+"mathrm{"+model+"}^{"+superscript+"}$")
    label.set_text(text)
findings=overlap.check(fig,name='ping_sampling_readout',min_pt=8.,textwidth_in=180/25.4,check_clipping=True)
fig.savefig(BASE/'ping_sampling_readout.pdf')
fig.savefig(BASE/'ping_sampling_readout.png',dpi=170)
manifest=dict(findings=findings,size_mm=[180,132],min_font_pt=8.5,
    sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE/'ping_sampling_readout.json',BASE/'ping_linear_sampling.json']})
(BASE/'ping_sampling_figurecheck.json').write_text(json.dumps(manifest,indent=2)+'\n')
