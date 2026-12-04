#!/usr/bin/env python3
"""Analytic illustration only: two-tone conversion and covariance witnesses.

No neural trajectories, fitted parameters, or hemodynamic approximation.
"""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home()/'.agents/skills/figcheck/scripts'))
import overlap

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
    'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,
    'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'svg.fonttype':'none'})
blue, orange, gray = '#206C8A', '#BC5D2A', '#777777'
# x=cos(2*pi*40t)+cos(2*pi*40.05t); q=x*x-mean(x*x).
f1, f2 = 40., 40.05
fq = np.array([f2-f1, 2*f1, f1+f2, 2*f2])
aq = np.array([1., .5, 1., .5])
# Exact algebra checked against an integer-period sampled signal.
t = np.arange(200000)/1000
x = np.cos(2*np.pi*f1*t)+np.cos(2*np.pi*f2*t)
q = x*x-1
q_exact = np.cos(2*np.pi*t[:,None]*fq)@aq
identity_error = float(np.max(np.abs(q-q_exact)))
assert identity_error < 1e-10  # trig phase roundoff over 8,000 carrier cycles
# Projection onto difference-frequency sine and cosine (10 exact cycles).
iso_basis = np.exp(-2j*np.pi*(f2-f1)*t)
x_iso = 2*np.mean(x*iso_basis)
q_iso = 2*np.mean(q*iso_basis)
assert abs(x_iso)<1e-12 and abs(q_iso-1)<1e-10

fig, ax = plt.subplots(1,3,figsize=(180/25.4,66/25.4))
fig.subplots_adjust(left=.073,right=.98,bottom=.23,top=.78,wspace=.52)
for i,a in enumerate(ax):
    a.text(-.20,1.11,chr(97+i),transform=a.transAxes,fontweight='bold',fontsize=10)
# a: input carrier lines, exact amplitudes.
ax[0].vlines([f1,f2],0,[1,1],color=gray,lw=1.8)
ax[0].plot([f1,f2],[1,1],'o',color=gray,ms=4)
ax[0].set(xlim=(39.97,40.08),ylim=(0,1.18),xlabel='Frequency (Hz)',ylabel='Input amplitude')
ax[0].set_xticks([40,40.05],['40.00','40.05'])
ax[0].set_yticks([0,.5,1])
# b: absent input ISO and generated quadratic line.
ax[1].axhline(0,color=gray,lw=1.2,label=r'Input $x$')
ax[1].vlines(f2-f1,0,1,color=blue,lw=1.8)
ax[1].plot([f2-f1],[1],'o',color=blue,ms=4,label=r'$x^2-1$')
ax[1].set(xlim=(0,.12),ylim=(-.07,1.18),xlabel='Frequency (Hz)',ylabel='ISO amplitude')
ax[1].set_xticks([0,.05,.1],['0','0.05','0.10'])
ax[1].set_yticks([0,.5,1])
ax[1].legend(loc='upper right',frameon=False,handlelength=1.2,borderpad=0)
# c: steady outputs of the same linear one-pole 1-Hz filter.
tshow=np.linspace(0,40,40001)
def filter_lines(freq,amp):
    h=1/(1+1j*np.asarray(freq))
    return np.real(np.exp(2j*np.pi*tshow[:,None]*np.asarray(freq))@(np.asarray(amp)*h))
yx=filter_lines([f1,f2],[1,1])
yq=filter_lines(fq,aq)
ax[2].plot(tshow,yx,color=gray,lw=.3,label=r'Filtered $x$',rasterized=True)
ax[2].plot(tshow,yq,color=blue,lw=.8,label=r'Filtered $x^2-1$',rasterized=True)
ax[2].set(xlim=(0,40),ylim=(-1.18,1.18),xlabel='Time (s)',ylabel='Filtered output')
ax[2].set_xticks([0,20,40]); ax[2].set_yticks([-1,0,1])
# Legend above the trace rather than across the data.
ax[2].legend(loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False,handlelength=1.2,borderpad=0,fontsize=7.8)
findings=overlap.check(fig,name='figS3_frequency_conversion',textwidth_in=164/25.4,min_pt=7,check_clipping=True)
if findings:
    raise SystemExit(str(findings))
fig.savefig(OUT/'figS3_frequency_conversion.pdf')
fig.savefig(OUT/'figS3_frequency_conversion.png',dpi=180)
plt.close(fig)
# Covariance and Pearson FC are different objects even in a symmetric example.
W=np.array([[0.,1.,.2],[1.,0.,.5],[.2,.5,0.]])
a,g,qwhite=2.,.8,1.
J=-a*np.eye(3)+g*W
K=qwhite/2*np.linalg.inv(a*np.eye(3)-g*W)
R=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
def comm(A,B):
    return float(np.linalg.norm(A@B-B@A)/(np.linalg.norm(A)*np.linalg.norm(B)))
lyapunov=float(np.max(np.abs(J@K+K@J.T+qwhite*np.eye(3))))
assert lyapunov<1e-14 and comm(K,W)<1e-14 and comm(R,W)>.01
# Even-order observation need not break shared modes: homogeneous cycle example.
Wc=np.zeros((5,5))
for i in range(5): Wc[i,(i+1)%5]=Wc[(i+1)%5,i]=1
Kc=.5*np.linalg.inv(3*np.eye(5)-.4*Wc)
assert comm(2*Kc*Kc,Wc)<1e-14
checks={'kind':'analytic illustration, not a neural simulation','frequencies_hz':[f1,f2],
    'quadratic_identity_max_abs_error':identity_error,'input_iso_abs':float(abs(x_iso)),
    'quadratic_iso_coefficient_real_imag':[float(q_iso.real),float(q_iso.imag)],
    'filter':'H(f)=1/(1+i f/1Hz), steady response, not BOLD',
    'figcheck':findings,'source_width_mm':180,'placed_width_mm':164,'min_base_pt':7.8,
    'linear_witness':{'W':W.tolist(),'a':a,'g':g,'q':qwhite,'max_real_eigenvalue':float(np.max(np.linalg.eigvalsh(J))),
      'lyapunov_max_abs_error':lyapunov,'covariance_commutator_relative':comm(K,W),
      'pearson_fc_commutator_relative':comm(R,W),
      'squared_gaussian_cycle_covariance_commutator_relative':comm(2*Kc*Kc,Wc)}}
(OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
