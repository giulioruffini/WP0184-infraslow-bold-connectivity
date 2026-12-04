"""Check the short-period spectral benchmark against a four-window embedding.

Uses the exact production-cadence periodic-Hann Fourier kernel on a 1000-s
window of a Gaussian field with period 4000 s. No nonlinear trajectories.
"""
import json,time
from pathlib import Path
import numpy as np
from ping_linear_sampling import load,factors,calculate,corr,summary,fc,IX

def dirichlet(a,N):
    a=np.asarray(a)
    if np.any(abs(a)>.5):
        a=a-np.rint(a)
    return np.exp(-1j*np.pi*a*(N-1))*np.sinc(N*a)/np.sinc(a)

def hann(a,N):
    return .5*dirichlet(a,N)-.25*dirichlet(a-1/N,N)-.25*dirichlet(a+1/N,N)

def main():
    start=time.monotonic();pd,SC,target,true,plus,pins=load()
    N=2_000_000;dt=.0005;k=np.arange(10,101)
    freq=np.arange(1,4001)/4000
    T=factors(pd,freq)
    Kp=hann(k[:,None]/N-freq[None,:]*dt,N)
    Km=hann(k[:,None]/N+freq[None,:]*dt,N)
    # Full-window mean subtraction contributes Hann(k/N)*mean(exponential),
    # which is zero at primary bins. Check before omitting that term.
    demean=float(np.max(abs(hann(k/N,N))));assert demean<1e-12
    q=np.sum(abs(Kp)**2+abs(Km)**2,axis=0)
    C=np.einsum('f,fij,fkj->ik',q,T,T.conj(),optimize=True).real
    half=freq<=.5
    Chalf=np.einsum('f,fij,fkj->ik',q[half],T[half],T[half].conj(),optimize=True).real
    # Boundary-weight check on the original 1000-s frequency grid: only
    # k and k+-1 survive, with coefficients 1/2 and -1/4.
    short=np.arange(9,102)/1000
    H=hann(k[:,None]/N-short[None,:]*dt,N)
    exact=np.zeros(H.shape)
    for row,bin_ in enumerate(k):
        exact[row,bin_-10]=-.25;exact[row,bin_-9]=.5;exact[row,bin_-8]=-.25
    kernel_err=float(np.max(abs(H-exact)));assert kernel_err<1e-8
    # 240 independent draws; no fitted parameter or chosen covariance.
    rng=np.random.default_rng(4862318);Es=[];Cs=np.zeros((82,82))
    T=T[half];Kp=Kp[:,half];Km=Km[:,half]
    for batch in range(40):
        z=(rng.normal(size=(6,len(T),82))+1j*rng.normal(size=(6,len(T),82)))/np.sqrt(2)
        y=np.einsum('fij,bfj->bif',T,z,optimize=True)
        A=y@Kp.T+y.conj()@Km.T
        E,cc=calculate(A);Es.append(E);Cs+=cc.sum(0)
    E=np.concatenate(Es)
    six=[E[i:i+6].mean(0) for i in range(0,len(E),6)]
    out=dict(scope=__doc__,pins=pins,period_s=4000,window_s=1000,estimator_dt=dt,
        covariance_fmax_hz=1.,sample_fmax_hz=.5,draws=len(E),
        mean_removal_kernel_max=demean,periodic_kernel_witness_max=kernel_err,
        fmax_half_to_one_fc_max=float(np.max(abs(fc(C)-fc(Chalf)))),
        window_vs_stationary_fc_r=corr(fc(C)[IX],true),
        window_vs_stationary_fc_max=float(np.max(abs(fc(C)[IX]-true))),
        sampled_covariance_r_expected=corr(fc(Cs)[IX],fc(Chalf)[IX]),
        individual_sc=summary([corr(e,SC) for e in E]),
        individual_repeatability=summary([corr(E[i],E[i+1]) for i in range(0,len(E),2)]),
        six_seed_sc=summary([corr(e,SC) for e in six]),wall_s=time.monotonic()-start,
        limitation='The spectral cutoff/period checks assess this Gaussian reference, not nonlinear dynamics or an exact stochastic-step equivalence.')
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
