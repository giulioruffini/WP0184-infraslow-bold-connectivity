"""Gaussian spectral benchmark for finite-window FC, not neural trajectories.

Primary benchmark: periodic 1000-s stationary Gaussian linear-response field,
closed 0.01-0.1-Hz bins and periodic Hann, exactly as the production band taper.
This matches the finite-window estimator within a periodic spectral model;
it is not a claim of exact finite-duration nonlinear PING statistics.
"""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'manuscript/code/ping'))
import r1_core as rc
import r1_stage2 as s2
import r1_stage3 as s3
import network82_calib as cal

IX=np.triu_indices(82,1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def corr(a,b):return float(np.corrcoef(a,b)[0,1])
def fc(C):
    d=np.sqrt(np.diag(C));assert np.all(d>0);return C/np.outer(d,d)
def summary(v):
    v=np.asarray(v);return dict(n=len(v),mean=float(v.mean()),sd=float(v.std()),
        q05=float(np.quantile(v,.05)),median=float(np.median(v)),q95=float(np.quantile(v,.95)))

def load():
    p=ROOT/'notes/2026-10-17_klaus_R1/stage2/records/s2_mu-4_a1_b0.5_ell0.6.npz'
    side=json.loads(p.with_suffix('.json').read_text());assert sha(p)==side['npz_sha256']
    c=side['meta']['case'];net=s3.setup()['net']
    with np.load(p) as a:
        cn=rc.coupled_net(net,c['G'],c['m'],a['p']);pd=s2.port_data(cn,a['x'])
    atlas=p.parent.parent/'atlas'/p.name
    aside=json.loads(atlas.with_suffix('.json').read_text());assert sha(atlas)==aside['npz_sha256']
    with np.load(atlas) as a:
        C=a['iso_I_bold_64'].real;true=fc(C)[IX]
        err=max(float(np.max(abs(s2.transfers(pd,f)['TX']-a[f'TX_{f}']))) for f in (0.,.01,.03,.1))
        assert err<1e-10
    plus=[]
    for seed in (1401,1402):
        pp=ROOT/'notes/2026-10-22_klaus_natc/records'/f's3b_q2nnative_a1_b-1.5_ell0.45_ic{seed}_dt0.25ms.npz'
        with np.load(pp) as a:
            plus.append([fc((A@A.conj().T).real)[IX] for A in a['coef'][2,:,0]])
    return pd,net['W'][IX],cal.load_target(),true,np.mean(plus,0),dict(setting_sha256=sha(p),atlas_sha256=sha(atlas),transfer_witness_max=err)

def factors(pd,freq):
    out=[]
    for f in freq:
        T=s2.transfers(pd,float(f))['TX']
        out.append(np.sqrt(s2.bold_gain2(float(f)))*T/pd['muX'][:,None])
    return np.array(out)

def calculate(A):
    # A: draws x regions x bins.
    C=(A@A.conj().transpose(0,2,1)).real
    d=np.sqrt(np.diagonal(C,axis1=1,axis2=2))
    F=C/(d[:,:,None]*d[:,None,:])
    return F[:,IX[0],IX[1]],C

def run():
    t0=time.monotonic();pd,SC,target,true,plus,pins=load()
    freq=np.arange(9,102)/1000
    T=factors(pd,freq)
    # Scale cancels in FC, but preserve the cross-bin Hann correlations.
    expected_C=np.einsum('fij,fkj->ik',T[1:-1],T[1:-1].conj()).real*.25
    expected_C+=np.einsum('fij,fkj->ik',T[:-2],T[:-2].conj()).real*.0625
    expected_C+=np.einsum('fij,fkj->ik',T[2:],T[2:].conj()).real*.0625
    expected=fc(expected_C)[IX]
    rng=np.random.default_rng(4862317);allE=[];Csum=np.zeros((82,82))
    for batch in range(100):
        z=(rng.normal(size=(12,len(freq),82))+1j*rng.normal(size=(12,len(freq),82)))/np.sqrt(2)
        y=np.einsum('fij,bfj->bif',T,z,optimize=True)
        A=.5*y[:,:,1:-1]-.25*(y[:,:,:-2]+y[:,:,2:])
        E,C=calculate(A);allE.append(E);Csum+=C.sum(0)
    E=np.concatenate(allE);Z=np.array([cal.target_transform(e)[0] for e in E])
    groups=[]
    for n in (1,2,3,4,6):
        rows=[]
        for start in range(0,len(E)-n+1,n):
            e=E[start:start+n].mean(0);z=Z[start:start+n].mean(0)
            rows.append(dict(r_sc=corr(e,SC),empirical_z_r=corr(z,target),
                empirical_z_rmse=float(np.sqrt(np.mean((z-target)**2))),r_true=corr(e,true),
                r_plus_w1=corr(e,plus[0]),r_plus_w2=corr(e,plus[1])))
        groups.append(dict(n=n,ensembles=len(rows),metrics={k:summary([r[k] for r in rows]) for k in rows[0]}))
    within=[corr(E[i],E[i+1]) for i in range(0,len(E),2)]
    out=dict(scope=__doc__,noise_seed=4862317,draws=len(E),new_neural_trajectories=0,pins=pins,
        expected_periodic_fc_r_sc=corr(expected,SC),expected_periodic_fc_r_continuous=corr(expected,true),
        max_periodic_continuous_fc_difference=float(np.max(abs(expected-true))),
        sampled_covariance_fc_r_expected=corr(fc(Csum)[IX],expected),
        empirical_of_mean_transformed_records=corr(Z.mean(0),target),
        empirical_of_expected_fc=corr(cal.target_transform(expected)[0],target),
        individual_pair_repeatability=summary(within),ensembles=groups,
        wall_s=time.monotonic()-t0)
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':run()
