"""All-subset PING sampling and frozen-normalization noise-readout sensitivity.

No new neural trajectories. Subsets overlap and their ranges are descriptive,
not confidence intervals. Direct-noise weight is varied in the observation
only, never in the already simulated neuronal dynamics.
"""
from pathlib import Path
import hashlib
import itertools as it
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'manuscript/code/ping'))
import r1_stage3 as s3
import network82_calib as cal

WEIGHTS=(0.,.25,.5,.75,1.)
SEEDS=(4101,4102,4201,4202,4203,4204)
IX=np.triu_indices(82,1)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def corr(a,b): return float(np.corrcoef(a,b)[0,1])
def fc(C):
    assert np.all(np.isfinite(C)) and np.all(np.diag(C)>0)
    d=np.sqrt(np.diag(C));return C/np.outer(d,d)
def stats(x):
    x=np.asarray(x);return dict(n=int(x.size),min=float(x.min()),q1=float(np.quantile(x,.25)),
        median=float(np.median(x)),q3=float(np.quantile(x,.75)),max=float(x.max()))

def main():
    SC=np.asarray(s3.setup()['net']['W'])[IX];target=cal.load_target()
    sources={};E={};Z={};P={};closures=[];witness=[];means={}
    for group,ids in [('plus',(1401,1402)),('minus',SEEDS)]:
        for seed in ids:
            if group=='plus':
                folder='2026-10-22_klaus_natc';cid=f's3b_q2nnative_a1_b-1.5_ell0.45_ic{seed}_dt0.25ms'
            else:
                folder='2026-10-22_klaus_noisyf' if seed<4200 else '2026-10-23_klaus_noiseens'
                prefix='q2m' if seed<4200 else 'q2e'
                cid=f's3b_{prefix}native_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms'
            base=ROOT/'notes'/folder;path=base/'records'/(cid+'.npz')
            result=json.loads((base/'results'/(cid+'.json')).read_text());digest=sha(path)
            assert digest==result['npz_sha256'];sources[str(path.relative_to(ROOT))]=digest
            with np.load(path) as a:
                A=a['coef'][2,:,0];B=a['bold_component_coef'];assert not a['flag'][2,:,0].any()
                closure=float(np.linalg.norm(B.sum(0)-A)/np.linalg.norm(A));assert closure<1e-9;closures.append(closure)
                L=B[0]+B[1];N=np.zeros_like(L) if group=='plus' else B[2]
                for w in range(2):
                    C0=(L[w]@L[w].conj().T).real
                    C1=(L[w]@N[w].conj().T+N[w]@L[w].conj().T).real
                    C2=(N[w]@N[w].conj().T).real
                    for weight in WEIGHTS:
                        C=C0+weight*C1+weight**2*C2
                        direct=L[w]+weight*N[w];D=(direct@direct.conj().T).real
                        err=float(np.linalg.norm(C-D)/np.linalg.norm(D));assert err<1e-12;witness.append(err)
                        e=fc(C)[IX];key=(group,seed,w+1,weight)
                        E[key]=e;Z[key]=cal.target_transform(e)[0];P[key]=(4/3)*1e-12*np.diag(C)
                        if weight==1:
                            F=fc((A[w]@A[w].conj().T).real)[IX]
                            assert np.max(abs(e-F))<1e-10
    subsets=[];splits=[];window_repeatability=[];cross=[]
    for group,ids in [('plus',(1401,1402)),('minus',SEEDS)]:
        for weight in WEIGHTS:
            for seed in ids:
                a,b=[E[group,seed,w,weight] for w in (1,2)]
                window_repeatability.append(dict(group=group,seed=seed,weight=weight,r=corr(a,b)))
            for w in (1,2):
                for n in range(1,len(ids)+1):
                    for ss in it.combinations(ids,n):
                        mean=np.mean([E[group,s,w,weight] for s in ss],0)
                        zmean=np.mean([Z[group,s,w,weight] for s in ss],0)
                        key=(group,w,weight,ss);means[key]=mean
                        subsets.append(dict(group=group,window=w,weight=weight,n=n,seeds=ss,
                            r_sc=corr(mean,SC),empirical_z_r=corr(zmean,target),
                            empirical_z_rmse=float(np.sqrt(np.mean((zmean-target)**2))),
                            mean_fc=float(mean.mean()),edge_sd=float(mean.std())))
                for n in range(1,len(ids)//2+1):
                    for aa in it.combinations(ids,n):
                        rem=[x for x in ids if x not in aa]
                        for bb in it.combinations(rem,n):
                            if aa>=bb:continue
                            a,b=means[group,w,weight,aa],means[group,w,weight,bb]
                            splits.append(dict(group=group,window=w,weight=weight,n=n,a=aa,b=bb,
                                r=corr(a,b),rmse=float(np.sqrt(np.mean((a-b)**2)))))
    for w in (1,2):
        pp=means['plus',w,1.,(1401,1402)]
        for weight in WEIGHTS:
            mm=means['minus',w,weight,SEEDS]
            cross.append(dict(window=w,weight=weight,n_plus=2,n_minus=6,r=corr(pp,mm),
                rmse=float(np.sqrt(np.mean((pp-mm)**2))),power_ratio_to_weight1=float(np.median(
                    np.median([P['minus',s,w,weight] for s in SEEDS],0)/
                    np.median([P['minus',s,w,1.] for s in SEEDS],0)))))
    summary=[]
    for group,ids in [('plus',(1401,1402)),('minus',SEEDS)]:
        for w in (1,2):
            for weight in WEIGHTS:
                for n in range(1,len(ids)+1):
                    rr=[r for r in subsets if (r['group'],r['window'],r['weight'],r['n'])==(group,w,weight,n)]
                    dd=[r for r in splits if (r['group'],r['window'],r['weight'],r['n'])==(group,w,weight,n)]
                    summary.append(dict(group=group,window=w,weight=weight,n=n,
                        **{k:stats([r[k] for r in rr]) for k in ('r_sc','empirical_z_r','empirical_z_rmse')},
                        disjoint_r=stats([r['r'] for r in dd]) if dd else None))
    out=dict(scope=__doc__,weights=WEIGHTS,minus_seeds=SEEDS,sources=sources,
        target_sha256=sha(cal.TARGET),max_component_closure=max(closures),
        covariance_polynomial_witness_max=max(witness),new_trajectories=0,
        subsets=subsets,disjoint_subsets=splits,window_repeatability=window_repeatability,
        cross=cross,summary=summary,
        observation='local + incoming + weight * direct-noise component under each archive original positive normalization',
        resolution='Weight 1 inherits zero flags; other weights have finite positive band variance and closure but no inherited full-spectrum resolution flag.')
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
    for w in (1,2):
        for n in (1,2,3,4,6):
            r=next(r for r in summary if (r['group'],r['window'],r['weight'],r['n'])==('minus',w,1.,n))
            print('sampling',w,n,'SC',r['r_sc']['median'],'emp',r['empirical_z_r']['median'],'disjoint',r['disjoint_r'])
        for weight in WEIGHTS:
            r=next(r for r in subsets if (r['group'],r['window'],r['weight'],r['n'])==('minus',w,weight,6))
            print('weight',w,weight,r['r_sc'],r['empirical_z_r'],r['empirical_z_rmse'])
    print('cross',cross)

if __name__=='__main__': main()
