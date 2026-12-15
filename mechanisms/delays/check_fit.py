"""Reproduce the fixed-setting delay comparisons using only Python and NumPy.

The input includes the mean FC matrices for the three groups. To recompute
paired intervals we also have the means and covariances of the FC vectors
of each participant and simulation. Individual participant matrices and
the simulation time series are not needed for this replay.
"""
from pathlib import Path
import hashlib
import json
import os

for key in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
REGIMES=("cycle","damped")
ARMS=("instantaneous","delayed")
GROUPS=("development","evaluation","cohort")
PANELS=("without GSR","with GSR","average")
I,J=np.triu_indices(82,1)


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=5.e-11)


def intervals(samples,archive):
    for p,label in ((2.5,"lower"),(50.,"median"),(97.5,"upper")):
        same(np.percentile(samples,p,axis=0),archive[label])


def matrix_properties(fc,w,archive):
    assert fc.shape==(3321,) and np.max(np.abs(fc))<=1.
    block=np.zeros((82,82))
    block[I,J]=fc
    lr=block[:34,34:68]
    same(np.mean(fc),archive["mean"])
    same(np.std(fc),archive["sd"])
    same(np.corrcoef(fc,w)[1,0],archive["r_sc"])
    same(np.diag(lr).mean(),archive["matching"])
    same(lr[~np.eye(34,dtype=bool)].mean(),archive["other"])
    same(archive["matching"]-archive["other"],archive["difference"])


def scores(model,observed,w,archive):
    """Use mean squared error to recover concordance, in each condition."""
    for axis,(x,y) in enumerate(zip(model,observed)):
        err=np.mean((x-y)**2)
        same(np.corrcoef(x,y)[0,1],archive["Pearson"][axis])
        same(err,archive["MSE"][axis])
        den=x.var()+y.var()+(x.mean()-y.mean())**2
        same(1.-err/den,archive["concordance"][axis])
        matrix_properties(x,w,archive["properties"][axis])
    for key in ("concordance","Pearson","MSE"):
        same(np.mean(archive[key][:2]),archive[key][2])


def paired_ccc(moments,part,keys,indices,block):
    """One linear combination for people, one for simulations.

    If k is the row of weights of the six starts and a is the fraction
    of 695-frame scans, the simulation weights are [a k, (1-a) k].
    For weights d on all vectors, the variance is d' gram d. The score
    is one minus squared disagreement over the reference denominator.
    """
    s=part@moments["short"][indices,None]
    sim=np.hstack([s*keys,(1.-s)*keys])
    ids=np.r_[indices,50+12*block+np.arange(12)]
    diff=np.hstack([-part,sim])
    mean=moments["means"][:,ids]
    grams=moments["gram"][:,ids,:][:,:,ids]
    def var(g,d):
        return np.sum(d*(d@g),axis=1)
    n=part.shape[1]
    result=[]
    for mu,g in zip(mean,grams):
        shift=(diff@mu)**2
        squared=var(g,diff)+shift
        total=var(g[:n,:n],part)+var(g[n:,n:],sim)+shift
        result.append(1.-squared/total)
    return np.column_stack([*result,(result[0]+result[1])*.5])


def amplitude(model,report,k):
    values=[]
    for arm,a in zip(ARMS,model):
        x=[]
        for row in a["observations"]:
            th=np.asarray(row["thalamic_pct"])
            x.append(np.hstack([np.mean(row["cortical_pct"]),
                                np.mean(row["all_parcels_pct"]),th.mean(axis=0)]))
        values.append(np.asarray(x))
        same(values[-1].mean(axis=0),report[arm])
        assert report["keys"]==[o["key"] for o in a["observations"]]
    a,b=values
    same(b/a,report["paired_ratios"])
    same(np.sum(b>a,axis=0),report["larger"])
    same(b.mean(axis=0)/a.mean(axis=0),report["ratio"])
    intervals((k@b)/(k@a),report["interval"])


def verify(d,matrices,moments):
    assert d["draws"]==20000 and d["seed"]==48612130
    rng=np.random.default_rng(d["seed"])
    def draw(n):
        return rng.multinomial(n,[1/n]*n,size=d["draws"])/n
    keys={r:draw(6) for r in REGIMES}
    assert moments["gram"].shape==(2,98,98)
    assert all(moments["labels"][i][2:]==moments["labels"][i+34][2:] for i in range(34))
    for reg in REGIMES:
        amplitude(d["models"][reg],d["amplitude"][reg],keys[reg])
    for role in GROUPS:
        ids=np.arange(50) if role=="cohort" else np.where(moments["role"]==role)[0]
        n=len(ids)
        part=draw(n)
        row=d["groups"][role]
        assert n==row["n"] and sum(moments["short"][ids])==row["short"]
        human=matrices[role+"_human"]
        for x,r in zip(human,row["human"]):
            matrix_properties(x,moments["structural"],r)
        for i,reg in enumerate(REGIMES):
            draws=[]
            direct=[]
            leave=[]
            for j,arm in enumerate(ARMS):
                target=row["models"][reg][arm]
                model=matrices[role+"_"+reg+"_"+arm]
                scores(model,human,moments["structural"],target)
                weights=np.vstack([np.full(6,1./6),(1.-np.eye(6))/5.,np.eye(6)])
                test=paired_ccc(moments,np.full((13,n),1/n),weights,ids,2*i+j)
                same(test[0],target["concordance"])
                same(test[1:7],target["leave_out"])
                same(test[7:],target["individual"])
                same(np.sqrt(5.)*test[1:7].std(axis=0),target["jackknife_se"])
                direct.append(test[0])
                leave.append(test[1:7])
                b=paired_ccc(moments,part,keys[reg],ids,2*i+j)
                intervals(b,target["interval"])
                draws.append(b)
            change=row["contrast"][reg]
            intervals(draws[1]-draws[0],change["interval"])
            same(direct[1]-direct[0],change["delayed_minus_instant"])
            same(leave[1]-leave[0],change["leave_out"])
            same(np.sqrt(5.)*(leave[1]-leave[0]).std(axis=0),change["jackknife_se"])
            print(role,reg,"mean concordance, instantaneous and delayed",*(round(x[-1],5) for x in direct))


if __name__=="__main__":
    manifest=HERE/"delay_manifest.json"
    if manifest.exists():
        for name,digest in json.loads(manifest.read_text()).items():
            assert Path(name).name==name
            assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    with np.load(HERE/"matrices.npz",allow_pickle=False) as x,np.load(HERE/"moments.npz",allow_pickle=False) as moments:
        verify(json.loads((HERE/"comparison.json").read_text()),x,moments)
    print("All point estimates, paired differences and 95% intervals agree.")
