"""Post-selection sensitivity to homologous cortical connections.

Keep every time series, GSR estimate, parameter and scan length fixed. Only
the list of pairs scored changes. Run with --collect once in the study tree.
Subsequent checks need the portable archive and NumPy alone.
"""
from pathlib import Path
import json
import sys
from check_fit import (np, same, paired_ccc, REGIMES, ARMS, GROUPS, I, J, HERE)

SOURCE = HERE / "comparison.json"
SUB = HERE / "regional_moments.npz"
OUT = HERE / "subsets.json"
BOTH = J < 68
HOMO = (I < 34) & (J == I + 34)
MASK = dict(all_pairs=np.ones_like(HOMO), except_homologues=~HOMO,
            cortex=BOTH, other_cortical=BOTH & ~HOMO)
assert [int(m.sum()) for m in MASK.values()] == [3321,3287,2278,2244]


def collect(d):
    from signals import group, TARGET, enc, sha, EDGES
    from compare import DEVICES
    assert sha(TARGET) == d["inputs"]["people"]
    with np.load(TARGET, allow_pickle=False) as t:
        np.testing.assert_array_equal((I,J),EDGES)
        np.testing.assert_array_equal((t["edge_i"],t["edge_j"]),EDGES)
        sources = [t["fc_full"]]
    for reg in REGIMES:
        inputs = {}
        for record,cpu in zip(d["models"][reg],DEVICES,strict=True):
            keys = [o["key"] for o in record["observations"]]
            rebuilt,fc = group(record["setting"],keys,cpu,inputs)
            assert json.loads(json.dumps(rebuilt,default=enc)) == record
            sources.append(fc.transpose(1,0,2,3).reshape(12,2,-1))
    a = np.concatenate(sources,axis=0).transpose(1,0,2)
    assert a.shape == (2,98,3321)
    data = {}
    with np.load(HERE/"moments.npz",allow_pickle=False) as ref:
        for name,keep in MASK.items():
            f = a[:,:,keep]
            m = f.mean(-1)
            g = f - m[...,None]
            gram = g @ g.transpose(0,2,1) / keep.sum()
            if name == "all_pairs":
                same(ref["means"],m)
                same(ref["gram"],gram)
            else:
                data[name+"_means"] = m
                data[name+"_gram"] = gram
    if SUB.is_file():
        with np.load(SUB,allow_pickle=False) as ref:
            assert set(data) == set(ref)
            for k,v in data.items():
                same(v,ref[k])
    else:
        np.savez_compressed(SUB,**data)


def interval(z):
    return np.percentile(z,[2.5,97.5],axis=0).T.tolist()


def evaluate(d,full,sub,fc):
    rng = np.random.default_rng(d["seed"])
    def draw(n):
        return rng.multinomial(n,[1/n]*n,size=d["draws"])/n
    keys = {r:np.vstack([np.full(6,1./6),draw(6)]) for r in REGIMES}
    out = dict(order=["without GSR","with GSR","average"],counts={k:int(v.sum()) for k,v in MASK.items()},
               draws=d["draws"],seed=d["seed"],results={})
    for name in GROUPS:
        ids = np.arange(50) if name=="cohort" else np.where(full["role"]==name)[0]
        n = len(ids)
        part = np.vstack([np.full(n,1./n),draw(n)])
        out["results"][name] = {}
        for index,reg in enumerate(REGIMES):
            result = out["results"][name][reg] = {}
            differences = {}
            for key,mask in MASK.items():
                moments = full if key=="all_pairs" else {
                    "means":sub[key+"_means"],"gram":sub[key+"_gram"],"short":full["short"]}
                item = result[key] = {}
                z = []
                for j,arm in enumerate(ARMS):
                    values = paired_ccc(moments,part,keys[reg],ids,2*index+j)
                    z.append(values)
                    x = fc[f"{name}_{reg}_{arm}"][:,mask]
                    y = fc[name+"_human"][:,mask]
                    c = 2*np.mean((x-x.mean(1)[:,None])*(y-y.mean(1)[:,None]),axis=1)
                    score = c/(x.var(1)+y.var(1)+(x.mean(1)-y.mean(1))**2)
                    same(values[0],np.r_[score,score.mean()])
                    item[arm] = values[0].tolist()
                delta = z[1]-z[0]
                differences[key] = delta
                item["change"] = delta[0].tolist()
                item["interval"] = interval(delta[1:])
                if key == "all_pairs":
                    interval0 = d["groups"][name]["contrast"][reg]["interval"]
                    same(np.array(item["interval"]).T,[interval0[t] for t in ("lower","upper")])
            for with_h,without_h in [("all_pairs","except_homologues"),("cortex","other_cortical")]:
                delta = differences[without_h]-differences[with_h]
                result[with_h+"_change_on_removal"] = dict(estimate=delta[0].tolist(),interval=interval(delta[1:]))
            if name=="cohort":
                for k,v in result.items():
                    print(reg,k,round(v.get("change",v.get("estimate"))[1],5),np.round(v["interval"][1],5))
    return out


if __name__=="__main__":
    d=json.loads(SOURCE.read_text())
    if "--collect" in sys.argv:
        collect(d)
    with (np.load(HERE/"moments.npz",allow_pickle=False) as full,
          np.load(SUB,allow_pickle=False) as sub,
          np.load(HERE/"matrices.npz",allow_pickle=False) as fc):
        doc=evaluate(d,full,sub,fc)
    if OUT.exists():
        def check(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a:
                    check(a[key],b[key])
            elif isinstance(a,list) and not isinstance(a[0],str):
                same(a,b)
            else:
                assert a==b
        check(doc,json.loads(OUT.read_text()))
    elif "--collect" in sys.argv:
        OUT.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    else:
        raise FileNotFoundError(OUT)
