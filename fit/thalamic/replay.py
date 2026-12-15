"""Reproduce the two paired noise contrasts from means and covariances. Python 3, no dependencies."""
from pathlib import Path
from statistics import mean, pstdev
from math import sqrt, isclose, factorial, prod
from itertools import combinations_with_replacement
from collections import Counter
import json


def estimate(view, indices):
    """Row zero is empirical FC. The remaining rows are simulated FC on the six inputs."""
    a, v = view["means"], view["covariance"]
    x = mean(a[i] for i in indices)
    vx = mean(v[i][j] for i in indices for j in indices)
    c = mean(v[0][i] for i in indices)
    denom = vx + v[0][0] + (x-a[0])**2
    r = c / sqrt(vx*v[0][0])
    mse = denom-2*c
    rho = 2*c/denom
    assert isclose(rho, 1-mse/denom, abs_tol=1.e-13)
    # This factorization separates spatial agreement from the two deviations in scale.
    contrast = 2*sqrt(vx*v[0][0])/(vx+v[0][0])
    level = (vx+v[0][0])/denom
    assert isclose(r*contrast*level, rho, abs_tol=1.e-13)
    return dict(concordance=rho, Pearson=r, MSE=mse, mean=x, sd=sqrt(vx),
                empirical_mean=a[0], empirical_sd=sqrt(v[0][0]), spread_factor=contrast,
                level_factor=level)


def score(row, omit=0):
    keys = [i for i in range(1,7) if i!=omit]
    unadjusted, adjusted = [estimate(view,keys) for view in row["views"]]
    return {k:[unadjusted[k],adjusted[k],(unadjusted[k]+adjusted[k])/2]
            for k in ("concordance","Pearson","MSE")}, [unadjusted,adjusted]


def paired(rows):
    assert len(rows)==3 and [r["point"]["sigma"] for r in rows[1:]]==[125,150]
    assert len(set(rows[0]["keys"]))==6
    anchor=rows[0]
    for row in rows:
        assert row["keys"]==anchor["keys"]
        for k in ("regime","I","G","beta","background"):
            assert row["point"][k]==anchor["point"][k]
    metrics=[score(row) for row in rows]
    ref=metrics[0][0]["concordance"]
    out=[]
    for row,(val,views) in zip(rows,metrics):
        change=[a-b for a,b in zip(val["concordance"],ref)]
        loo=[]
        for i in range(1,7):
            x=score(row,i)[0]["concordance"]
            y=score(anchor,i)[0]["concordance"]
            loo.append([a-b for a,b in zip(x,y)])
        se=[sqrt(5)*pstdev(col) for col in zip(*loo)]
        out.append(dict(**val,views=views,change_in_concordance=change,paired_jackknife_SE=se,
                        sigma=row["point"]["sigma"],positive_omissions=sum(v[2]>0 for v in loo)))
    return out


def all_resamples(rows):
    """Conditional check. Retain each empirical target and resample six shared draws.

    All 6**6 resamples reduce to 462 different vectors of multiplicities.
    """
    count=0
    up=[0,0]
    for keys in combinations_with_replacement(range(1,7),6):
        copies=factorial(6)//prod(factorial(k) for k in Counter(keys).values())
        j=[mean(estimate(x,keys)["concordance"] for x in z["views"]) for z in rows]
        for i in [0,1]:
            if j[i+1]>j[0]:
                up[i]+=copies
        count+=copies
    assert count==6**6
    return {"draws":count,"fraction_above_reference":[k/count for k in up]}


if __name__=="__main__":
    d=json.loads(Path(__file__).with_name("moments.json").read_text())
    for name,panel in d["panels"].items():
        print(name)
        print("amplitude    without GSR     with GSR         J      change      SE")
        for z in paired(panel):
            a,b,j=z["concordance"]
            delta,se=z["change_in_concordance"][2],z["paired_jackknife_SE"][2]
            print(f"{z['sigma']:9.3f} {a:14.6f} {b:12.6f} {j:10.6f} {delta:+10.6f} {se:9.6f}")
        if name.startswith("CPU"):
            fractions=all_resamples(panel)["fraction_above_reference"]
            print("Fraction of paired simulation resamples above reference (125, 150):",
                  ", ".join(f"{p:.3f}" for p in fractions))
