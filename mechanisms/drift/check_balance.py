"""Independently recover the forcing of the slow SL signal using Python and NumPy."""
import os
for v in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[v]="1"
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
SITES=("both thalami","cortex","other subcortex")
NAMES=("displacement","cubic","external")
N=82
F=np.arange(10,101)/1000.
CORTEX=np.arange(68)
TH=np.array([74,81])
OTHER=np.setdiff1d(np.arange(68,N),TH)
ROWS={"cortical":CORTEX,"thalamic":TH}


def forcing(parameters,sources,correction=None,return_state=False):
    o,c,g,pb,lam,U,h=(parameters[t] for t in
                      ("center","c","g","pb","lam","gain","filter"))
    n=len(sources["force"])
    assert sources["force"].shape==(n,4,2,N,91)
    assert h.shape==(len(F),) and U.shape==(N,N)
    alpha=lam+2*c*np.abs(o)**2
    gamma=c*o**2
    if correction is not None:
        alpha=alpha+correction[0]
        gamma=gamma+correction[1]
    # Invert the two by two matrix for w and its conjugate, then multiply
    # on the left by the two coefficients of the transmitted rate.
    plus=2j*np.pi*F-alpha[:,None]
    minus=2j*np.pi*F-alpha.conj()[:,None]
    det=plus*minus-np.abs(gamma[:,None])**2
    a=(g[:,None]*minus+(g*gamma).conj()[:,None])/det
    b=((g*gamma)[:,None]+g.conj()[:,None]*plus)/det
    H=a*pb[:,None]+b*pb.conj()[:,None]
    def local(x,y):
        return a*(x+1j*y)+b*(x-1j*y)
    qx,qy,dx,dy=sources["force"].transpose(1,0,2,3,4)
    ext=sources["external"]
    local_sources=np.stack([local(qx,qy),local(dx,dy),H*ext],axis=1)
    # Indices are simulation, term, source region set, window, parcel and frequency.
    masks=np.zeros((3,N))
    for j,regions in enumerate((TH,CORTEX,OTHER)):
        masks[j,regions]=1
    assert (masks.sum(0)==1).all()
    forcing=local_sources[:,:,None]*masks[None,None,:,None,:,None]
    r=np.empty_like(forcing)
    for jf in range(len(F)):
        L=np.eye(N)-H[:,jf,None]*U
        local_f=forcing[...,jf].reshape(-1,N)
        x=np.linalg.solve(L,local_f.T).T
        r[...,jf]=x.reshape(n,3,3,2,N)
    x=r*parameters["Jloc"]+U@r
    x[:,2]+=ext[:,None]*masks[None,:,None,:,None]
    out=x*h/sources["reference"][:,None,None,None,:,None]
    outputs={"rate":r,"drive":x,"bold":out}
    if return_state:
        # Reconstruct the two thalamic state components from the network
        # input and the local force. Use both signed frequencies.
        assert not np.any(ext)
        network=U@r.sum(axis=(1,2))
        rhs1=dx+1j*dy+network*pb[:,None]
        rhs2=dx-1j*dy+network*pb.conj()[:,None]
        z1=(rhs1*minus+gamma[:,None]*rhs2)/det
        z2=(rhs2*plus+gamma.conj()[:,None]*rhs1)/det
        check=g[:,None]*z1+g.conj()[:,None]*z2
        np.testing.assert_allclose(check,r.sum(axis=(1,2)),rtol=1.e-10,atol=1.e-12)
        return outputs,np.stack([z1,z2])
    return outputs


def stats(obs,model):
    energy=np.sum(np.abs(obs)**2)
    return dict(relative_energy=float(np.sum(np.abs(model)**2)/energy),
                projection=float(np.real(np.sum(model.conj()*obs))/energy),
                alone=float(np.sum(np.abs(obs-model)**2)/energy))


def numbers(observed,paths):
    # Compare each forcing term with the measured signal. Contributions
    # indexed by site refer to the site of the term in the equation.
    sites={}
    terms=paths.sum(axis=1)
    summed=terms.sum(axis=0)
    whole=stats(observed,summed)
    record=dict(energy=float(np.sum(np.abs(observed)**2)),relative_error=whole["alone"],
                projection=whole["projection"])
    for j,key in enumerate(NAMES):
        r=stats(observed,terms[j])
        r["omitting"]=stats(observed,summed-terms[j])["alone"]
        record[key]=r
    for j,name in enumerate(SITES):
        work=paths[:,j].sum(axis=0)
        sites[name]=dict(all=stats(observed,work),cubic=stats(observed,paths[1,j]),
                          error_if_absent=stats(observed,summed-work)["alone"])
    return record,sites


def match(actual,expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for k in expected:
            match(actual[k],expected[k])
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):
            match(a,b)
    else:
        np.testing.assert_allclose(actual,expected,rtol=2.e-10,atol=2.e-13)


def summarize(paths,observations,original):
    starts=[]
    for i,rec in enumerate(original["starts"]):
        assert rec["record"]["index"]==i
        areas={}
        for name,ids in ROWS.items():
            areas[name]={}
            for var,data in paths.items():
                target=np.take(observations[var][i],ids,axis=-2)
                pieces=np.take(data[i],ids,axis=-2)
                check,sites=numbers(target,pieces)
                match(check,rec["areas"][name][var])
                areas[name][var]=sites
        starts.append(areas)
    return starts


def only_fast(sources,triple):
    # Keep one site pair and one nonlinear force. The archived reference
    # levels still determine the gain of the hemodynamic response.
    force=np.zeros_like(sources["force"])
    for j,k in enumerate(TH):
        force[:,2:,:,k,:]=triple["fast"][:,:,:,j,:]
    return dict(force=force,external=np.zeros_like(sources["external"]),
                reference=sources["reference"])


def fast_numbers(params,data,observations,triple):
    total=np.take(data["force"][:,2:],TH,axis=3)
    fast=triple["fast"]
    assert fast.shape==total.shape==triple["rest"].shape
    pred=forcing(params,only_fast(data,triple))
    out=[]
    for i,full in enumerate(total):
        residual=np.linalg.norm(full-fast[i]-triple["rest"][i])/np.linalg.norm(full)
        assert residual<1.e-8
        rec=dict(forcing=stats(full,fast[i]))
        for name,ids in ROWS.items():
            rec[name]={}
            for var,p in pred.items():
                estimate=p[i,1,0]
                np.testing.assert_array_equal(estimate,p[i].sum((0,1)))
                y=np.take(observations[var][i],ids,axis=-2)
                rec[name][var]=stats(y,np.take(estimate,ids,axis=-2))
        out.append(rec)
    return out,pred


def feedback(params,triple,i):
    p=triple["mean_power"]
    b=triple["second_moment"]
    assert len(b)==len(p) and len(b) in (1,8)
    heldout=np.arange(len(p))!=i if len(p)>1 else np.ones(1,bool)
    a=np.zeros(N,complex)
    d=np.zeros(N,complex)
    a[TH]=2*params["c"][TH]*p[heldout].mean(0)
    d[TH]=params["c"][TH]*b[heldout].mean(0)
    return a,d


def mean_response(params,data,observations,triple):
    sources=only_fast(data,triple)
    out=[]
    all_paths=[]
    for i,fast in enumerate(triple["fast"]):
        a,b=feedback(params,triple,i)
        selected={k:v[i:i+1] for k,v in sources.items()}
        terms,z=forcing(params,selected,(a,b),True)
        pred={var:t[0,1,0] for var,t in terms.items()}
        all_paths.append(pred)
        za,zb=z[:,0]
        dc1=a[:,None]*za+b[:,None]*zb
        dc2=b.conj()[:,None]*za+a.conj()[:,None]*zb
        est=np.stack([.5*(dc1+dc2),-.5j*(dc1-dc2)])
        est=fast+np.take(est,TH,axis=2)
        truth=np.take(data["force"][i,2:],TH,axis=2)
        rec=dict(forcing=stats(truth,est))
        for name,ids in ROWS.items():
            rec[name]={}
            for var,p in pred.items():
                y=np.take(observations[var][i],ids,axis=-2)
                rec[name][var]=stats(y,np.take(p,ids,axis=-2))
        out.append(rec)
    return out,all_paths


def different_runs(paths,observations):
    # Compare using a response of the same model but to another draw of
    # the fast input. Normalize each comparison by its own target energy.
    table=[]
    for i,r in enumerate(paths):
        examples=[]
        for j in range(len(paths)):
            if j==i:
                continue
            row={}
            for name in ("rate","bold"):
                pred=r[name][:,:68,:]
                target=observations[name][j][:,:68,:]
                row[name]=stats(target,pred)
            examples.append(row)
        table.append(examples)
    return table


def main():
    for name,value in json.loads((HERE/"manifest.json").read_text()).items():
        assert Path(name).name==name and hashlib.sha256((HERE/name).read_bytes()).hexdigest()==value
    with np.load(HERE/"parameters.npz",allow_pickle=False) as p,np.load(HERE/"forces.npz",allow_pickle=False) as d:
        params=dict(p)
        data=dict(d)
        estimates=forcing(params,data)
    original=json.loads((HERE/"projection.json").read_text())
    assert len(original["starts"])==8
    with np.load(HERE/"observations.npz",allow_pickle=False) as x:
        observations=dict(x)
        sites=summarize(estimates,observations,original)
    recorded=json.loads((HERE/"sites.json").read_text())
    match(sites,recorded["by_start"])
    for name,ids in ROWS.items():
        frac=observations["rate_negative"][:,:,ids].mean(axis=(1,2))
        match(frac.tolist(),recorded["negative_rate_fraction"][name])
        print(name,"fraction of negative rate samples",min(frac),max(frac))
    with np.load(HERE/"triple.npz",allow_pickle=False) as triple:
        inputs=dict(triple)
    details,_=fast_numbers(params,data,observations,inputs)
    averaged,signals=mean_response(params,data,observations,inputs)
    report=json.loads((HERE/"fast.json").read_text())
    match(averaged,report["mean_response"])
    match(different_runs(signals,observations),report["other_draws"])
    match(details,json.loads((HERE/"fast.json").read_text())["by_start"])
    for var in ("rate","bold"):
        rows=[y["areas"]["cortical"][var] for y in original["starts"]]
        for case in NAMES:
            errors=[row[case]["alone"] for row in rows]
            print("Cortical",var,case,"alone, relative squared error",min(errors),max(errors))
        for site in SITES:
            projections=[y["cortical"][var][site]["cubic"]["projection"] for y in sites]
            print(site,"cubic term, signed projection",min(projections),max(projections))
        fast_errors=[y["cortical"][var]["alone"] for y in details]
        print("Thalamic fast cubic terms, cortical",var,"relative squared error",min(fast_errors),max(fast_errors))
        new_errors=[y["cortical"][var]["alone"] for y in averaged]
        print("With feedback, cortical",var,"relative squared error",min(new_errors),max(new_errors))
        other=[q[var]["alone"] for rows in report["other_draws"] for q in rows]
        assert len(other)==56
        print("Different input, cortical",var,"relative squared error",min(other),max(other))
    print("All 8 x 2 x 3 sets of measurements agree.")


if __name__=="__main__":
    main()
