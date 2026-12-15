"""Verify every continuous score in the four fixed-parameter comparisons using NumPy."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
LIMIT={6:2.570581835636314,8:2.3646242515927844}  # 97.5th percentile of t with n - 1 df
if not __debug__:
    raise RuntimeError('Assertions are required.')


def join(a):
    assert a.shape==(2,)
    return [float(a[0]),float(a[1]),float(a.mean())]


def corr(x,y):
    a=x-x.mean(-1,keepdims=True)
    b=y-y.mean(-1,keepdims=True)
    return (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))


def combine(fc,w):
    n=len(fc)
    assert n in LIMIT and fc.shape==(n,2,2,3321)
    x=w*fc[:,0]+(1.-w)*fc[:,1]
    return np.stack([a.mean(0) for a in [x]+[np.delete(x,k,0) for k in range(n)]])


def ccc(x,y):
    cov=((x-x.mean(-1,keepdims=True))*(y-y.mean(-1,keepdims=True))).mean(-1)
    return 2*cov/(x.var(-1)+y.var(-1)+(x.mean(-1)-y.mean(-1))**2)


def omit_se(values):
    return float(np.sqrt(len(values)-1)*np.std(values))


def ratio(a,b):
    # Median across cortical parcels for each window, then mean across windows.
    per_path=lambda z:np.median(z[:,:,:68],axis=-1).mean(-1)
    x=np.log(per_path(a)/per_path(b))
    m=x.mean()
    c=LIMIT[len(x)]*x.std(ddof=1)/np.sqrt(len(x))
    return np.exp([m,m-c,m+c])


def compute(v,f,y,w,sc):
    x=combine(v['fc'],w)
    ref=combine(f['fc'],w)
    avg=x[0]
    pair=ccc(x,y)
    j=pair.mean(1)
    change=j-ccc(ref,y).mean(1)
    i,k=np.triu_indices(82,1)
    cross=(i<34)&(k>=34)&(k<68)
    same=cross&(k-i==34)
    different=cross&~same
    assert (same.sum(),different.sum())==(34,1122)
    vectors={'Pearson':join(corr(avg,y)), 'MSE':join(((avg-y)**2).mean(-1)),
             'concordance':join(pair[0]),'r_sc':corr(avg,sc[i,k]),'mean':avg.mean(1),
             'sd':avg.std(1),'matching':avg[:,same].mean(1),'other':avg[:,different].mean(1),
             'r_with_ping':corr(avg,ref[0])}
    out=dict(J_se=omit_se(j[1:]),delta_J=change[0],delta_se=omit_se(change[1:]),
             cortical_BOLD_SD_pct=100*np.median(np.sqrt(v['bold'][:,:,:68]),-1).mean(),
             rate_negative_fraction=v['negative'].mean())
    for col,vals in vectors.items():
        for label,value in zip(('without_GSR','with_GSR','mean'),vals):
            out[col+'_'+label]=float(value)
    for name in ('rate','bold'):
        values=ratio(v[name],f[name])
        for label,val in zip(('mean','lower','upper'),values):
            out[name+'_ratio_'+label]=val
    return out


def verify(folder):
    load=lambda f:json.loads((folder/f).read_text(encoding='utf-8'))
    for k,h in load('manifest.json').items():
        assert Path(k).name==k and hashlib.sha256((folder/k).read_bytes()).hexdigest()==h
    info=load('experiments.json')
    with np.load(folder/'reference.npz',allow_pickle=False) as z:
        ref={k:z[k] for k in z.files}
    if 'cohort' in info['short']:
        sizes=info['counts']
        assert sizes==dict(development=30,evaluation=20)
        n=sum(sizes.values())
        expected=sum(v*ref[k] for k,v in sizes.items())/n
        weight=sum(v*info['short'][k] for k,v in sizes.items())/n
        np.testing.assert_allclose(ref['cohort'],expected,rtol=0.,atol=1.e-14)
        assert abs(weight-info['short']['cohort'])<1.e-14 and weight==46/50
    summaries=[]
    for group in info['groups']:
        rows=list(csv.DictReader((folder/f'scores_{group}.csv').read_text(encoding='utf-8').splitlines()))
        with np.load(folder/f'{group}.npz',allow_pickle=False) as z:
            fields=('fc','rate','bold','negative','keys')
            dataset=lambda r,a:{key:z[f'{r}_{a}_{key}'] for key in fields}
            found=set()
            numbers=0
            for row in rows:
                reg,arm,role=(row[k] for k in ('regime','arm','participants'))
                assert (reg,arm,role) not in found
                found.add((reg,arm,role))
                n=int(row['n'])
                v=dataset(reg,arm)
                f=dataset(reg,'ping_fitted')
                assert len(set(v['keys']))==n and np.array_equal(v['keys'],f['keys'])
                assert v['rate'].shape==v['bold'].shape==(n,2,82)
                assert np.isfinite(v['fc']).all()
                if group=='models':
                    np.testing.assert_allclose(f['fc'],ref[reg],rtol=0.,atol=2e-10)
                table=compute(v,f,ref[role],info['short'][role],ref['sc'])
                if role=='cohort' and group=='sources' and arm in ('ping_fitted','ping_shared'):
                    values=[table['concordance_'+s] for s in ('without_GSR','with_GSR','mean')]
                    print(reg,arm,'50 participants, without GSR, with GSR, average',*(f'{x:.6f}' for x in values))
                assert set(table)==set(row)-{'regime','arm','participants','n'}
                for k,estimate in table.items():
                    expected=float(row[k])
                    assert np.isfinite([estimate,expected]).all()
                    tol=2.e-10 if '_ratio_' not in k else 2.e-10*abs(expected)
                    if abs(estimate-expected)>tol:
                        raise ValueError(f"{group} {reg} {arm} {role} {k} {estimate} != {expected}")
                numbers+=len(table)
            assert all((reg,arm,role) in found for reg,arm,_ in found for role in info['short'])
            assert len(found)*len(fields)==len(info['short'])*len(z.files)
            summaries.append((group,len(found),numbers))
    print('Participant sets checked',list(info['short']))
    for group,n,m in summaries:
        print(f'{group:10s} {n:3} rows, {m:5} numbers')
    return summaries


if __name__=='__main__':
    verify(HERE)
