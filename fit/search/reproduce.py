"""Reproduce the selection from aggregate development moments and full paired FC.
Run with Python 3.10+ and NumPy. No access to BOLD files, PyTorch or network required.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REGIMES = ('cycle', 'damped')
ROLES = ('development', 'evaluation')
FIELDS = ('I', 'G', 'beta', 'sigma', 'background')
GROUPS = ('no_gsr', 'gsr')
LIMITS = dict(cycle=[(356,383),(280,690),(-10,3),(3,32),(.08,4)],
              damped=[(322,346),(220,665),(-2,9),(4,100),(.08,4)])
SOURCES = ('training', 'Added range', 'Round 1', 'Round 2', 'coarse', 'fine')
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(observed, expected, tolerance=2e-10):
    np.testing.assert_allclose(observed, expected, rtol=0., atol=tolerance, equal_nan=False)


def evaluate(x,y):
    # Both vectors are ordered according to the same 3,321 unordered pairs.
    assert x.shape == y.shape == (2,3321)
    cov = ((x-x.mean(1,keepdims=True))*(y-y.mean(1,keepdims=True))).mean(1)
    scale = x.var(1)+y.var(1)+(x.mean(1)-y.mean(1))**2
    pearson = cov/(x.std(1)*y.std(1))
    concordance = 2*cov/scale
    mse = ((x-y)**2).mean(1)
    near(concordance, 1.-mse/scale)
    return dict(concordance=concordance, Pearson=pearson, MSE=mse)


def combine(paths, weight):
    assert paths.shape == (6,2,2,3321) and np.isfinite(paths).all()
    assert abs(paths).max() < 1.00000000001
    return weight*paths[:,0]+(1-weight)*paths[:,1]


def score(x, y):
    means = x.mean(axis=0)
    estimates = evaluate(means, y)
    omit = [evaluate(np.delete(x,k,0).mean(0), y)['concordance'].mean() for k in range(6)]
    return estimates, np.asarray(omit)


def key(point):
    return tuple(round(point[k],10) for k in FIELDS)


def neighborhood(point, config, n):
    reg = point['regime']
    candidates = {key(point)}
    for d, (k, (lo, hi)) in enumerate(zip(FIELDS, LIMITS[reg])):
        x = point[k]
        if k == 'background' and x == 0:
            trials = [.16 if n == 16 else .08]
        else:
            assert lo <= x <= hi
            lo1,hi1,x1 = (lo,hi,x) if d < 3 else map(math.log, (lo,hi,x))
            step = (hi1-lo1)/n
            trials = [min(hi1,max(lo1,x1+s*step)) for s in (-1,1)]
            if d >= 3:
                trials = [min(hi,max(lo,math.exp(t))) for t in trials]
            if k == 'background':
                trials.append(0.)
        for t in trials:
            p = dict(point)
            p[k] = t
            delta = p['I']-config['onset']+p['beta']*np.array(config['map_extremes'])
            if (reg == 'cycle' and min(delta)>0) or (reg == 'damped' and max(delta)<0):
                candidates.add(key(p))
    return candidates


def search(directory, reg, y, config):
    # Recompute each GPU score using the raw first and second moments of the
    # development averages. No participant in the evaluation group enters here.
    ledger = read(directory/f'{reg}_search.json')
    first = ledger['first_comparison']
    assert set(first)=={'training','EMU','GP'}
    allowed = [r for r in first.values() if r['passed']==6]
    assert max(allowed, key=lambda a:a['J'])['id']==ledger['initial']['id']
    observed = {}
    tested = set()
    centers = []
    top = {}
    used_keys = set()
    for source,count in zip(SOURCES,(512,96,32,32,None,None)):
        stage = ledger[source]
        actual = {key(r['point']) for r in stage}
        if count:
            assert len(stage) == count
        else:
            n = 16 if source == 'coarse' else 32
            if n==16:
                centers = [ledger['initial'],max((top[k] for k in SOURCES[1:4]),key=lambda item:item[0])[1]]
            else:
                centers = [top['coarse'][1]]
            required = set().union(*(neighborhood(p,config,n) for p in centers))-tested
            assert actual == required and len(actual) == len(stage)
            tested.update(required)
        rows = []
        for r in stage:
            assert len(set(r['keys'])) == 6 and len(r['passed']) == 6
            if count:
                assert not used_keys.intersection(r['keys'])
                used_keys.update(r['keys'])
            else:
                assert r['keys']==ledger['coarse'][0]['keys'] and not used_keys.intersection(r['keys'])
            assert not set(config[reg]['keys']).intersection(r['keys'])
            assert r['point']['regime'] == reg and (r['eligible'] == all(r['passed']))
            if not r['eligible']:
                assert 'moments' not in r and not r['admitted']
                continue
            mean, second, product = np.asarray(r['moments'])
            denominator = second+(y*y).mean(1)-2*mean*y.mean(1)
            covariance = product-mean*y.mean(1)
            assert np.all(second>=mean**2) and min(denominator)>0
            j = float((2*covariance/denominator).mean())
            near(j, r['J'])
            if r['admitted']:
                rows.append((j,r['point']))
        if not count:
            observed.update({p['id']:(j,p) for j,p in rows})
            best = max(observed.values(), key=lambda item:item[0])
        else:
            best = max(rows, key=lambda item:item[0])
        top[source] = best
        assert best[1]['id'] == ledger['winner'][source]
        print(f"  {source:13s}  {len(rows):3d}/{len(stage):3d} admitted   J {best[0]:.6f}  {best[1]['id']}")
    return top


def screen(levels,limits):
    hi,change = limits['high'], limits['change']
    assert levels.shape == (6,8,2)
    kept = levels[:,4:]
    low = kept.min(2)
    high = kept.max(2)
    early = levels[:,0].min(1) > np.median(kept,axis=(1,2))+change
    within = ((high>hi)&(high-low>change)).any(1)
    between = (low.max(1)>hi)&(low.max(1)-high.min(1)>change)
    allhigh = low.min(1)>hi
    alllow = high.max(1)<hi-change
    return max(early.sum(),within.sum(),between.sum(),min(allhigh.sum(),alllow.sum())) < 2


def structure(x, w):
    i,j = np.triu_indices(82,1)
    assert w.shape == (82,82) and (w[i,j]>0).all()
    near(w, w.T)
    hom = (i<34)&(i+34==j)
    other = (i<34)&(j>=34)&(j<68)&~hom
    assert (hom.sum(),other.sum()) == (34,1122)
    return np.array([[a.mean(),a.std(),np.corrcoef(a,w[i,j])[0,1],a[hom].mean(),
                      a[other].mean(),a[hom].mean()-a[other].mean()] for a in x])


def finalists(data, config, reg, role, winner=None):
    info = config[reg]
    y = data[role]
    weight = config['short'][role]
    results = {}
    for name,item in info['choices'].items():
        code = item['point']['id']
        assert item['keys'] == info['keys']
        if not all(item['passed']):
            assert not item['admitted'] and code not in data.files
            continue
        admission = screen(data[code+'_levels'],config['thresholds'])
        assert admission == item['admitted']
        x = combine(data[code],weight)
        values, omit = score(x,y)
        report = item[role]
        for metric, pair in values.items():
            near([*pair,pair.mean()], report[metric])
        se = math.sqrt(5)*omit.std()
        near(se, report['SE'])
        results[name] = (float(values['concordance'].mean()),omit,x)
        if admission:
            print(f"  {name:13s}  J {results[name][0]:.6f}   SE {se:.6f}  {code}")
    if role=='development':
        winner = max((k for k in results if info['choices'][k]['admitted']), key=lambda k:results[k][0])
        assert winner == info['winner']
    else:
        assert winner == info['winner']
    for name,(j,omit,_) in results.items():
        ref = info['choices'][name][role]['vs_winner']
        near(j-results[winner][0],ref['point'])
        near(math.sqrt(5)*(omit-results[winner][1]).std(),ref['paired_SE'])
    if role=='evaluation':
        near(structure(results[winner][2].mean(0),data['sc']),info['network'])
    print(f"  Fixed setting: {winner}.")
    return winner


def check_groups(directory, config):
    with (directory/'fit_split.csv').open(encoding='utf-8', newline='') as f:
        rows=[(d['participant'],int(d['retained_frames']),d['role']) for d in csv.DictReader(f)]
    assert len(rows)==len(set(v[0] for v in rows))==50
    for role, expected in zip(ROLES,(30,20)):
        frames=[k for _,k,label in rows if label==role]
        assert len(frames)==expected and set(frames)=={695,795}
        assert frames.count(695)/expected==config['short'][role]
    return rows


def verify(directory=HERE):
    manifest = read(directory/'manifest.json')
    for item,signature in manifest.items():
        assert Path(item).name == item and digest(directory/item)==signature, item
    config=read(directory/'settings.json')
    check_groups(directory,config)
    with np.load(directory/'connectivity.npz',allow_pickle=False) as data:
        assert len(set(data['labels']))==82
        chosen={}
        for reg in REGIMES:
            print(reg,'search')
            top=search(directory, reg, data['development'],config)
            table=config[reg]['choices']
            initial=read(directory/f'{reg}_search.json')['first_comparison']
            for name,prev in initial.items():
                assert (name in table)==(prev['passed']==6)
                if name in table:
                    assert prev['id']==table[name]['point']['id']
            for name in SOURCES[:4]:
                assert key(table[name]['point'])==key(top[name][1])
            assert any(key(v['point'])==key(top['fine'][1]) for v in table.values())
            print(reg,'CPU comparison, development')
            chosen[reg]=finalists(data,config,reg,'development')
        near(structure(data['evaluation'],data['sc']),config['people'])
        for reg in REGIMES:
            print(reg,'CPU comparison, evaluation')
            finalists(data,config,reg,'evaluation',chosen[reg])
    print("Both development decisions, paired errors and evaluation scores reproduced.")


if __name__ == '__main__':
    verify()
