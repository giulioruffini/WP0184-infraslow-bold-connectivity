"""Reproduce the scores and uncertainty at the two selected settings.

With no arguments this script uses group means and stored simulated matrices.
The optional --cache path is a directory of 150 checksum-verified MICA-MICs files.
With it the script rebuilds FC for each person and repeats the paired bootstrap.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import sys

for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'MKL_NUM_THREADS'):
    os.environ[env] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
SPLIT = HERE / 'search' / 'fit_split.csv'
REGIMES = ('cycle', 'damped')
ARMS = ('fitted', 'shared')
GROUPS = ('development', 'evaluation', 'cohort')
EDGES = np.triu_indices(82, 1)


def check(a, b):
    np.testing.assert_allclose(a, b, atol=3e-10, rtol=0, equal_nan=False)


def metric(x, y):
    """Last axis lists edges. Next-to-last axis lists no GSR and GSR."""
    x0 = x - x.mean(-1, keepdims=True)
    y0 = y - y.mean(-1, keepdims=True)
    v, w = (x0*x0).mean(-1), (y0*y0).mean(-1)
    c = (x0*y0).mean(-1)
    scale = v + w + (x.mean(-1) - y.mean(-1))**2
    mse = ((x-y)**2).mean(-1)
    check(2*c / scale, 1 - mse / scale)

    def reports(a):
        return np.concatenate([a, a.mean(-1, keepdims=True)], axis=-1)

    return dict(concordance=reports(2*c / scale), Pearson=reports(c / np.sqrt(v*w)),
                MSE=reports(mse))


def network(x, sc):
    i, j = EDGES
    matching = (i < 34) & (j == i + 34)
    other = (i < 34) & (j >= 34) & (j < 68) & ~matching
    check([matching.sum(), other.sum()], [34, 1122])
    return np.array([[a.mean(), a.std(), np.corrcoef(a, sc[EDGES])[0, 1],
                      a[matching].mean(), a[other].mean(),
                      a[matching].mean()-a[other].mean()] for a in x])


def people(cache, split, weight):
    # This optional step uses only the public participant files.
    sys.path.insert(0, str(HERE / 'mics82'))
    import build
    with (build.HERE / 'subjects.csv').open() as stream:
        index = list(csv.DictReader(stream))
    with (build.HERE / 'regions.csv').open() as stream:
        order = [int(r['source_index_0']) for r in csv.DictReader(stream)]
    if not cache.is_dir():
        raise FileNotFoundError('Populate the cache with mics82/build.py before this step.')
    if len(list(cache.glob('*.txt'))) < 150:
        raise ValueError('The cache must contain all 150 files before this check.')
    result, structural = [], []
    for row, person in zip(index, split, strict=True):
        if row['participant'] != person['participant']:
            raise ValueError('Participant order differs from fit_split.csv.')
        matrices, _, length = build.participant(row, order, cache)
        check(length, int(person['retained_frames']))
        structural.append(matrices['sc_mean'])
        result.append([matrices[f][EDGES] for f in ('fc_isf_no_gsr','fc_isf_parcel_gsr')])
    check(np.mean(structural, axis=0), weight)
    return np.array(result)


def counts(rng, n, rows):
    return rng.multinomial(n, [1/n]*n, size=rows).astype(float)/n


def bootstrap(y, short, x, participant_weights, start_weights):
    # Inner products across edges give the moments for every resample.
    p, k = participant_weights, start_weights
    w = (p @ short)[:, None]
    m = np.concatenate((k*w, k*(1-w)), axis=1)
    a = x.transpose(1, 0, 2, 3).reshape(12, 2, -1)
    out = np.empty((len(p), 3))
    for q in (0, 1):
        pool = np.concatenate([a[:, q], y[:, q]])
        center = pool.mean(-1)
        pool = pool - center[:, None]
        g = pool @ pool.T / pool.shape[1]
        covariance = np.sum((m @ g[:12, 12:])*p, axis=1)
        vx = np.sum((m @ g[:12, :12])*m, axis=1)
        vy = np.sum((p @ g[12:, 12:])*p, axis=1)
        offset = m @ center[:12] - p @ center[12:]
        out[:, q] = 2*covariance / (vx + vy + offset**2)
    out[:, 2] = out[:, :2].mean(1)
    for i in np.linspace(0, len(p)-1, 5, dtype=int):
        true = np.tensordot(p[i], y, axes=1)
        sample = np.tensordot(k[i], w[i]*x[:, 0]+(1-w[i])*x[:, 1], axes=1)
        check(out[i], metric(sample, true)['concordance'])
    return out


def interval(sample, expected):
    for k, q in zip(('lower', 'median', 'upper'), (2.5, 50, 97.5)):
        check(np.percentile(sample, q, axis=0), expected[k])


def verify(cache=None):
    if not __debug__:
        raise RuntimeError('Run Python with assertions enabled.')
    with SPLIT.open() as stream:
        split = list(csv.DictReader(stream))
    role = np.array([r['role'] for r in split])
    short = np.array([int(r['retained_frames']) == 695 for r in split])
    metadata = json.loads((HERE / 'search' / 'settings.json').read_text())
    reference = json.loads((HERE / 'scores.json').read_text())
    with np.load(HERE / 'search' / 'connectivity.npz', allow_pickle=False) as data:
        weight = data['sc']
        targets = {g: data[g] for g in GROUPS[:-1]}
        model = {}
        for r in REGIMES:
            block = metadata[r]
            choice = block['choices'][block['winner']]['point']
            model[r, 'fitted'] = data[choice['id']]
            print(r, choice['id'], 'I, G, beta, thalamic noise, independent noise',
                  *(choice[k] for k in ('I', 'G', 'beta', 'sigma', 'background')))
    with np.load(HERE / 'paired.npz', allow_pickle=False) as data:
        for r in REGIMES:
            model[r, 'shared'] = data[r]
    n = np.array([(role == g).sum() for g in GROUPS[:-1]])
    check(n, [30, 20])
    targets['cohort'] = np.average(list(targets.values()), axis=0, weights=n)
    for i, f in enumerate(('fc_isf_no_gsr', 'fc_isf_parcel_gsr')):
        group = np.loadtxt(HERE / 'mics82' / (f+'.csv'), delimiter=',')
        check(targets['cohort'][i], group[EDGES])
    participants = people(cache, split, weight) if cache else None
    size = int(reference['draws'])
    rng = np.random.default_rng(reference['seed'])
    keys = {r: counts(rng, 6, size) for r in REGIMES}
    for group in GROUPS:
        ref = reference['groups'][group]
        mask = (role == group) if group != 'cohort' else np.ones(50, bool)
        check([mask.sum(), short[mask].sum()], [ref['n'], ref['short']])
        w = short[mask].mean()
        print('\n', group, int(mask.sum()), 'participants. Columns: no GSR, GSR, mean')
        y = targets[group]
        if cache:
            check(participants[mask].mean(0), y)
            draws = counts(rng, int(mask.sum()), size)
        estimates, samples = {}, {}
        if group == 'cohort':
            print('Table 3. Mean, SD, correlation with SC, homologues, other pairs, difference')
            print('Empirical FC\n', network(y, weight))
        for r in REGIMES:
            for a in ARMS:
                expected = ref['models'][r][a]
                raw = model[r, a]
                x = w*raw[:, 0] + (1-w)*raw[:, 1]
                fc = x.mean(axis=0)
                fit = metric(fc, y)
                for k, vals in fit.items():
                    check(vals, expected[k])
                omit = metric((x.sum(0)-x)/5, y)['concordance']
                check(np.sqrt(5)*omit.std(axis=0), expected['jackknife_se'])
                structure = network(fc, weight)
                fields = ('mean', 'sd', 'r_sc', 'matching', 'other', 'difference')
                check(structure, [[v[k] for k in fields] for v in expected['properties']])
                if group == 'cohort' and a == 'fitted':
                    print(r, 'simulated FC\n', structure)
                estimates[r, a] = fit['concordance']
                print(r, a, 'concordance', fit['concordance'],
                      'r', fit['Pearson'], 'MSE', fit['MSE'])
                if cache:
                    dist = bootstrap(participants[mask], short[mask], raw, draws, keys[r])
                    samples[r, a] = dist
                    interval(dist, expected['interval'])

        def comparisons(rows):
            cf, cs = rows['cycle','fitted'], rows['cycle','shared']
            df, ds = rows['damped','fitted'], rows['damped','shared']
            return dict(fitted_gap=cf-df, shared_gap=cs-ds,
                        cycle_off=cs-cf, damped_off=ds-df,
                        difference_of_changes=(cs-cf)-(ds-df))

        for k, point in comparisons(estimates).items():
            check(point, ref['contrasts'][k]['point'])
            if cache:
                draws_k = comparisons(samples)[k]
                interval(draws_k, ref['contrasts'][k])
                print(k, 'mean difference', round(float(point[-1]), 6),
                      '95% interval', np.percentile(draws_k[:, -1], [2.5, 97.5]))
    print('All group scores, network properties and paired differences verified.')
    if cache:
        print('Recomputed all participant matrices and all intervals using', size, 'draws.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, help='Local MICA-MICs cache from mics82/build.py.')
    np.set_printoptions(precision=6)
    verify(parser.parse_args().cache)
