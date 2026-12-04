"""Direct saved-data PING+ / PING- comparison; no trajectories or refitting.

Signed primary-band FC on all 3,321 edges. Mean-FC comparisons average
per-record FC, never covariance. Windows are reported separately.
"""
from pathlib import Path
import hashlib
import itertools
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'manuscript/code/ping'))
import network82_calib as cal
import r1_stage3 as s3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def compare(a, b):
    return dict(r=corr(a, b), rmse=float(np.sqrt(np.mean((a-b)**2))))


def main():
    ix = np.triu_indices(82, 1)
    W = np.asarray(s3.setup()['net']['W'])
    sc = W[ix]
    target = cal.load_target()
    edges, sources, rows = {}, {}, []
    for group, folder, prefix, ids in (
        ('plus', '2026-10-22_klaus_natc', 's3b_q2nnative', (1401, 1402)),
        ('minus_original', '2026-10-22_klaus_noisyf', 's3b_q2mnative', (4101, 4102)),
        ('minus_new', '2026-10-23_klaus_noiseens', 's3b_q2enative', (4201, 4202, 4203, 4204)),
    ):
        base = ROOT / 'notes' / folder
        for realization in ids:
            suffix = (f'_a1_b-1.5_ell0.45_ic{realization}_dt0.25ms'
                      if group == 'plus' else f'_a1_b0.5_ell0.6_c100_seed{realization}_dt0.25ms')
            cid = prefix + suffix
            path = base / 'records' / (cid + '.npz')
            result = json.loads((base / 'results' / (cid + '.json')).read_text())
            digest = sha(path)
            assert digest == result['npz_sha256'], cid
            with np.load(path) as archive:
                coef = archive['coef'][:, :, 0]
                comp = archive['bold_component_coef']
                flags = archive['flag'][:, :, 0]
                assert not flags.any(), cid
                closure = float(np.linalg.norm(comp.sum(0)-coef[2]) / np.linalg.norm(coef[2]))
                assert closure < 1e-9, (cid, closure)
                sources[str(path.relative_to(ROOT))] = dict(sha256=digest, component_closure=closure)
                # N native is a replay of comp native. Verify the primary coefficients.
                if group == 'plus':
                    original = ROOT / 'notes/2026-10-22_klaus_comp/records' / (cid.replace('q2n', 'q2c') + '.npz')
                    with np.load(original) as old:
                        assert np.array_equal(old['coef'][:, :, 0], coef)
                    sources[str(original.relative_to(ROOT))] = dict(sha256=sha(original), primary_coef_bitwise_replay=True)
            observations = dict(rate=coef[0], drive=coef[1], BOLD=coef[2], BOLD_local_incoming=comp[0]+comp[1])
            for obs, A in observations.items():
                for w in range(2):
                    C = (A[w] @ A[w].conj().T).real
                    d = np.diag(C)
                    assert np.all(np.isfinite(C)) and np.all(d > 0)
                    e = (C / np.sqrt(d[:, None] * d[None, :]))[ix]
                    assert np.max(np.abs(e)) < 1+1e-10
                    key = (group, realization, obs, w+1)
                    edges[key] = e
                    z, _ = cal.target_transform(e)
                    rows.append(dict(group=group, realization=realization, observable=obs, window=w+1,
                                     r_sc=corr(e, sc), empirical_z_r=corr(z, target),
                                     mean=float(e.mean()), sd=float(e.std())))
    groups = dict(plus=[1401,1402], minus_original=[4101,4102], minus_new=[4201,4202,4203,4204])
    pairs, windows, ensembles, cross = [], [], [], []
    for obs in observations:
        for group, ids in groups.items():
            for i in ids:
                windows.append(dict(group=group, realization=i, observable=obs,
                    **compare(edges[group,i,obs,1], edges[group,i,obs,2])))
            for w in (1,2):
                for i,j in itertools.combinations(ids,2):
                    pairs.append(dict(group=group, a=i,b=j, observable=obs,window=w,
                                      **compare(edges[group,i,obs,w],edges[group,j,obs,w])))
                E = np.array([edges[group,i,obs,w] for i in ids])
                mean = E.mean(0)
                zs = np.array([cal.target_transform(e)[0] for e in E]).mean(0)
                ensembles.append(dict(group=group,n=len(ids),observable=obs,window=w,r_sc=corr(mean,sc),
                    empirical_z_r=corr(zs,target),empirical_z_rmse=float(np.sqrt(np.mean((zs-target)**2))),
                    mean=float(mean.mean()),sd=float(mean.std())))
        for w in (1,2):
            pmean = np.mean([edges['plus',i,obs,w] for i in groups['plus']],0)
            for minus in ('minus_original','minus_new'):
                ids=groups[minus]
                for p,m in itertools.product(groups['plus'],ids):
                    cross.append(dict(kind='individual',minus=minus,plus_id=p,minus_id=m,observable=obs,window=w,
                        **compare(edges['plus',p,obs,w],edges[minus,m,obs,w])))
                for subset in itertools.combinations(ids,2):
                    mmean=np.mean([edges[minus,m,obs,w] for m in subset],0)
                    cross.append(dict(kind='equal_two_record_means',minus=minus,minus_ids=subset,observable=obs,
                        window=w,plus_r_sc=corr(pmean,sc),minus_r_sc=corr(mmean,sc),**compare(pmean,mmean)))
                mmean=np.mean([edges[minus,m,obs,w] for m in ids],0)
                cross.append(dict(kind='all_record_means',minus=minus,n_plus=2,n_minus=len(ids),observable=obs,
                    window=w,plus_r_sc=corr(pmean,sc),minus_r_sc=corr(mmean,sc),**compare(pmean,mmean)))
    out=dict(convention=__doc__, new_trajectories=0, sources=sources,
             target_sha256=sha(cal.TARGET), sc_W_sha256=s3.sha_arr(W),
             individual=rows,within=pairs,window_repeatability=windows,ensembles=ensembles,cross=cross,
             caveats=['ICs and noise seeds are different kinds of realization.',
                      'Windows and pairings share records; ranges are descriptive, not confidence intervals.',
                      'Branches also differ in local operating point, receptor heterogeneity and coupling.',
                      'BOLD_local_incoming removes direct noise from the observation only; dynamics remain noisy.',
                      'Four-noise-seed versus two-IC means are an unequal-ensemble sensitivity.'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
    for key in ('ensembles','window_repeatability'):
        print(key, json.dumps([r for r in out[key] if r['observable']=='BOLD'],indent=2))
    print('cross_means',json.dumps([r for r in cross if r['kind']=='all_record_means' and r['observable'] in ('BOLD','BOLD_local_incoming')],indent=2))


if __name__ == '__main__':
    main()
