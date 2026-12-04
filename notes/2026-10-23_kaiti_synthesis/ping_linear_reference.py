"""Saved linear PING- reference at the current operating point; no trajectories.

Equilibrium linear response need not equal the nonlinear model's limiting FC
at the production noise amplitude. Its stationary spectrum also differs from
the finite Hann estimator used on numerical trajectories.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'manuscript/code/ping'))
import r1_stage3 as s3
import network82_calib as cal

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def edges(C):
    C = C.real
    assert np.all(np.isfinite(C)) and np.all(np.diag(C) > 0)
    d = np.sqrt(np.diag(C))
    return (C / np.outer(d, d))[np.triu_indices(82, 1)]

def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])

def main():
    atlas = ROOT / 'notes/2026-10-17_klaus_R1/stage2/atlas/s2_mu-4_a1_b0.5_ell0.6.npz'
    meta = json.loads(atlas.with_suffix('.json').read_text())
    assert sha(atlas) == meta['npz_sha256']
    case_path = ROOT / 'notes/2026-10-22_klaus_noisyf/cases/s3b_q2mnative_a1_b0.5_ell0.6_c100_seed4101_dt0.25ms.json'
    case = json.loads(case_path.read_text())
    setting = ROOT / 'notes/2026-10-17_klaus_R1/stage2/records/s2_mu-4_a1_b0.5_ell0.6.npz'
    assert sha(setting) == case['setting_npz_sha256']
    assert meta['identity']['G'] == case['G']
    sources = {str(p.relative_to(ROOT)): sha(p) for p in (atlas, atlas.with_suffix('.json'), setting, case_path)}
    ix = np.triu_indices(82, 1)
    W = np.asarray(s3.setup()['net']['W'])
    target = cal.load_target()
    with np.load(atlas) as a:
        E = edges(a['iso_I_bold_64'])
    z, _ = cal.target_transform(E)
    scores = dict(r_sc=corr(E, W[ix]), empirical_z_r=corr(z, target),
                  empirical_z_rmse=float(np.sqrt(np.mean((z-target)**2))), offdiag_mean=float(E.mean()))
    comparisons = []
    for group, folder, prefix, ids in (
        ('plus', '2026-10-22_klaus_natc', 's3b_q2nnative', (1401,1402)),
        ('minus_new', '2026-10-23_klaus_noiseens', 's3b_q2enative', (4201,4202,4203,4204)),
    ):
        EC, CC = [[],[]], [[],[]]
        for seed in ids:
            suffix = (f'_a1_b-1.5_ell0.45_ic{seed}_dt0.25ms' if group=='plus'
                      else f'_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms')
            cid = prefix+suffix
            base = ROOT/'notes'/folder
            path = base/'records'/(cid+'.npz')
            result = json.loads((base/'results'/(cid+'.json')).read_text())
            assert sha(path) == result['npz_sha256']
            sources[str(path.relative_to(ROOT))] = sha(path)
            with np.load(path) as a:
                assert not a['flag'][2,:,0].any()
                for w in range(2):
                    A = a['coef'][2,w,0]
                    C = (A@A.conj().T).real
                    EC[w].append(edges(C)); CC[w].append(C)
        for w in range(2):
            comparisons.append(dict(group=group,n=len(ids),window=w+1,
                mean_fc_r_linear=corr(np.mean(EC[w],0),E),
                covariance_mean_fc_r_linear=corr(edges(np.mean(CC[w],0)),E)))
    out = dict(scope=__doc__,new_trajectories=0,linear_reference=scores,comparisons=comparisons,
               sources=sources,target_sha256=sha(cal.TARGET),sc_W_sha256=s3.sha_arr(W),
               caveats=['A scalar noise amplitude leaves linear FC unchanged but can change the nonlinear response.',
                        'The empirical target was not held out from operating-point selection.'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(linear_reference=scores,comparisons=comparisons),indent=2))

if __name__ == '__main__':
    main()
