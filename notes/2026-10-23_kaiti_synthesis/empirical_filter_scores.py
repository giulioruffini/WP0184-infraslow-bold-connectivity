"""Saved-data check: empirical FC fit is distinct from SC alignment and native-model FC."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'manuscript/code/ping'))
import network82_calib as cal
import r1_fc_score_saved as fs
z=cal.load_target();ix=np.triu_indices(82,1)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
out=dict(target=cal.TARGET,target_sha256=sha(cal.TARGET),convention='Saved primary BOLD band; per-record rectify/cap/Fisher transform, then average two realizations within each window, then average window scores. Existing fitting target, not held-out validation.',ensembles={},records={})
for branch,folder,prefix,ids in [('plus','2026-10-22_klaus_comp','s3b_q2c',(1401,1402)),('minus','2026-10-22_klaus_noisyf','s3b_q2m',(4101,4102))]:
 base=ROOT/'notes'/folder
 for arm in ('native','hpass','lpass'):
  zz={0:[],1:[]}
  for r in ids:
   cid=f'{prefix}{arm}_a1_b-1.5_ell0.45_ic{r}_dt0.25ms' if branch=='plus' else f'{prefix}{arm}_a1_b0.5_ell0.6_c100_seed{r}_dt0.25ms'
   p=base/'records'/f'{cid}.npz';res=json.loads((base/'results'/f'{cid}.json').read_text());assert sha(p)==res['npz_sha256'];a=np.load(p);rows=[]
   for w in range(2):
    A=a['coef'][2,w,0];K=A.real@A.real.T+A.imag@A.imag.T;F=fs.fc_of(K);s,t=fs.score_edges(F[ix],z);assert s is not None
    zz[w].append(t);s.update(flags=int(a['flag'][2,w,0].sum()),power_median=float(np.median(a['power'][2,w,0])));rows.append(s)
   out['records'][cid]=dict(sha256=sha(p),windows=rows)
  out['ensembles'][branch+'_'+arm]=fs.ensemble(zz,z)
(OUT/'empirical_filter_scores.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in out['ensembles'].items():print(k,v['mean_z_pearson'],v['mean_z_rmse'])
