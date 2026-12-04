"""Independent saved-coefficient audit of f39e173; no trajectories."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import subprocess
import sys
import numpy as np
from scipy import signal, integrate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'manuscript/code/ping'))
import r1_noise_spectrum_report as report
import r1_noise_spectrum as ns
import network82_calib as cal


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    folder = ROOT / 'notes/2026-10-23_klaus_noisespectrum'
    load = lambda p: json.loads(Path(p).read_text())
    saved = load(folder / 'spectrum_report.json')
    pinned = load(folder / 'spectrum_report_pinned_f39e173.json')
    for key in ['records', 'vs_native', 'between_seeds', 'arms', 'input', 'approximate_diagnostics']:
        assert saved[key] == pinned[key], key
    rows = load(folder / 'ledger.json')['rows']
    opened = [r for r in rows if r['kind'] == 'block_open']
    done = [r for r in rows if r['kind'] == 'job_done']
    closed = [r for r in rows if r['kind'] == 'block_done']
    assert len(opened) == len(closed) == 1 and len(done) == 4
    assert not closed[0]['stopped'] and closed[0]['t1'] < opened[0]['t_end']
    assert not any(r['kind'] in ('job_failed', 'job_skipped') for r in rows)
    src, natives, admission = report.admit_production(str(folder))
    assert admission == saved['admission']
    oldpins = load(Path(__file__).with_name('noise_spectrum_repair_audit.json'))['release_pins']
    changed = {p: sha(ROOT/p) for p, h in oldpins.items() if sha(ROOT/p) != h}
    report_path = 'manuscript/code/ping/r1_noise_spectrum_report.py'
    assert set(changed) == {report_path}, changed
    old = subprocess.check_output(['git', 'show', 'f39e173:' + report_path], cwd=ROOT, text=True)
    now = (ROOT/report_path).read_text()
    corrected = old.replace('the two seeds assess reproducibility and are not a sample.',
                           'the two seeds are a small reproducibility sample and do not support a population-level estimate.')
    numerical_source_unchanged = corrected == now
    assert numerical_source_unchanged
    ix = np.triu_indices(82, 1)
    W = np.asarray(ns.s3.setup()['net']['W'], float)
    sc = W[ix]
    target = np.loadtxt(cal.TARGET, delimiter=',')[ix]
    assert sha(cal.TARGET) == saved['inputs']['empirical_target_sha256'] == cal.TARGET_SHA
    assert ns.s3.sha_arr(W) == saved['inputs']['sc_W_sha']
    corr = lambda a,b: float(np.corrcoef(a,b)[0,1])
    rmse = lambda a,b: float(np.sqrt(np.mean((a-b)**2)))
    transform = lambda e: np.arctanh(np.clip(e, 0, 1-cal.CAP_EPS))
    edges, powers, checks, errors, input_checks = {}, {}, [], [], []

    def check(a,b):
        assert np.isfinite(a) and np.isfinite(b)
        errors.append(abs(a-b))
        assert abs(a-b) < 3e-12, (a,b)

    allsrc = dict(src) | {('native', sd): v for sd,v in natives.items()}
    for (arm, seed), (arc, h) in allsrc.items():
        path=ROOT/arc
        assert sha(path)==h
        with np.load(path) as z:
            cf=z['coef'][:,:,0]; comp=z['bold_component_coef']; power=z['power'][:,:,0]
            flag=z['flag'][:,:,0]; scale=z['scale'][:,:,0]
            assert np.all(np.isfinite(cf)) and np.all(np.isfinite(comp)) and not np.any(flag)
            clos=float(np.linalg.norm(comp.sum(0)-cf[2])/np.linalg.norm(cf[2]))
            assert clos < 1e-9
            scale0=(4/3)*1e-12
            assert np.max(abs(scale0*np.sum(abs(cf)**2,-1)/power-1)) < 1e-12
            for oi,obs in enumerate(['rate','drive','BOLD','BOLD_local_incoming']):
                A=cf[oi] if oi<3 else comp[0]+comp[1]
                for w in range(2):
                    K=(A[w]@A[w].conj().T).real; d=K.diagonal()
                    assert np.all(d>0)
                    key=(arm,seed,obs,w+1)
                    edges[key]=(K/np.sqrt(d[:,None]*d[None,:]))[ix]
                    powers[key]=scale0*np.sum(abs(A[w])**2,-1)
            if arm != 'native':
                side=load(path.with_suffix('.json')); c=side['meta']['case']
                res=load(folder/'results'/f"{c['id']}.json")
                job=next(r for r in done if r['job']==c['id'])
                ok, _, pr=ns.verify_record(c,res,str(folder),job['exit_code'],None)
                assert ok and not pr and job['rss_monitor_max_gb']<45
                assert z['input_witness_equal'].sum()==82 and z['input_witness_maxabs'].max()==0
                assert res['latent']['pass_'] and res['retention']['retired']
                assert int(z['physical_ok'].sum())==82 and int(z['nnegdeliv_total'].sum())==0
                checks.append({'id':c['id'],'archive':arc,'sha256':h,'closure':clos,
                    'flags':int(flag.sum()),'rss_gb':job['rss_monitor_max_gb'],
                    'input_witness_exact':True,'latent_identity':True})
                sos=np.asarray(c['noise_filter']['sos']); f=np.linspace(.01,.1,100001)
                gain2=abs(signal.sosfreqz(sos,worN=f,fs=4000)[1])**2
                fraction=float(integrate.trapezoid(gain2,f)/2000)
                white_fraction=.09/2000; white_var=side['meta']['input_spectra']['white_var']
                for w in range(2):
                    measured=float(np.median(z['input_bandpow'][w,1]))
                    primary=float(np.median(z['input_iso_power'][w]))
                    input_checks.append({'arm':arm,'seed':seed,'window':w+1,
                        'expected_fraction_total_white_variance':fraction,
                        'expected_ratio_white_ISO_band':fraction/white_fraction,
                        'measured_band_power':measured,'expected_band_power':white_var*fraction,
                        'measured_over_expected':measured/(white_var*fraction),
                        'primary_inclusive_bin_ratio_white_band':primary/(white_var*white_fraction)})
    for r in saved['vs_native']:
        a=(r['arm'],r['seed'],r['observable'],r['window']); n=('native',)+a[1:]
        E,N=edges[a],edges[n]; ratio=powers[a]/powers[n]
        for val,key in [(corr(E,N),'r_native'),(rmse(E,N),'rmse_native'),(np.median(ratio),'power_ratio_median'),
                        (E.mean(),'mean_fc'),(N.mean(),'mean_fc_native'),(corr(E,sc),'r_sc'),
                        (corr(N,sc),'r_sc_native'),(corr(transform(E),target),'empirical_z_r'),
                        (rmse(transform(E),target),'empirical_z_rmse'),(corr(transform(N),target),'empirical_z_r_native')]:
            check(float(val),r[key])
        for v,e in zip(np.percentile(ratio,[25,75]),r['power_ratio_iqr']): check(v,e)
    for r in saved['between_seeds']:
        E=[edges[r['arm'],s,r['observable'],r['window']] for s in [r['seed_a'],r['seed_b']]]
        N=[edges['native',s,r['observable'],r['window']] for s in [r['seed_a'],r['seed_b']]]
        check(corr(*E),r['r']); check(corr(*N),r['r_native'])
    for r in saved['arms']:
        E=np.array([edges[r['arm'],sd,r['observable'],r['window']] for sd in [4201,4202]])
        N=np.array([edges['native',sd,r['observable'],r['window']] for sd in [4201,4202]])
        for val,key in [(corr(E.mean(0),sc),'mean_fc_r_sc'),(corr(E.mean(0),N.mean(0)),'mean_fc_r_native_mean'),
                        (corr(transform(E).mean(0),target),'empirical_z_r'),
                        (rmse(transform(E).mean(0),target),'empirical_z_rmse'),
                        (corr(N.mean(0),sc),'native_mean_fc_r_sc'),
                        (corr(transform(N).mean(0),target),'native_empirical_z_r')]: check(val,r[key])
    out={'timestamp':datetime.now().astimezone().isoformat(),'release':'f39e173','accepted':True,
        'admission':admission,'archives':checks,'numeric_comparisons':len(errors),'max_absolute_difference':max(errors),
        'release_pins':len(oldpins),'changed_after_close':changed,'report_change_is_wording_only':numerical_source_unchanged,
        'pinned_and_corrected_tables_identical':True,'input_filter_independent_quadrature':input_checks,
        'input_interpretation_correction':'Production HP ISO-band power is 0.928-0.984 of the analytic expected power, not 2e11 above it. The filter-predicted white-band ratio is 1.2345659e-9. No demonstrated leakage dominance or upper bound follows.',
        'wall_s':closed[0]['wall_s'],'ledger_sha256':sha(folder/'ledger.json'),
        'report_sha256':sha(folder/'spectrum_report.json'),'new_trajectories':0,
        'scope':'Primary intervention outcomes accepted. Approximate linear and leakage diagnostics remain outside attribution and resolution decisions.'}
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['accepted','numeric_comparisons','max_absolute_difference','input_interpretation_correction','wall_s']},indent=2))


if __name__=='__main__':
    main()
