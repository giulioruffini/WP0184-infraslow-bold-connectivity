"""Saved-data audit of the initial-state block 2a62bb2; no trajectories."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'manuscript/code/ping'))
import r1_ping_ic_report as report
import r1_stage3 as s3
import network82_calib as cal


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    load = lambda p: json.loads(Path(p).read_text())
    folder = ROOT / 'notes/2026-10-23_klaus_pingic'
    saved = load(folder / 'ic_report.json')
    man = load(folder / 'manifest.json')
    pins = load(Path(__file__).with_name('ping_ic_repair_audit.json'))['release_pins']
    assert all(sha(ROOT / p) == h for p, h in pins.items())
    assert all(sha(ROOT / p) == h for p, h in man['pins'].items())
    rows = load(folder / 'ledger.json')['rows']
    starts = [r for r in rows if r['kind'] == 'block_open']
    dones = [r for r in rows if r['kind'] == 'job_done']
    stops = [r for r in rows if r['kind'] == 'block_done']
    assert len(starts) == len(stops) == 1 and len(dones) == 4
    assert not stops[0]['stopped'] and stops[0]['t1'] < starts[0]['t_end']
    assert not any(r['kind'] in ('job_failed', 'job_skipped') for r in rows)
    assert all(r['exit_code'] == 0 and r['rss_monitor_max_gb'] < 45 for r in dones)
    src, natives, adm = report.admit_production(str(folder))
    assert adm == saved['admission'] and adm['admitted'] == 4
    ix = np.triu_indices(82, 1)
    W = np.asarray(s3.setup()['net']['W'], float)
    sc = W[ix]
    target = np.loadtxt(cal.TARGET, delimiter=',')[ix]
    assert sha(cal.TARGET) == cal.TARGET_SHA == saved['inputs']['empirical_target_sha256']
    assert s3.sha_arr(W) == saved['inputs']['sc_W_sha']
    E, P, data, archives, errors = {}, {}, {}, [], []
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    rms = lambda a: float(np.sqrt(np.mean(a * a)))
    trans = lambda a: np.arctanh(np.clip(a, 0, 1 - cal.CAP_EPS))

    def check(a, b):
        assert np.isfinite(a) and np.isfinite(b)
        errors.append(abs(a - b))
        assert np.isclose(a, b, rtol=1e-11, atol=2e-15), (a, b)

    allsrc = {(str(st), int(sd)): v for (st, sd), v in src.items()}
    allsrc.update({('native', int(sd)): v for sd, v in natives.items()})
    keep = ['final', 'x_init', 'x_init_minus_equilibrium', 'startup_rate_1s',
            'startup_rate_1s_equilibrium', 'onset_t', 'onset_rate_mean']
    for (st, sd), (arc, h) in allsrc.items():
        assert sha(ROOT / arc) == h
        with np.load(ROOT / arc) as z:
            cf = z['coef'][:, :, 0]
            comp = z['bold_component_coef']
            closure = float(np.linalg.norm(comp.sum(0) - cf[2]) / np.linalg.norm(cf[2]))
            assert closure < 1e-9 and not np.any(z['flag'][:, :, 0])
            assert int(z['physical_ok'].sum()) == 82 and int(z['nnegdeliv_total'].sum()) == 0
            scale = (4 / 3) * 1e-12
            assert np.max(abs(scale * np.sum(abs(cf)**2, -1) / z['power'][:, :, 0] - 1)) < 1e-12
            for oi, obs in enumerate(['rate', 'drive', 'BOLD', 'BOLD_local_incoming']):
                A = cf[oi] if oi < 3 else comp[0] + comp[1]
                for w in range(2):
                    K = (A[w] @ A[w].conj().T).real
                    d = K.diagonal()
                    assert np.all(d > 0)
                    E[st, sd, obs, w + 1] = (K / np.sqrt(d[:, None] * d[None, :]))[ix]
                    P[st, sd, obs, w + 1] = scale * np.sum(abs(A[w])**2, -1)
            data[st, sd] = {k: z[k] for k in keep if k in z.files}
            if st != 'native':
                side = load((ROOT / arc).with_suffix('.json'))
                c = side['meta']['case']
                assert s3.sha_arr(z['x_init']) == c['initial_state']['x_init_sha']
                archives.append(dict(state=st, path_seed=sd, archive=arc, sha256=h, closure=closure))
    for r in saved['vs_baseline']:
        a = (r['state'], r['path_seed'], r['observable'], r['window'])
        b = ('native',) + a[1:]
        e, n = E[a], E[b]
        ratio = P[a] / P[b]
        vals = [(corr(e, n), 'r_baseline'), (rms(e - n), 'rmse_baseline'),
                (np.median(ratio), 'power_ratio_median'), (e.mean(), 'mean_fc'),
                (n.mean(), 'mean_fc_baseline'), (corr(e, sc), 'r_sc'),
                (corr(n, sc), 'r_sc_baseline'), (corr(trans(e), target), 'empirical_z_r'),
                (rms(trans(e) - target), 'empirical_z_rmse'),
                (corr(trans(n), target), 'empirical_z_r_baseline')]
        for val, key in vals:
            check(float(val), r[key])
        for val, ref in zip(np.percentile(ratio, [25, 75]), r['power_ratio_iqr']):
            check(float(val), ref)
    for r in saved['dependence']:
        o, w = r['observable'], r['window']
        if r['kind'] == 'same state, two paths':
            check(corr(E[r['state'], 4201, o, w], E[r['state'], 4202, o, w]), r['r'])
            check(corr(E['native', 4201, o, w], E['native', 4202, o, w]), r['r_natives_two_paths'])
        else:
            sd = r['path_seed']
            check(corr(E['4203', sd, o, w], E['4204', sd, o, w]), r['r'])
            for st, ref in zip(['4203', '4204'], r['r_each_vs_baseline']):
                check(corr(E[st, sd, o, w], E['native', sd, o, w]), ref)
    for r in saved['records']:
        z, n = data[r['state'], r['path_seed']], data['native', r['path_seed']]
        eq = z['x_init'] - z['x_init_minus_equilibrium']
        check(rms(z['x_init_minus_equilibrium']), r['x_init_dev_rms'])
        check(rms(z['final'] - n['final']), r['final_state_rms_diff_from_baseline'])
        check(rms(z['final'] - n['final']) / rms(n['final'] - eq), r['final_diff_over_baseline_excursion'])
    for r in saved['startup']:
        z, n = data[r['state'], r['path_seed']], data['native', r['path_seed']]
        delta = np.median(abs(z['startup_rate_1s'] - z['startup_rate_1s_equilibrium']), axis=0)
        for sec, ref in r['rate_abs_diff_median_at_s'].items():
            check(float(delta[int(sec) - 1]), ref)
        for label, ref in r['onset_rate_mean_abs_diff_vs_baseline'].items():
            pos = np.flatnonzero(z['onset_t'] == int(label[:-1]))
            assert len(pos) == 1 and ref['selected_s'] == int(label[:-1])
            check(float(abs(z['onset_rate_mean'][pos[0]] - n['onset_rate_mean'][pos[0]])), ref['value'])
    inventory_path = ROOT / 'notes/2026-10-23_klaus_backup/incremental_2026-10-23_spectrum_ic_a2df022_inventory.json'
    inv = load(inventory_path)
    for row in inv['entries']:
        for base in [ROOT, Path(inv['increment'])]:
            path = base / row['path']
            assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], path
    assert len(inv['entries']) == inv['files'] == 99
    out = dict(timestamp=datetime.now().astimezone().isoformat(), release='2a62bb2', accepted=True,
               admission=adm, release_pins=len(pins), source_pins=len(man['pins']), archives=archives,
               numeric_comparisons=len(errors), max_absolute_difference=max(errors),
               wall_s=stops[0]['wall_s'], peak_rss_gb=max(r['rss_monitor_max_gb'] for r in dones),
               report_sha256=sha(folder / 'ic_report.json'), ledger_sha256=sha(folder / 'ledger.json'),
               backup=dict(files=99, bytes=inv['bytes'], source_and_destination_verified=True,
                           inventory_sha256=sha(inventory_path), cloud_sync_confirmed=False),
               new_trajectories=0,
               scope='Loss of initial-state dependence for two physical states crossed with two fixed noise paths; no contraction proof or basin search.')
    Path(__file__).with_suffix('.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: out[k] for k in ['accepted', 'numeric_comparisons', 'max_absolute_difference', 'peak_rss_gb', 'backup']}, indent=2))


if __name__ == '__main__':
    main()
