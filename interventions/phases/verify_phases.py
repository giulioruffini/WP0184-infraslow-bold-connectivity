"""NumPy-only check of the S8 two-tone prediction and new nonlinear rate spectra."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N = 82
PAIR = 22, 56
SLOW = np.arange(5, 51) / 500
K = 20  # 0.05 Hz
MATCH = np.eye(34, dtype=bool)
UPPER = np.triu_indices(N, 1)
DRAWS = range(10000, 11000)
CHECKS = range(11000, 11012)


def slow(seed):
    phases = np.random.default_rng(seed).uniform(0, 2*np.pi, (len(SLOW), N))
    return .0005 * np.exp(1j*phases)


def responses(a):
    """Eliminate the local synaptic states, solve the coupled rates and form the beat."""
    assert a['names'][list(PAIR)].tolist() == ['L_precentral', 'R_precentral']
    assert [s for s,t in zip(a['names'], a['thal']) if t] == ['Lthal','Rthal']
    assert all(a['names'][j+34] == 'R_'+a['names'][j][2:] for j in range(34))
    eye = np.eye(N)
    gw = a['G'] * a['w']
    mix = 270 * eye + gw
    np.testing.assert_allclose(mix, a['mix'], rtol=1e-13)
    # P = synaptic gain times inverse time constant. Units of f are Hz.
    def gain(f):
        return a['P'] / (a['A'] + 2j*np.pi*f/a['scale'])**2
    g = a['g']
    d = a['rmax'] * a['slope'] * g * (1-g)
    c = d * a['slope'] * (1-2*g)
    de, di = d

    def rates(f):
        ee, ei, ex, ie, ii = gain(f)
        inv = (1/de - ee - ei*di*ie/(1 - ii*di))/ex
        return np.linalg.solve(np.diag(inv) - gw, eye)

    def voltage(f):
        # A cosine of unit peak amplitude has positive-frequency coefficient 1/2.
        ie, ii = gain(f)[3:]
        r = rates(f) @ (a['thal']/2)
        return np.stack((r/de, ie*r/(1-ii*di)))

    qe, qi = c * voltage(40.05) * voltage(40.).conj()
    _, ei, ex, _, ii = gain(SLOW[K])
    rbeat = rates(SLOW[K]) @ ((qe/de + ei*qi/(1-ii*di))/ex)
    np.testing.assert_allclose(rbeat, a['original_beat'], rtol=1e-9, atol=1e-15)
    beat = a['hemo'][K] * (mix @ rbeat)
    H = a['hemo'][:,:,None] * (eye + mix @ np.stack([rates(f) for f in SLOW]))
    return H, beat


def fc(z):
    cov = (z.conj().T @ z).real
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def fc_from_timeseries(z):
    """Reconstruct the retained band at one sample per second over the full 500 s."""
    spectrum = np.zeros((251, N), complex)
    spectrum[5:51] = z
    traces = np.fft.irfft(spectrum, n=500, axis=0, norm='forward')
    return np.corrcoef(traces.T)


def direction(f):
    return np.linalg.eigh(f)[1][:,-1]


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1))))


def summarize(first, second, u):
    delta = second - first
    cross = delta[:34,34:68]
    h, o = cross[MATCH], cross[~MATCH]
    return dict(angle_deg=angle(u, direction(second)), linear_r=first[PAIR], curved_r=second[PAIR],
                precentral_delta=delta[PAIR], matched_mean=h.mean(), other_mean=o.mean(),
                extra=h.mean()-o.mean(), matched_median=np.median(h),
                matched_up=int((h>0).sum()), other_up=int((o>0).sum()),
                precentral_rank=int(1+(h>delta[PAIR]).sum()))


def evaluate(a):
    H, beat = responses(a)
    def prediction(seed):
        x = np.einsum('fij,fj->fi', H, slow(seed))
        first = fc(x)
        x[K] += beat
        return first, fc(x), direction(first)

    def check(seed, spectrum):
        first, pred, u = prediction(seed)
        y = a['hemo'] * (slow(seed) + spectrum @ a['mix'].T)
        measured = fc(y)
        # Check the three correlation matrices against an independent time-domain calculation.
        linear = np.stack([t @ x for t, x in zip(H,slow(seed))])
        combined = linear.copy()
        combined[K] += beat
        for spectra, matrix in ((linear,first),(combined,pred),(y,measured)):
            np.testing.assert_allclose(fc_from_timeseries(spectra),matrix,atol=2e-13,rtol=0)
        change = (measured-first)[UPPER]
        diff = (pred-first)[UPPER]
        if seed == 486:
            np.testing.assert_allclose(change, a['original_change'], rtol=0, atol=1e-10)
            np.testing.assert_allclose(diff, a['original_prediction'], rtol=0, atol=1e-10)
        obs, est = (summarize(first, f, u) for f in (measured,pred))
        return dict(seed=seed, measured=obs, predicted=est,
                    rms_error_percent=100*np.linalg.norm(diff-change)/np.linalg.norm(change),
                    abs_rotation_error_deg=abs(obs['angle_deg']-est['angle_deg']),
                    abs_precentral_error=abs(obs['curved_r']-est['curved_r']),
                    sign_agreement=int((np.sign(change)==np.sign(diff)).sum()),
                    n_increased=int((change>0).sum()))

    assert a['seed'].tolist() == [486,*CHECKS]
    assert a['spectrum'].shape == (1+len(CHECKS),len(SLOW),N)
    assert np.isfinite(a['spectrum']).all()
    original, *checks = [check(int(s), y) for s,y in zip(a['seed'],a['spectrum'])]
    assert original['sign_agreement']==3320 and original['n_increased']==2871
    assert round(original['rms_error_percent'],2)==.12
    assert original['measured']['precentral_rank']==1
    forecasts = [summarize(*prediction(s)) for s in DRAWS]
    q = [2.5,50,97.5]
    ranges = {key:np.percentile([v[key] for v in forecasts],q).tolist() for key in forecasts[0]}
    stats = {key: [float(op([v[key] for v in checks])) for op in (min,np.median,max)]
             for key in ('rms_error_percent','abs_rotation_error_deg','abs_precentral_error','sign_agreement')}
    rotations = [v['measured']['angle_deg'] for v in checks]
    np.testing.assert_array_equal(np.round([min(rotations),max(rotations)],1),[10.2,21.6])
    assert stats['sign_agreement'][0]==3318 and stats['abs_rotation_error_deg'][2]<.02
    assert stats['abs_precentral_error'][2]<.00005
    counts = [v['measured']['matched_up'] for v in checks]
    excess = [v['measured']['extra'] for v in checks]
    assert (min(counts),max(counts)) == (24,29)
    assert sum(v['measured']['precentral_rank']==1 for v in checks)==8
    np.testing.assert_array_equal(np.round([min(excess),max(excess)],4),[.0004,.0110])
    np.testing.assert_array_equal(np.round(stats['rms_error_percent'][::2],3),[.127,.165])
    np.testing.assert_array_equal(np.round(ranges['angle_deg'],1),[9.9,12.9,17.1])
    np.testing.assert_array_equal(np.round(ranges['precentral_delta'],3),[.063,.147,.235])
    v=original['measured']
    assert (v['matched_up'],v['other_up'])==(30,946)
    np.testing.assert_array_equal(np.round([v['matched_mean'],v['other_mean'],v['extra']],4),
                                  [.0442,.0388,.0054])
    return dict(setting=str(a['setting']), original=original,
                phase_predictions=dict(seeds=[DRAWS.start,DRAWS.stop-1],percentiles=q, by_measure=ranges,
                                       precentral_largest=sum(r['precentral_rank']==1 for r in forecasts),
                                       extra_positive=int(sum(r['extra']>0 for r in forecasts))),
                validation_min_median_max=stats, validation=checks)


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys()==expected.keys()
        for key in expected:
            compare(actual[key],expected[key])
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for x,y in zip(actual,expected):
            compare(x,y)
    elif isinstance(expected,float):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)
    else:
        assert actual==expected


if __name__ == '__main__':
    with np.load(HERE/'spectra.npz',allow_pickle=False) as src:
        result = evaluate(dict(src))
    compare(result, json.loads((HERE/'results.json').read_text()))
    print('Verified the reference, 1,000 quadratic predictions and 12 additional nonlinear runs.')
    print('Min, median, max', result['validation_min_median_max'])
