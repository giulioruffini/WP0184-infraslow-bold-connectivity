"""Verify the normalization, neural response and FC prediction in Section 2.3 and S8."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE
import verify_phases as reference

N = 82
DURATION = 500
BINS = np.arange(5, 51)
F1, F2 = 40, 40.05
DF = 0.05
K = int(np.flatnonzero(BINS == round(DF*DURATION))[0])


def relative(test, target):
    return float(np.linalg.norm(test-target)/np.linalg.norm(target))


def neural(a):
    """Assemble the five filters per parcel using the local equations in S1."""
    k, rates, gain = a['scale'], a['A'], a['P']
    local = np.zeros((10, 10))
    for j, rate in enumerate(rates):
        local[2*j:2*j+2, 2*j:2*j+2] = k*np.array([[0, 1], [-rate**2, -2*rate]])
    I = np.eye(N)
    P = np.vstack([np.kron(I, [1,0,1,0,1,0,0,0,0,0]), np.kron(I, [0,0,0,0,0,0,1,0,1,0])])
    B, M = np.zeros((10*N, N)), np.zeros((10*N, 2*N))
    B[5::10] = k*gain[2]*I
    E = np.hstack((I, np.zeros_like(I)))
    A = np.hstack((np.zeros_like(I), I))
    for j, source in enumerate([E, A, a['G']*a['w']@E, E, A]):
        M[2*j+1::10] = k*gain[j]*source
    g = a['g'].reshape(-1)
    D = a['rmax'] * a['slope'] * g * (1-g)
    c = D * a['slope'] * (1-2*g)
    J = np.kron(I, local) + M @ (D[:, None]*P)

    def state(f, source):
        return np.linalg.solve((2j*np.pi*f)*np.eye(10*N)-J, source)

    def filter_voltage(f):
        return P @ state(f, B)
    # Both tones have unit peak amplitude in each thalamus.
    columns = [filter_voltage(f) for f in (F1, F2)]
    fast = np.array([mat @ (a['thal']/2) for mat in columns])
    source = c * fast[1] * fast[0].conj()
    direct = source + D*(P@state(DF, M@source))
    T = (D[:, None]*filter_voltage(DF))[:N]
    return J, fast, c, source, direct[:N], T, state, P, B, D, M, columns


def square_in_time(fast, curvature):
    """Sample 20 s at 200 Hz so even the 80.10 Hz term lies below Nyquist."""
    t = np.arange(4000)/200
    basis = np.exp(2j*np.pi*np.outer(t, [F1, F2]))
    v = 2*(basis@fast).real
    square = 0.5 * curvature * v**2
    coef = np.fft.rfft(square, axis=0, norm='forward')
    # For c=1 and two unit cosines, this is half the square of their sum.
    unit = np.fft.rfft(0.5*(basis.real.sum(axis=1))**2, norm='forward')
    bins = np.rint(20*np.array([0, DF, 2*F1, F1+F2, 2*F2])).astype(int)
    np.testing.assert_array_equal(np.flatnonzero(abs(unit)>1e-10), bins)
    np.testing.assert_allclose(unit[bins], [0.5, 0.25, 0.125, 0.25, 0.125], atol=1e-12)
    return coef[1]


def covariance(series):
    return 2*(series.T @ series.conj()).real


def time_covariance(series):
    z = np.zeros((DURATION//2+1, N), complex)
    z[BINS] = series
    signal = np.fft.irfft(z, n=DURATION, axis=0, norm='forward')
    return np.cov(signal, rowvar=False, bias=True)


def tapered_covariance(lin):
    """Compare S13 with a real, band-limited record and the simulation's FFT scale."""
    dt, n = 0.1, 10000
    z = np.zeros((n//2+1, N),complex)
    z[2*BINS] = lin
    x = np.fft.irfft(z, axis=0, norm='forward')
    win = 0.5*(1-np.cos(2*np.pi*np.arange(n)/n))
    tapered = win[:,None]*(x-x.mean(axis=0))
    band = slice(10,101)
    coeff = np.fft.rfft(tapered,axis=0,norm='forward')[band]
    Z = np.sqrt(2/np.mean(win**2))*coeff.T
    predicted = (Z@Z.conj().T).real
    # network82_auto.spec uses the unnormalized FFT and df = 1/(n*dt).
    raw = np.fft.rfft(tapered,axis=0)[band]
    scale = (2*dt/np.sum(win**2))/(n*dt)
    reference_cov = scale*(raw.T@raw.conj()).real
    z *= 0
    z[band] = coeff
    retained = np.fft.irfft(z,axis=0,norm='forward')
    direct = retained.T@retained/np.sum(win**2)
    return {'tapered_covariance_vs_implementation': relative(predicted,reference_cov),
            'tapered_covariance_vs_time_series': relative(predicted,direct)}


def initial_rotation(lin, quadratic):
    """Differentiate the correlation matrix and its normalized leading eigenvector."""
    cov = covariance(lin)
    cross = 2*(lin.T@quadratic.conj() + quadratic.T@lin.conj()).real
    sd = np.sqrt(np.diag(cov))
    F = cov / np.outer(sd, sd)
    frac = np.diag(cross)/np.diag(cov)
    dF = cross/np.outer(sd, sd) - 0.5*F*(frac[:,None]+frac[None,:])
    lam, modes = np.linalg.eigh(F)
    u, rest = modes[:, -1], modes[:, :-1]
    du = rest@((rest.T@dF@u)/(lam[-1]-lam[:-1]))
    # Check the two derivatives independently by differencing correlations of
    # real time series. Orient each eigenvector toward its unperturbed value.
    h = 1.e-4
    def at(eps):
        mat = reference.fc_from_timeseries(lin+eps*quadratic)
        vec = reference.direction(mat)
        return mat, vec*np.sign(u@vec)
    f_plus, e_plus = at(h)
    f_minus, e_minus = at(-h)
    errors = {'FC_derivative_vs_finite_difference': relative((f_plus-f_minus)/(2*h), dF),
              'mode_derivative_vs_finite_difference': relative((e_plus-e_minus)/(2*h), du)}
    assert max(errors.values()) < 2e-8, errors
    np.testing.assert_allclose(lam[-1:-3:-1], [11.02,4.45], rtol=0, atol=0.005)
    slope = float(np.degrees(np.linalg.norm(du)))
    assert round(slope,2)==12.85, slope
    return slope, errors, lam[-1:-3:-1].tolist()


def check(a):
    assert a['setting'] == 'damped_22b6014534eb'
    J, fast, c, source, beat, T, state, P, B, D, M, columns = neural(a)
    coefficient = float(np.max(np.abs(fast)))
    tone_index, population = np.unravel_index(abs(fast).argmax(), fast.shape)
    assert (F1,F2)[tone_index] == 40 and population < N
    assert a['names'][population] == 'Lhippo'
    assert round(coefficient, 4) == .0207 and round(2*coefficient, 4) == .0413
    A, reduced_beat = reference.responses(a)
    ybeat = a['hemo'][K] * (a['mix']@beat)
    tests = {
        'local_product_from_real_voltages': relative(square_in_time(fast,c), source),
        'beat_rate_vs_archived': relative(beat, a['original_beat']),
        'bold_beat_vs_reduced': relative(ybeat, reduced_beat),
        'linear_bold_matrix_vs_reduced_at_beat': relative(
            a['hemo'][K,:,None]*(np.eye(N)+a['mix']@T), A[K]),
    }
    # Read a single entry of PRB and compare the complex sum of the two
    # thalamic columns with one solution for simultaneous forcing.
    left = a["names"].tolist().index("Lthal")
    right = a["names"].tolist().index("Rthal")
    entry = columns[0][left,left]
    example = dict(left_40Hz_peak_mV=float(abs(entry)),
                   left_40Hz_phase_deg=float(np.angle(entry,deg=True)),
                   bilateral_40Hz_peak_mV=float(2*abs(fast[0,left])))
    assert round(example["left_40Hz_peak_mV"],4)==.0313
    assert round(example["left_40Hz_phase_deg"],1)==-61.4
    assert round(example["bilateral_40Hz_peak_mV"],4)==.0318
    tests["thalamic_columns_vs_combined_drive"] = relative(
        columns[0][:,left]+columns[0][:,right], P@state(F1,B@a["thal"]))
    # A shift of the higher tone advances the beat. A shift of the lower
    # tone delays it. Extract the coefficient of a squared real waveform.
    for j,key,sign in [(0,"lower",-1),(1,"upper",1)]:
        shifted=fast.copy()
        shifted[j] *= np.exp(0.73j)
        measured = square_in_time(shifted,c)
        tests[key+"_phase_shift"] = relative(measured,source*np.exp(sign*0.73j))
    # Compare every linear BOLD coefficient of the reference using all 820 states.
    inp = reference.slow(486)
    lin, voltages = [], []
    for bin_number, drive, h in zip(BINS,inp,a['hemo']):
        voltages.append(P@state(bin_number/DURATION, B@drive))
        r = (D*voltages[-1])[:N]
        lin.append(h*(drive+a['mix']@r))
    lin = np.array(lin)
    tests.update(tapered_covariance(lin))
    tests['linear_bold_vs_reduced_all_46_frequencies'] = relative(
        lin, np.einsum('fij,fj->fi', A,inp))
    # Products of two slow voltages can also lie in the retained band.
    # Sample those voltages at 1 Hz (largest sum frequency 0.20 Hz). A slow
    # and a gamma tone have neither a sum nor a difference in the slow band.
    vslow = np.zeros((DURATION//2+1, 2*N), complex)
    vslow[BINS] = voltages
    real_v = np.fft.irfft(vslow, axis=0, norm='forward')
    local = np.fft.rfft(0.5*c*real_v**2, axis=0, norm='forward')[BINS]
    local[K] += source
    quadratic = []
    for k, s, h in zip(BINS,local,a['hemo']):
        r2 = s+D*(P@state(k/DURATION, M@s))
        quadratic.append(h*(a['mix']@r2[:N]))
    slope,derivatives,eigenvalues = initial_rotation(lin,np.array(quadratic))
    # For a real harmonic drive, the real time derivative equals Jx + Bd.
    tone = a['thal']/2
    x = state(F2, B@tone)
    phase = np.exp(1j*0.79)
    tests['state_equation_at_nonzero_phase'] = relative(
        2*(2j*np.pi*F2*x*phase).real, J @ (2*(x*phase).real) + B @ (2*(tone*phase).real))
    errors = []
    for seed in a['seed']:
        z = np.einsum('fij,fj->fi', A,reference.slow(int(seed)))
        y = z[K].copy()
        cross = 2*(np.outer(y,ybeat.conj())+np.outer(ybeat,y.conj())).real
        quadratic = 2*np.outer(ybeat,ybeat.conj()).real
        zero = covariance(z)
        for eps in (0., 1/16, 1/8, 1/4, 1/2, 1.):
            pred = zero + eps*cross + eps**2*quadratic
            z[K] = y + eps*ybeat
            errors.append(relative(pred, time_covariance(z)))
    tests['largest_covariance_error_13_inputs_6_curvatures'] = max(errors)
    assert max(tests.values()) < 2e-10, tests
    # Compare every predicted change with the saved figure before rounding.
    full = lin.copy()
    full[K] += ybeat
    base = reference.fc(lin)
    end = reference.fc(full)
    diff = (end-base)[reference.UPPER]
    np.testing.assert_allclose(diff, a['original_prediction'], rtol=0, atol=1e-10)
    angle = reference.angle(reference.direction(base),reference.direction(end))
    signs = int(np.sum(np.sign(diff)==np.sign(a['original_change'])))
    measured = base.copy()
    measured[reference.UPPER] += a["original_change"]
    measured[reference.UPPER[::-1]] = measured[reference.UPPER]
    measured_angle = reference.angle(reference.direction(base),reference.direction(measured))
    assert round(angle,2)==12.35 and round(measured_angle,2)==12.34 and signs==3320
    return dict(response_example=example, relative_errors=tests, derivative_relative_errors=derivatives,
                leading_eigenvalues=eigenvalues, all_products_initial_deg_per_epsilon=slope,
                predicted_deg=angle, simulated_deg=measured_angle, correct_signs=signs, pairs=len(diff),
                largest_tone_coefficient_mV=coefficient, largest_tone_peak_mV=2*coefficient)


if __name__ == '__main__':
    with np.load(DATA/'spectra.npz', allow_pickle=False) as archive:
        print(json.dumps(check(dict(archive)), indent=2, allow_nan=False))
