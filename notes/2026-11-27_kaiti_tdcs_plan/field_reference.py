"""Independent fixed-state tDCS/target-HP reference. No time integration.

Run with manuscript/code/.venv/bin/python from any directory for self-checks.
Only NumPy and the canonical local equations enter reference_field. A network
comparison is imported by self_test, not by the reference calculation.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "manuscript/code/ping"
sys.path.insert(0, str(CODE))
import nodes


def reference_field(state, tonic, W, G, m, *, target, acceleration,
                    field_mv=0.0, highpass=False, onset=0.0,
                    q_target=None, baseline_rate=None,
                    pole_rad_s=2*np.pi*5.0, noise_rate=None):
    """Return the accelerated neural RHS and instantaneous observables.

    W[i,j] is the edge j -> i. field_mv is the *instantaneous* pyramidal
    offset, already multiplied by any field ramp. onset applies only to the
    target HP blend. q_target contains the four target low-pass section states
    on d=r-m, not on the raw rate; its derivative is in physical seconds.
    noise_rate is a prescribed step-average input, held fixed at this state.
    drive is unfiltered synaptic drive; neither field_mv nor its equivalent
    plateau-input shift is added to it. No clipping, recentering, or RNG occurs.

    This function permits a combined field/HP state for algebraic checking;
    the approved experimental queue contains only separate interventions.
    """
    X = np.asarray(state, dtype=float)
    if X.ndim != 2 or X.shape[1] != 10:
        raise ValueError("state must have shape (N,10)")
    N = X.shape[0]
    if not 0 <= target < N:
        raise ValueError("target index outside network")
    W = np.asarray(W, dtype=float)
    p = np.broadcast_to(np.asarray(tonic, dtype=float), (N,))
    m = np.broadcast_to(np.asarray(m, dtype=float), (N,))
    xi = np.zeros(N) if noise_rate is None else np.broadcast_to(np.asarray(noise_rate, dtype=float), (N,))
    if W.shape != (N,N) or not all(np.all(np.isfinite(x)) for x in (X,W,p,m,xi)):
        raise ValueError("finite state, W, tonic, m, and noise required")
    if not np.isfinite(field_mv) or not np.isfinite(acceleration) or acceleration <= 0:
        raise ValueError("finite field and positive acceleration required")
    if not np.isfinite(G) or not 0 <= onset <= 1:
        raise ValueError("finite coupling and onset in [0,1] required")

    native_rate = np.array([nodes.nmm1_rate_P2(x) for x in X])
    rate = native_rate.copy()
    local = np.array([nodes.nmm1_rhs(X[i], p[i]+xi[i]) for i in range(N)])
    if field_mv != 0:
        v_target = nodes.nmm1_potentials(X[target])[0]
        rate[target] = nodes.sigmoid(v_target+field_mv, nodes.V0_P2)
        delta_rate = rate[target]-native_rate[target]
        for synapse in (0,3):
            local[target,2*synapse+1] += (nodes.NMM1_a[synapse]*nodes.NMM1_A[synapse]
                                         *nodes.NMM1_C[synapse]*delta_rate)
    deviation = rate-m
    y = deviation.copy()
    qdot = np.zeros(4)
    if highpass:
        q = np.asarray(q_target, dtype=float)
        if q.shape != (4,) or not np.all(np.isfinite(q)):
            raise ValueError("four finite target filter states required")
        if baseline_rate is None or not np.isfinite(baseline_rate):
            raise ValueError("finite frozen native target mean required")
        if not np.isfinite(pole_rad_s) or pole_rad_s <= 0:
            raise ValueError("positive finite filter pole required")
        inputs = np.r_[deviation[target], q[:-1]]
        qdot = pole_rad_s*(inputs-q)
        if onset != 0:
            filtered = deviation[target]-q[-1]+(baseline_rate-m[target])
            y[target] = (1-onset)*deviation[target]+onset*filtered
    C = G*(W@y)
    port_gain = nodes.NMM1_a[2]*nodes.NMM1_A[2]*nodes.NMM1_C[2]
    full = local.copy()
    full[:,5] += port_gain*C
    rhs = acceleration*full
    pv_rate = nodes.sigmoid(X[:,6]+X[:,8], nodes.V0_PV)
    drive = (nodes.NMM1_C[0]+nodes.NMM1_C[3])*rate+p+C+xi
    return dict(rhs=rhs, local_rhs=acceleration*local, rate=rate,
                pv_rate=pv_rate, deviation=deviation, delivered=y,
                incoming=C, qdot=qdot, drive=drive)


def self_test():
    import network_fields as nf
    rng = np.random.default_rng(27011)
    X = rng.normal(size=(4,10))*np.tile([1.0,10.0],5)
    p = np.array([360.,351.,365.,340.]); m = np.array([.51,.47,.53,.48])
    W = np.array([[0,.2,.7,0],[.9,0,.1,.4],[.3,.8,0,.6],[.1,.5,.2,0]])
    G = 17.; k = 1.2400212043695926; target = 2
    xi = rng.normal(size=4)
    args = dict(state=X, tonic=p, W=W, G=G, m=m, target=target, acceleration=k)
    out = {}
    for label, noise in (("noiseless",None),("prescribed_noise",xi)):
        ref = reference_field(**args, noise_rate=noise)
        net = nf.make_network("NMM1",W,G,m,p if noise is None else p+noise)
        expected = k*nf.rhs(net,X.ravel()).reshape(X.shape)
        err = float(np.max(np.abs(ref["rhs"]-expected)))
        drive_err = float(np.max(np.abs(ref["drive"]-nf.deterministic_drive(net,X))))
        assert err < 1e-10 and drive_err < 1e-12
        out[label] = dict(rhs_max_abs=err, drive_max_abs=drive_err,
                          native_rate_bitwise=bool(np.array_equal(ref["rate"],nf.sender(net,X))))
    base = reference_field(**args)
    field = reference_field(**args,field_mv=.1)
    local_delta = field["local_rhs"]-base["local_rhs"]
    changed = np.argwhere(local_delta != 0).tolist()
    assert changed == [[target,1],[target,7]]
    expected_C_delta = G*W[:,target]*(field["rate"][target]-base["rate"][target])
    field_column_error = float(np.max(np.abs(field["incoming"]-base["incoming"]-expected_C_delta)))
    assert field_column_error < 1e-12
    assert np.array_equal(field["pv_rate"],base["pv_rate"])
    out["field_locality"] = dict(changed_local_entries=changed, coupling_column_max_abs=field_column_error)
    q = np.array([.14,-.02,.03,.05]); b=.55
    for onset in (0.,.5,1.):
        filtered = reference_field(**args,highpass=True,onset=onset,q_target=q,baseline_rate=b)
        expected = G*W[:,target]*onset*(-q[-1]+b-m[target])
        err = float(np.max(np.abs(filtered["incoming"]-base["incoming"]-expected)))
        other = np.arange(4) != target
        assert err < 1e-12 and np.array_equal(filtered["delivered"][other],base["delivered"][other])
        assert np.array_equal(filtered["rate"],base["rate"])
        if onset == 0:
            assert np.array_equal(filtered["rhs"],base["rhs"])
        out["hp_onset_"+str(onset)] = dict(coupling_column_max_abs=err,
                                           nontarget_bitwise=True, physical_rate_unchanged=True)
    q_constant=np.full(4,base["deviation"][target])
    constant=reference_field(**args,highpass=True,onset=1.,q_target=q_constant,baseline_rate=b)
    assert np.max(np.abs(constant["qdot"])) == 0
    restored = constant["delivered"][target]+m[target]
    assert abs(restored-b) < 1e-15
    out["hp_constant"] = dict(input_rate=float(base["rate"][target]),
                               delivered_rate=float(restored), frozen_native_mean=b)
    sources = (Path(__file__),CODE/"nodes.py",CODE/"network_fields.py")
    out["sources"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    out["pass_all"] = True
    return out


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2, allow_nan=False))
