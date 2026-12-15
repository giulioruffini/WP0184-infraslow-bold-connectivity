"""Reproduce the slow, transmitted SL rate from oscillator amplitudes. NumPy only."""
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def real_block(z):
    """Complex diagonal multiplication on stacked real and imaginary parts."""
    a,b=np.diag(z.real),np.diag(z.imag)
    return np.block([[a,-b],[b,a]])


def stack(z):
    return np.vstack((z.real,z.imag))


def transfer(params,own_reference=False):
    """Differentiate the complex center in 164 real coordinates.

    P is the slowly changing squared radius. The steady center satisfies
    (lambda+2*c*P)*zeta + d*U*(a+2*Re(g1*zeta)) = 0. U includes both gains.
    """
    g,d,h=params["g1"],params["input_gain"],params["cubic"]
    lam=params["linear"]
    P=-lam.real/h.real
    assert np.min(P)>0
    z_to_rate=2*np.column_stack((np.diag(g.real),-np.diag(g.imag)))
    D=real_block(lam+2*h*P)
    incoming=stack(np.diag(d))@params["U"]
    A=D+incoming@z_to_rate
    offset=params["equilibrium_rate"]-params["reference_rate"]
    if own_reference:
        offset=np.zeros_like(offset)
    xy=np.linalg.solve(A,-incoming@offset)
    zeta=xy[:82]+1j*xy[82:]
    derivative=-stack(np.diag(2*h*zeta))
    center_gain=np.linalg.solve(A,derivative)
    rate_gain=z_to_rate@center_gain
    # Keep the same constant displacement. Omit only the feedback of
    # fluctuations when solving for the time-dependent response.
    local=z_to_rate@np.linalg.solve(D,derivative)
    # Sensitivity to the approximation that |z|² averaged over the fast
    # cycle differs from the squared radius only by a constant.
    center_power=2*(zeta.conj()[:,None]*(center_gain[:82]+1j*center_gain[82:])).real
    adjusted=np.linalg.solve((np.eye(82)+center_power).T,rate_gain.T).T
    return rate_gain,local,adjusted


def estimate(path):
    with np.load(path,allow_pickle=False) as data:
        assert data["amplitude"].shape==(6,2,82,91)
        assert np.array_equal(data["bins_mHz"],np.arange(10,101))
        assert np.array_equal(data["labels"][:34].astype(str),
                              ["L"+s[1:] for s in data["labels"][34:68]])
        assert np.unique(data["keys"]).size==6
        T,U,V=transfer(data)
        assert not np.any(transfer(data,True)[0])
        amplitude=data["amplitude"]
        return T@amplitude,U@amplitude,V@amplitude


def power(x):
    return np.sum(x.real**2+x.imag**2,axis=(1,2,3))


def stats(path):
    # The target is opened only after the predictor has returned.
    pred,local,adjusted=estimate(path/"oscillators.npz")
    with np.load(path/"transmitted.npz",allow_pickle=False) as data:
        target=data["rate"]
    assert target.shape==pred.shape
    cortex=(slice(None),slice(None),slice(68),slice(None))
    y=target[cortex]
    r=pred[cortex]
    return dict(error=power(r-y)/power(y),
                power_ratio=power(r)/power(y),
                local_error=power(local[cortex]-y)/power(y),
                shift_correction=np.sqrt(power(adjusted[cortex]-r)/power(r)))


if __name__=="__main__":
    v=stats(HERE)
    print("Unforced SL. Errors in percent of transmitted infraslow rate energy.")
    print("Start     Full     No slow feedback     Predicted / simulated power")
    for j in range(6):
        print(f'{j+1:>5} {100*v["error"][j]:>9.5f} {100*v["local_error"][j]:>18.5f}'
              f' {v["power_ratio"][j]:>24.6f}')
    print("Largest relative change in the prediction when accounting for changes")
    print("of the squared center displacement:",v["shift_correction"].max())
