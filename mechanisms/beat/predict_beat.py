"""Reproduce the two-tone FC prediction with NumPy and no fitted FC coefficients."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np


def vascular(f):
    """Transfer from fractional input to fractional BOLD at a resting equilibrium."""
    s=2j*np.pi*f
    kappa,gamma,tau,alpha,e,v0,eps=.65,.41,.98,.32,.4,.04,1.43
    eta=1+(1-e)*np.log(1-e)/e
    flow=1/(s*s+kappa*s+gamma)
    volume=flow/(s*tau+1/alpha)
    deoxy=(eta*flow-(1/alpha-1)*volume)/(s*tau+1)
    k1,k2,k3=4.3*40.3*e*.04,eps*25*e*.04,1-eps
    return v0*((k2-k3)*volume-(k1+k2)*deoxy)


def connectivity(z):
    # Every row is a positive Fourier coefficient with a conjugate negative partner.
    cov=2*np.real(z.T@z.conj())
    sd=np.sqrt(np.diag(cov))
    return cov/np.outer(sd,sd)


def angle(a,b):
    v=np.linalg.eigh(a)[1][:,-1]
    u=np.linalg.eigh(b)[1][:,-1]
    return np.degrees(2*np.arcsin(min(np.linalg.norm(v-u),np.linalg.norm(v+u))/2))


def predict(x):
    w=x['W']
    n=len(w)
    eye=np.eye(n)
    gain=float(x['gain'])
    f=x['frequencies']
    assert np.isclose(np.linalg.eigvalsh(w)[-1],1.) and np.all(w==w.T)
    state=x['probability'].ravel()  # equilibrium rate divided by maximum rate
    d=float(x['rate_max'])*float(x['slope'])*state*(1-state)
    curvature=float(x['slope'])*d*(1-2*state)
    a=x['decay']
    dc=x['connectivity']*x['synaptic_gain']/a

    def solve(nu,drive,source):
        """Solve both population voltages in all parcels at a single frequency."""
        ee,ei,ext,ie,ii=dc/(1+2j*np.pi*nu/(float(x['speed'])*a))**2
        synaptic=np.block([[ee*eye+ext*gain*w,ei*eye],[ie*eye,ii*eye]])
        voltage=np.linalg.solve(np.eye(2*n)-synaptic*d[None,:],
                                np.r_[ext*drive,np.zeros(n)]+synaptic@source)
        return voltage,(d*voltage+source)[:n]

    # The same two peak-amplitude-one tones drive both thalami.
    low,high=x['tones']
    vlow=solve(low,x['thalamus']/2,np.zeros(2*n))[0]
    vhigh=solve(high,x['thalamus']/2,np.zeros(2*n))[0]
    j=np.flatnonzero(np.isclose(f,high-low)).item()
    source=curvature*vhigh*vlow.conj()
    rbeat=solve(f[j],np.zeros(n),source)[1]
    linear=np.stack([solve(nu,u,np.zeros(2*n))[1] for nu,u in zip(f,x['slow_input'])])
    mixing=270*eye+gain*w
    h=vascular(f)[:,None]/x['mean_drive']
    base=h*(x['slow_input']+linear@mixing.T)
    change=np.zeros_like(base)
    change[j]=h[j]*(mixing@rbeat)
    return base,change,h,mixing


def scores(x):
    base,change,h,mix=predict(x)
    f0=connectivity(base)
    offdiag=np.triu_indices(len(f0),1)
    rms=lambda m:float(np.sqrt(np.mean(m[offdiag]**2)))
    def measured(rate):
        return connectivity(h*(x['slow_input']+rate@mix.T))
    results={}
    for step,records in zip(x['step_ms'],x['integrated_rates']):
        rows=[]
        for scale,rates in zip(x['epsilon'],records):
            p=connectivity(base+scale*change)
            m=measured(rates)
            den=rms(m-f0)
            rows.append(dict(curvature=float(scale),predicted_deg=float(angle(p,f0)),
                       measured_deg=float(angle(m,f0)),rms_change=den,rms_error=rms(m-p),
                       error_fraction=rms(m-p)/den if scale else None))
        results[str(step)]=rows
    results['phase_deg']=[float(angle(measured(r),x['W'])) for r in x['phase_pair']]
    results['reference_deg']=float(angle(f0,x['W']))
    results['slow_only_deg']=float(angle(measured(x['slow_only']),f0))
    return results


def main():
    folder=Path(__file__).resolve().parent
    data=folder/'frequencies.npz'
    info=json.loads((folder/'check.json').read_text())
    assert sha256(data.read_bytes()).hexdigest()==info['data']
    with np.load(data,allow_pickle=False) as x:
        output=scores(x)
    for name in ('0.25','0.125'):
        for row,expected in zip(output[name],info['reference'][name]):
            assert row.keys()==expected.keys()
            for k,v in row.items():
                if v is not None:
                    np.testing.assert_allclose(v,expected[k],atol=1.e-10,rtol=1.e-9)
                else:
                    assert expected[k] is None
    for name in ('phase_deg','reference_deg','slow_only_deg'):
        np.testing.assert_allclose(output[name],info['reference'][name],atol=1.e-10,rtol=1.e-9)
    print('Curvature    Rotation (deg)       RMS FC change    RMS error')
    print('            Predicted  Measured')
    for r in output['0.25']:
        print('{curvature:8g}    {predicted_deg:9.4f}  {measured_deg:8.4f}    '
              '{rms_change:12.7f}   {rms_error:.3g}'.format(**r))
    print('All checks passed for both integration steps and the phase and slow-input tests.')


if __name__=='__main__':
    main()
