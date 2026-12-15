"""Finite scans from the stationary linear transfer. No neural time integration.

Use Gaussian Fourier draws to check the effects of fitting the global signal
on full scans before measuring correlations in the infraslow band. Each
periodic realization is 600 s long and gives two nested scan lengths.
"""
import numpy as np
from check_controls import read, response, paired, N, HERE
from scipy.signal import resample_poly
from scipy.fft import irfft, rfft

EDGES = np.triu_indices(82,1)
PD = dict(np.load(HERE/'response.npz',allow_pickle=False))
TH = PD['thalami']
SEED = 486121400
PERIOD = 600
TR = 0.6
RATE = 10
NS = PERIOD*RATE
LENGTHS = (695,795)
COUNT = 128
# Ratio of per-thalamus common amplitude to one parcel's independent amplitude.
# Also evaluate the exact fits' ratio, used here with a broadband spectrum.
RATIOS = np.unique(np.r_[0., np.logspace(-1, 2, 61), 10.48569, 200., 1000.,
                           np.logspace(4,7,13), np.inf])


def direct_fc(scan):
    """Direct sine and cosine projections for each segment, with least-squares GSR."""
    n = len(scan)
    sample = np.arange(n)
    freq_bins = np.arange(int(np.ceil(.01*n*.6)), int(np.floor(.10*n*.6)) + 1)
    angles = 2*np.pi*np.outer(freq_bins, sample)/n
    table = np.vstack([np.cos(angles), np.sin(angles)]) * np.hanning(n)
    raw = scan - scan.mean(0)
    global_signal = raw.mean(axis=1, keepdims=True)
    coeff = np.linalg.lstsq(global_signal, raw, rcond=None)[0]
    processed = (raw, raw - global_signal@coeff)
    edges = np.triu_indices(82, 1)
    results = []
    for data in processed:
        trig = table @ data
        trig /= np.linalg.norm(trig, axis=0)
        results.append((trig.T @ trig)[edges])
    return np.asarray(results)


def scans(h, rng, n):
    # Generate independent and common cases separately before mixing them.
    z = rng.normal(size=(2, len(h), N+1, n))
    z = z[0] + 1j*z[1]
    drive = h @ z[:,:N,:]
    both = h[:,:,TH].sum(2, keepdims=True)*z[:,N:,:]
    def observe(x):
        spec = np.zeros((NS//2+1, N, n),complex)
        spec[1:-1] = x
        data = irfft(spec,n=NS,axis=0)
        return resample_poly(data, 1, 6, padtype='line', axis=0).transpose(2,1,0)
    return observe(drive), observe(both)


def inner(x,y):
    return np.einsum('ijk,ik->ij',x,y)


def both_sides(x,y):
    return x[:,:34] @ y[:,34:68].transpose(0,2,1)


def measure(noise,common,length,first):
    # Use the same samples in every comparison within a realization.
    start=(noise.shape[-1]-length)//2
    def centered(x):
        z=x[:,:,start:start+length]
        return z-z.mean(2,keepdims=True)
    b,t=centered(noise),centered(common)
    gb,gt=b.mean(1),t.mean(1)
    vb=inner(b,gb)
    vt=inner(t,gt)
    vb_t=inner(b,gt)+inner(t,gb)
    def band(y):
        z=rfft(y*np.hanning(length),axis=-1)
        z=z[:,:,int(np.ceil(.01*length*TR)):int(np.floor(.10*length*TR))+1]
        return np.concatenate([z.real,z.imag],axis=2)
    B,T=band(b),band(t)
    bg,tg=B.mean(1),T.mean(1)
    out=[]
    # Stable residuals for extremely strong shared inputs require projecting
    # the signals first, rather than subtracting large covariance matrices.
    for a in RATIOS:
        if np.isinf(a):
            cross=vt
            x,g=T,tg
        else:
            cross=vb+a*vb_t+a*a*vt
            x,g=B+a*T,bg+a*tg
        reg=cross/cross.mean(1,keepdims=True)
        y=x-reg[:,:,None]*g[:,None,:]
        stats=[]
        for signal in [x,y]:
            z=signal/np.linalg.norm(signal,axis=2,keepdims=True)
            block=both_sides(z,z)
            m=np.diagonal(block,axis1=1,axis2=2).mean(1)
            other=(block.sum((1,2))-34*m)/1122
            stats.append(np.stack([m,other,m-other],axis=-1))
        if first and (a in [0.,1.,10.,np.inf]):
            scan=t[0] if np.isinf(a) else b[0]+a*t[0]
            direct=direct_fc(scan.T)
            for p in (0,1):
                mat=np.zeros((N,N))
                mat[EDGES]=direct[p]
                ref=paired(mat[:34,34:68])
                np.testing.assert_allclose(stats[p][0],ref,rtol=0,atol=2e-8)
        out.append(np.stack(stats,1))
    return np.stack(out,1)



def main():
    report=read('scan_power')
    assert report['draws']==COUNT and report['seed']==SEED
    sb,st=PD['strength']
    global RATIOS
    RATIOS=np.unique(np.r_[RATIOS,st/sb])
    h=response(PD,600)
    rng=np.random.default_rng(SEED)
    parts=[]
    for j in range(0,COUNT,8):
        a,b=scans(h,rng,8)
        y,z=[measure(a,b,n,j==0) for n in LENGTHS]
        parts.append((46*y+4*z)/50)
    scores=np.concatenate(parts)
    assert scores.shape==(COUNT,len(RATIOS),2,3) and np.isfinite(scores).all()
    table=report['points']
    assert len(RATIOS)==len(table)
    for i,ratio in enumerate(RATIOS):
        record=table[i]
        if np.isfinite(ratio):
            np.testing.assert_allclose(record['amplitude_ratio'],ratio)
        else:
            assert record['amplitude_ratio'] is None
        for p,key in enumerate(('before','scan_GSR')):
            values=scores[:,i,p]
            target=record[key]
            expected=[target[k]for k in ('matching','other','difference')]
            np.testing.assert_allclose(values.mean(0),expected,rtol=0,atol=2e-7)
            np.testing.assert_allclose(values[:,2].std(ddof=1)/np.sqrt(COUNT),
                                       target['mcse'],rtol=0,atol=2e-7)
        if ratio==0 or abs(ratio-10.48569)<1e-6 or abs(ratio-st/sb)<1e-6:
            print(round(ratio**2),np.round(scores[:,i].mean(0),3))
    print(len(table),'power settings, two scan lengths, 128 realizations each.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    main()
