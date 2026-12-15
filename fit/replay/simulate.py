"""Replay PING at a fitted setting from the reference state, parameters and random keys."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

for var in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[var]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
from scipy.signal import resample_poly
import kernel as net
import hemodynamics as hd
from reproduce import digest, evaluate, read, near

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
DT=net.DT
STORE=.0005
N=net.N
BLOCK=round(1./DT)
T=4100
PER=200
EDGES=np.triu_indices(82,1)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view('uint8')).hexdigest()


def common(case):
    # Recreate the PCG64 stream in 82-column rows before selecting the source.
    # Mask all Fourier coefficients below 0.5 Hz over the full 4,100 s.
    g=np.random.Generator(np.random.PCG64(case['noise_key']))
    latent=np.empty(BLOCK*T)
    source=case['thalamic_indices'][0 if case['direction']=='LR' else 1]
    for k in range(0,len(latent),BLOCK):
        latent[k:k+BLOCK]=g.standard_normal((BLOCK,N))[:,source]
    z=np.fft.rfft(latent)
    z[np.fft.rfftfreq(len(latent),DT)<.5-1e-12]=0.
    return np.fft.irfft(z,n=len(latent))


def read_cases():
    for name,value in read(HERE/'manifest.json').items():
        assert Path(name).name==name and digest(HERE/name)==value,name
    with np.load(HERE/'initial.npz',allow_pickle=False) as archive:
        data={k:archive[k] for k in archive.files}
    from receptors import prepare_tonic
    config=read(HERE/'cases.json')
    prepare_tonic(config['cases'], data)
    return config,data


def fc(signal):
    # Regress within each scan before applying the Hann taper.
    def one(x):
        n=len(x)
        x=x-x.mean(0)
        global_signal=x.mean(1)
        slope=(global_signal@x)/(global_signal@global_signal)
        adjusted=x-global_signal[:,None]*slope[None,:]
        f=np.fft.rfftfreq(n,.6)
        indices=(f>=.01)&(f<=.1)
        def band(a):
            y=np.fft.rfft(a*np.hanning(n)[:,None],axis=0)[indices]
            y=y/np.linalg.norm(y,axis=0)
            return (y.conj().T@y).real[EDGES]
        return np.stack((band(x),band(adjusted)))
    sample=resample_poly(signal.T,1,6,padtype='line',axis=0)
    times=(np.arange(T*10)+1)*.1
    def scan(mid,n):
        start=np.searchsorted(times[::6],mid-.3*n)
        return one(sample[start:start+n])
    return np.mean([[scan(mid,n) for n in (695,795)] for mid in (2350,2850,3350,3850)],axis=0)


class Hemodynamics:
    def __init__(self):
        self.model=hd._interval_maps(STORE)
        self.C=hd.linear_matrices()[2]
        self.prev=np.zeros(N)
        self.state=np.zeros((N,4))
        self.buffer=np.full((N,T*10),np.nan)
        self.total=np.zeros(N)
        self.count=0
        self.first=None
        self.lo=round(2100./STORE)-1
        self.hi=round(4100./STORE)-1

    def add(self,k,x):
        if self.first is None:
            self.first=x[:,0].copy()
        a,b=max(self.lo,k),min(self.hi,k+x.shape[1])
        if b>a:
            self.total+=x[:,a-k:b-k].sum(1)
            self.count+=b-a
        m,a,b=self.model
        net._bold_stream(np.ascontiguousarray(x),self.first,self.prev,self.state,
                         np.ascontiguousarray(m),a,b,self.C,STORE,k,PER,self.buffer)

    def bold(self):
        assert self.count==self.hi-self.lo
        step=hd.linear_exact(np.ones(round(T/STORE)),STORE)[PER-1::PER]
        mu=self.total/self.count
        assert np.isfinite(self.buffer).all() and min(mu)>0.
        return (self.buffer+(self.first-mu)[:,None]*step)/mu[:,None]


def forward(config,data,name,short=False):
    rec=config['cases'][name]
    point=rec['setting']
    p=data[name+'_p']
    x=data[name+'_x0'].T.copy()
    w=data['W']
    np.testing.assert_array_equal(w,w.T)
    expected=data[name+'_test_rows']
    if short:
        shared=expected
    else:
        shared=common(rec)
        print(name,'matched fast input',sha(shared)==rec['input_sha256'],flush=True)
        near(shared[:len(expected)],expected,2.e-11)
    rng=net.noise_stream(rec['noise_key']+50000,N)
    coef=net.butter2_lowpass(5.,DT)
    rinit=np.empty(N)
    net._rates(x.T,np.zeros(N),rinit)
    fr=np.array([net.filter_init(coef,v) for v in rinit])
    fx=np.zeros_like(fr)
    weights=np.ascontiguousarray(w.T)
    sig=point['sigma']
    ratio=point['background']/sig
    L,R=rec['thalamic_indices']
    gain,ref=point['G'],rec['m']
    obs=Hemodynamics()
    for i in range(len(shared)//BLOCK):
        t=slice(i*BLOCK,(i+1)*BLOCK)
        inc=np.zeros((BLOCK,N))
        if ratio:
            inc[:]=ratio*rng.standard_normal(inc.shape)
        inc[:,L]+=shared[t]
        inc[:,R]+=shared[t]
        _,r,xi=net.span(x,p,gain,ref,weights,np.zeros(N),float(i),400.,600.,sig,
                        inc*np.sqrt(DT),coef,fr,fx,DT)
        drive=net.drive(r,p,w,gain,ref,xi)
        obs.add(i*BLOCK//2,drive)
        if i==0:
            near(x,data[name+'_test_state'],1.e-6)
            near(obs.buffer[:,:10],data[name+'_test_observation'],2.e-8)
        if (i+1)%1000==0:
            print(name,i+1,'s completed',flush=True)
    if short:
        return
    b=obs.bold()
    full=fc(b)
    expected=data[name+'_fc']
    error=float(((full-expected)**2).mean()**.5)
    print(name,'BOLD bitwise',sha(b)==rec['bold_sha256'],'FC RMS difference',error,flush=True)
    return full


def run(which,paths,short=False,strict=False):
    stamp=time.monotonic()
    config,data=read_cases()
    for regime in which:
        curves=[]
        for index in paths:
            name=regime+'_'+str(index)
            new=forward(config,data,name,short)
            if short:
                continue
            if strict:
                near(new,data[name+'_fc'],2.e-10)
            curves.append(new)
        if not short and len(paths)==6:
            for role,w in config['short'].items():
                avg=np.mean(curves,axis=0)
                c=evaluate(w*avg[0]+(1-w)*avg[1],data[role])
                print(regime,role,'concordance',c['concordance'],'averaged concordance',c['concordance'].mean())
    print('Elapsed',round(time.monotonic()-stamp,1),'s')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model',choices=['cycle','damped','both'])
    cli.add_argument('--path',type=int,choices=range(6))
    cli.add_argument('--smoke',action='store_true',help='Use the archived first second of the masked waveform')
    cli.add_argument('--strict',action='store_true',help='Require agreement with the FC matrices on the original platform')
    args=cli.parse_args()
    run(['cycle','damped'] if args.model=='both' else [args.model],
        range(6) if args.path is None else [args.path],args.smoke,args.strict)
