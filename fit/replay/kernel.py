"""Compiled field, RK4 step, drive and readout functions from the PING study."""
import numpy as np
from numba import njit

N=82
DT=0.00025
PORT=5
GAIN=325.0
TAU=1./1.2400212043695926
M_LOCAL=270.0
A=np.array([100.0, 220.0, 100.0, 100.0, 220.0])
PRE=np.array([22750.0, -3630000.0, 325.0, 65000.0, -660000.0])
_V0P2=1.0
_V0PV=6.0
_RS=0.56
_RMAX=5.0

@njit(cache=True)
def _sig(v, v0):
    return _RMAX / (1.0 + np.exp(_RS * (v0 - v)))


@njit(cache=True)
def _biquad(coef, st, u):
    y = coef[0] * u + st[0]
    st[0] = coef[1] * u - coef[3] * y + st[1]
    st[1] = coef[2] * u - coef[4] * y
    return y

biquad=_biquad

@njit(cache=True)
def _ramp(t, t0, t1):
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    return 0.5 * (1.0 - np.cos(np.pi * (t - t0) / (t1 - t0)))

ramp=_ramp

@njit(cache=True)
def _rates(X, uf, out):
    """Sender rates S(x0 + x2 + x4 + uf) (network_compare._sender with the field term)."""
    for j in range(X.shape[0]):
        out[j] = _sig(X[j, 0] + X[j, 2] + X[j, 4] + uf[j], _V0P2)


def butter2_lowpass(fc_hz, dt_s):
    """Two-pole Butterworth low-pass, bilinear transform with prewarping at the integration step
    (physical time). Returns (b0, b1, b2, a1, a2) for y = b0 x + s1, s1' = b1 x - a1 y + s2,
    s2' = b2 x - a2 y (direct form II transposed)."""
    K = np.tan(np.pi * fc_hz * dt_s)
    q = np.sqrt(2.0)
    norm = 1.0 / (1.0 + q * K + K * K)
    b0 = K * K * norm
    return np.array([b0, 2 * b0, b0, 2 * (K * K - 1) * norm, (1 - q * K + K * K) * norm])


def filter_init(coef, u0):
    """Steady-state DF2T states for a constant input u0 (output u0)."""
    b0, b1, b2, a1, a2 = coef
    return np.array([u0 * (1 - b0), u0 * (b2 - a2)])


def noise_stream(key, N):
    return np.random.Generator(np.random.PCG64(int(key)))


@njit(cache=True)
def coupling(w,y,v):
    """W is stored by columns. Each pass adds one sender to all 82 receivers."""
    for i in range(N):
        v[i]=0.
    for j in range(N):
        f=y[j]
        for i in range(N):
            v[i]+=f*w[j,i]


@njit(cache=True)
def field(x,u,m,g,w,shift,alpha,r1,ri,y,v,d):
    for i in range(N):
        q=x[0,i]+x[2,i]+x[4,i]
        r1[i]=_sig(q+alpha*shift[i],_V0P2)
        ri[i]=_sig(x[6,i]+x[8,i],_V0PV)
        y[i]=r1[i]-m
    coupling(w,y,v)
    for k in range(5):
        presynaptic=r1 if k==0 or k==3 else (u if k==2 else ri)
        for i in range(N):
            d[2*k,i]=x[2*k+1,i]/TAU
            f=PRE[k]*presynaptic[i]-2.*A[k]*x[2*k+1,i]-A[k]**2*x[2*k,i]
            d[2*k+1,i]=f/TAU
    for i in range(N):
        d[PORT,i]+=GAIN*g*v[i]/TAU


@njit(cache=True)
def advance(out,x,h,d):
    for k in range(10):
        for i in range(N):
            out[k,i]=x[k,i]+h*d[k,i]


@njit(cache=True)
def span(x,p,g,m,w,shift,tabs,t0,t1,sig,dw,coef,fr,fx,dt=DT):
    steps=dw.shape[0]
    t2=dt*.5
    t6=dt/6.
    tmp,a,b,c,d=[np.empty_like(x) for _ in range(5)]
    r1,ri,y,v,u=[np.empty(N) for _ in range(5)]
    raw=np.empty((N,steps))
    stride=round(.0005/dt)
    r=np.empty((N,steps//stride))
    xi=np.empty_like(r)
    for n in range(steps):
        t=tabs+n*dt
        al=ramp(t,t0,t1)
        mid=ramp(t+t2,t0,t1)
        end=ramp(t+dt,t0,t1)
        for i in range(N):
            u[i]=p[i]+sig*dw[n,i]/dt
        field(x,u,m,g,w,shift,al,r1,ri,y,v,a)
        advance(tmp,x,t2,a)
        field(tmp,u,m,g,w,shift,mid,r1,ri,y,v,b)
        advance(tmp,x,t2,b)
        field(tmp,u,m,g,w,shift,mid,r1,ri,y,v,c)
        advance(tmp,x,dt,c)
        field(tmp,u,m,g,w,shift,end,r1,ri,y,v,d)
        for k in range(10):
            for i in range(N):
                x[k,i]+=t6*(a[k,i]+2.*b[k,i]+2.*c[k,i]+d[k,i])
        for i in range(N):
            r1[i]=_sig(x[0,i]+x[2,i]+x[4,i]+end*shift[i],_V0P2)
            raw[i,n]=r1[i]
            last=biquad(coef,fr[i],r1[i])
            noise=biquad(coef,fx[i],sig*dw[n,i]/dt)
            if (n+1)%stride==0:
                r[i,n//stride]=last
                xi[i,n//stride]=noise
    return raw,r,xi


def drive(r, p, W, G, m, xi=None):
    """Connected arm: X = 270 r + p + xi + G W (r - m) for rates r (N x T); p (N,), m scalar or (N,)."""
    m = np.broadcast_to(np.asarray(m, float), (r.shape[0],))
    X = M_LOCAL * r + np.asarray(p, float)[:, None] + G * (W @ (r - m[:, None]))
    if xi is not None:
        X = X + xi
    return X


@njit(cache=True)
def _bold_stream(Xb, c, wprev, state, Phi, Pa, Pb, C, dt, k0, per, ysel):
    """hemodynamics._lin on w = X - c, one block of 0.5-ms samples (global index k0 onward), carrying each parcel's state and
    last input; stores the observation at global samples k with (k + 1) % per == 0 into ysel[:, (k + 1) // per - 1]."""
    Nn, n = Xb.shape
    xn = np.empty(4)
    for i in range(Nn):
        x0 = state[i, 0]; x1 = state[i, 1]; x2 = state[i, 2]; x3 = state[i, 3]; wp = wprev[i]
        for j in range(n):
            k = k0 + j; w = Xb[i, j] - c[i]
            if k > 0:
                b = (w - wp) / dt
                for r in range(4):
                    acc = Pa[r] * wp + Pb[r] * b
                    acc += Phi[r, 0] * x0
                    acc += Phi[r, 1] * x1
                    acc += Phi[r, 2] * x2
                    acc += Phi[r, 3] * x3
                    xn[r] = acc
                x0 = xn[0]; x1 = xn[1]; x2 = xn[2]; x3 = xn[3]
            if (k + 1) % per == 0:
                ysel[i, (k + 1) // per - 1] = C[0] * x0 + C[1] * x1 + C[2] * x2 + C[3] * x3
            wp = w
        state[i, 0] = x0; state[i, 1] = x1; state[i, 2] = x2; state[i, 3] = x3; wprev[i] = wp
