"""Reproduce the controls in Sections S9, S11 and S14 with Python and NumPy."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
SAME = np.eye(34, dtype=bool)
N = 82


def read(name):
    return json.loads((HERE/(name+'.json')).read_text(encoding='utf-8'))


def compare(x, y, tol=2e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=tol)


def response(pd, grid):
    """Solve each local linear response, then close the interparcel loop."""
    eye = np.eye(N)
    g = pd['G'] * pd['W']
    aloc, jac, drive = pd['A'], pd['Jl'], pd['input_vector']
    def one(f):
        M = 2j*np.pi*f*np.eye(len(drive)) - jac
        v = np.linalg.solve(M, drive)
        h = (aloc*v).sum(axis=1)
        U = np.linalg.inv(eye-g*h)
        return (eye+(270*eye+g)@(h[:,None]*U))/pd['muX'][:,None]
    H = np.stack([one(f) for f in pd['freq'+str(grid)]])
    H *= pd['gain'+str(grid)][:,None,None]
    compare(H[[0,len(H)//2,-1]],pd['sample'+str(grid)])
    return H


def paired(block):
    x = block[...,SAME].mean(-1)
    y = block[...,~SAME].mean(-1)
    return np.stack((x,y,x-y),axis=-1)


def stationary():
    pd = dict(np.load(HERE/'response.npz',allow_pickle=False))
    eta = pd['thalami']
    names = pd['labels'].tolist()
    assert [names[i] for i in eta]==['Lthal','Rthal']
    assert all(names[i+34]=='R_'+names[i][2:] for i in range(34))
    def covariance(n):
        H = response(pd,n)
        x,w = np.polynomial.legendre.leggauss(n)
        compare(pd['freq'+str(n)],.055+.045*x)
        H *= np.sqrt(.09*w[:,None,None])
        def energy(z):
            return (z@z.conj().transpose(0,2,1)).real.sum(0)
        return energy(H),energy(H[:,:,eta].sum(2,keepdims=True))
    B, T = covariance(36)
    compare(covariance(18), (B,T),1.e-13)
    def score(p):
        C = B+p*T if np.isfinite(p) else T
        sd = np.sqrt(np.diag(C))
        return paired(C[:34,34:68]/sd[:34,None]/sd[None,34:68])
    target = read('broadband')['power_scan']
    model = read('common_pattern')
    expected = target['before']
    peak = expected['best_psd_ratio']
    grid = np.logspace(-10,14,2401)
    values = np.asarray([score(p)[-1] for p in grid])
    compare(values.max(),expected['max_grid_value'])
    assert abs(np.log10(peak/grid[values.argmax()])) < .01
    b,t = pd['strength']
    for name,p in [('off',0.),('best',peak),('reference',(t/b)**2),('shared_alone',np.inf)]:
        row=expected['rows'][name]
        compare(score(p),[row[k] for k in ('matching','other','difference')])
    lam, modes = np.linalg.eigh(T[:68,:68])
    common = np.sqrt(lam[-1])*modes[:,-1]
    assert np.all(common*common[0]>0)
    compare(lam[-1]/lam.sum(),model['common_only_leading_variance_share'])
    u = np.sqrt(peak)*common/np.sqrt(np.diag(B+peak*T)[:68])
    contribution = np.cov(u[:34],u[34:])[0,1]
    compare(contribution,model['cases']['best']['matched_loading_covariance'])
    print('Shared broadband input, peak power ratio and preference before GSR',
          round(peak),np.round(score(peak),3),'common contribution',round(contribution,3))


def regress(signals):
    # Regress within the band using the real inner product of the Fourier amplitudes.
    x=np.concatenate([signals.real,signals.imag],axis=2)
    g=x.mean(1,keepdims=True)
    y=x-g*((x*g).sum(2,keepdims=True)/(g*g).sum(2,keepdims=True))
    v=y/np.linalg.norm(y,axis=2,keepdims=True)
    return paired(v[:,:34]@v[:,34:68].transpose(0,2,1))


def bilateral():
    panel = read('homotopy')
    network = read('model_comparison')['regimes']
    data = dict(np.load(HERE/'bilateral.npz',allow_pickle=False))
    def power(name):
        return np.median(data[name+'_power'],axis=2).mean(axis=1)
    def pairs(name):
        # 6 starts x 2 lengths x 2 regressions x 34 left x 34 right.
        x=data[name+'_fc']
        assert x.shape==(6,2,2,34,34)
        return paired(np.average(x,weights=(46,4),axis=1))
    fields=('matching','other','difference')
    for regime in ('cycle','damped'):
        for family,cases in network[regime]['networks'].items():
            for case,row in cases.items():
                if case=='change_with_shared_by_start':
                    continue
                tag=regime+'_'+family+'_'+case
                ratio=power(tag)/power(regime+'_ping_'+case)
                compare(np.exp(np.log(ratio).mean()),row['power_relative_to_same_input_ping'])
                if family=='linear' and case=='shared':
                    assert np.all(ratio<1.e-12)
                    continue
                for j,pipe in enumerate(('before_GSR','scan_GSR')):
                    x=pairs(tag)[:,j]
                    compare(x.mean(0),[row[pipe][k]for k in fields])
                    compare(x[:,2],row[pipe]['difference_by_start'])
        for j,pipe in enumerate(('before_GSR','scan_GSR')):
            for arm,record in panel[regime][pipe].items():
                compare(pairs(regime+'_'+arm)[:,j].mean(0),[record[k]['mean'] for k in fields])
        target=panel[regime]['second_window_in_band_GSR']
        observed,drive,cortex,thalami,other=np.stack(
            [data[regime+'_sources_'+str(i)]for i in range(6)],axis=1)
        for label,components in [('ping_shared',observed),('shared_quadratic',drive+cortex+thalami+other),
            ('shared_only_quadratic_cortex',drive+cortex),('shared_only_quadratic_thalami',drive+thalami)]:
            x=regress(components).mean(0)
            compare(x,[target[label][k]['mean'] for k in fields])
            print(regime,label,'preference after in-band regression',round(x[-1],3))


def polarization():
    ref=read('reversals')
    with np.load(HERE/'polarization.npz',allow_pickle=False) as data:
        rows=data['rows']
        fc,power,local=data['fc'],data['power'],data['local']
        assert fc.shape==(4,3,8,81) and power.shape==(4,3,8,3)
        assert data['target'].item()==ref['target'] and len(set(data['labels']))==81
        assert data['target'].item() not in data['labels']
        np.testing.assert_array_equal(data['tonic'],[-1,0,1,2])
        np.testing.assert_array_equal(data['offset'],[0.,.5,-.5])
        np.testing.assert_array_equal(data['keys'],ref['starts'])
    assert rows.shape==(96,11)
    draws=np.random.default_rng(ref['bootstrap']['seed']).integers(0,8,(20000,8))
    def estimate(x,ratio):
        y=np.r_[x.mean(),np.quantile(x[draws].mean(1),[.025,.975])]
        return np.exp(y) if ratio else y
    def select(t,u):
        y=rows[(rows[:,0]==t)&(rows[:,1]==u)]
        np.testing.assert_array_equal(y[:,2],np.arange(8))
        compare(y[:,7:10].sum(1),y[:,10],1.e-14)
        return y
    # Each link is computed before averaging over the eight starts.
    for it,t in enumerate((-1,0,1,2)):
        for j,u in enumerate((0.,.5,-.5)):
            values=select(t,u)
            compare(fc[it,j].mean(1),values[:,4],2e-13)
            own,mean,_=power[it,j].T
            compare(own,values[:,6],1e-16)
            compare(own*(mean/power[it,0,:,1])**2,values[:,10],1e-16)
    d=(fc[:,1:]-fc[:,0:1]).mean(2)
    assert np.all(np.abs(d)>1e-10)
    np.testing.assert_array_equal((d>0).sum(-1),[[32,39],[56,34],[8,74],[55,25]])
    np.testing.assert_array_equal((d[2]*d[3]<0).sum(-1),[51,55])
    np.testing.assert_array_equal(((fc[2,1:]-fc[2,:1]).mean(-1)*
                                   (fc[3,1:]-fc[3,:1]).mean(-1)<0).sum(-1),[7,8])
    assert local.shape==(128,7)
    # Columns 3 to 6 give mean rate, infraslow rate power, BOLD power on the
    # zero-offset scale, and mean FC. The first three index T, offset and start.
    for t,u in local[::8,:2]:
        y=local[(local[:,0]==t)&(local[:,1]==u)]
        zero=local[(local[:,0]==t)&(local[:,1]==0)]
        np.testing.assert_array_equal(y[:,2],np.arange(8))
        if abs(u)!=.1:
            compare(y[:,4:7],select(t,u)[:,[3,10,4]],2e-14)
        if u!=0:
            assert np.all((y[:,3]-zero[:,3])*u>0)
        print(f'T={t:g}, polarization={u:g} mV. Rate {y[:,3].mean():.3f} /s, '
              f'infraslow rate power {1e6*estimate(np.log(y[:,4]),True)[0]:.3f} x 10^-6 /s^2, '
              f'infraslow BOLD SD {100*np.sqrt(estimate(np.log(y[:,5]),True)[0]):.4f}% of rest.')
    delta={}
    for record in ref['results']:
        t,u=record['tonic_equivalent_mV'],record['field_mV']
        a,z=select(t,u),select(t,0)
        for j,key in ((3,'rate'),(4,'FC'),(5,'gamma'),(6,'own'),(10,'bold')):
            x=a[:,j]-z[:,j] if j==4 else np.log(a[:,j]/z[:,j])
            delta[t,u,key]=x
            compare(estimate(x,j!=4),record[key])
        for j,key in enumerate(('local','inputs','cross','bold'),7):
            compare(estimate((a[:,j]-z[:,j])/z[:,10],False),record['additive_power_changes'][key])
    for row in ref['shifts']:
        t0,t1=row['tonic_pair']
        for field in ('rate','FC','bold','gamma','own'):
            a,z=[delta[t,row['field_mV'],field]for t in (t1,t0)]
            compare(estimate(a-z,field!='FC'),row[field]['ratio_of_ratios_or_difference_for_FC'])
            assert np.count_nonzero(a*z<0)==row[field]['opposite_signs']
    print('Polarization, 96 records and all sign changes checked.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions.')
    stationary()
    bilateral()
    polarization()
