"""Bounded isolated-node dose screen, using the exact constant-plateau translation.
No network integration; no direct field term in the BOLD observation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CODE=ROOT/'manuscript/code/ping'
sys.path.insert(0,str(CODE))
import nodes,normal_form as nf,r1_core as rc,sl_compare as sl
TARGET=25
DOSES=[-1.,-.5,-.25,-.1,0.,.1,.25,.5,1.]
PREVIOUS=ROOT/'notes/2026-11-27_kaiti_tdcs_plan/polarization_calibration.json'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()

def moments(t,r,lo,hi):
 tt=np.r_[lo,t[(t>lo)&(t<hi)],hi];rr=np.interp(tt,t,r)
 mean=np.trapezoid(rr,tt)/(hi-lo)
 rms=np.sqrt(max(0.,np.trapezoid((rr-mean)**2,tt)/(hi-lo)))
 return dict(mean=float(mean),rms=float(rms),minimum=float(rr.min()),maximum=float(rr.max()))

def stats(inp,u,xh,cubic,dt=.0001,amplitude_factor=1.):
 gain=float(nodes.NMM1_a[2]/(nodes.NMM1_A[2]*nodes.NMM1_C[2]));eff=inp+gain*u
 eq=nf.equilibrium(nodes.NMM1,eff,xh);mode=nf.critical_modes(nodes.NMM1,eff,eq)
 growth=float(mode['lam'].real);radius=np.sqrt(max(abs(growth),.5)/(-cubic.real))
 x=eq+2*mode['q'].real*radius*amplitude_factor
 # A prescribed finite perturbation is integrated in both stable and unstable cases.
 # This checks the attained state, not all possible basins.
 burn_s=max(12.,24/abs(growth));burn_steps=int(np.ceil(burn_s/dt))
 _,status=sl.rk4_record(1,x,eff,dt,burn_steps,burn_steps);assert status==0
 every=max(1,int(round(.0002/dt)));n=int(round(8./dt))
 X,status=sl.rk4_record(1,x,eff,dt,n,every);assert status==0
 t=np.arange(len(X))*dt*every;r=sl.rate_of(nodes.NMM1,X)
 pv=nodes.sigmoid(X[:,6]+X[:,8],nodes.V0_PV)
 assert np.all(np.isfinite(X)) and min(r.min(),pv.min())>=0 and max(r.max(),pv.max())<=nodes.R_MAX
 base=dict(u_mv=u,effective_input_per_s=eff,linear_growth_per_s=float(rc.K*growth),linear_frequency_hz=float(rc.K*mode['lam'].imag/(2*np.pi)),
           remaining_spectrum_max_real_per_s=float(rc.K*mode['rest']),equilibrium_rate_per_s=float(nodes.nmm1_rate_P2(eq)),
           equilibrium_residual=float(np.max(np.abs(nodes.nmm1_rhs(eq,eff)))),dt_unaccelerated_s=dt,dt_physical_s=dt/rc.K,
           burn_physical_s=burn_steps*dt/rc.K,record_physical_s=t[-1]/rc.K,pyr_min=float(r.min()),pyr_max=float(r.max()),
           pv_min=float(pv.min()),pv_max=float(pv.max()),physical_bounds_pass=True,initial_amplitude_factor=amplitude_factor)
 if growth>0:
  # Physical firing-rate upward crossings, interpolated linearly at its record mean.
  center=float(r.mean());ii=np.flatnonzero((r[:-1]<center)&(r[1:]>=center));tc=t[ii]+(center-r[ii])*(t[ii+1]-t[ii])/(r[ii+1]-r[ii])
  assert len(tc)>100
  split=len(tc)//2
  full=moments(t,r,tc[0],tc[-1]);first=moments(t,r,tc[0],tc[split]);last=moments(t,r,tc[split],tc[-1])
  f=rc.K*(len(tc)-1)/(tc[-1]-tc[0]);f1=rc.K*split/(tc[split]-tc[0]);f2=rc.K*(len(tc)-1-split)/(tc[-1]-tc[split])
  base.update(state='limit_cycle_from_prescribed_initial_state',cycle_frequency_hz=float(f),measured_cycles=len(tc)-1,
              rate_mean_per_s=full['mean'],rate_rms_per_s=full['rms'],rate_cycle_min_per_s=full['minimum'],rate_cycle_max_per_s=full['maximum'],
              half_record_frequency_difference_hz=float(abs(f2-f1)),half_record_rms_relative_difference=float(abs(last['rms']/first['rms']-1)),
              half_record_mean_difference_per_s=float(abs(last['mean']-first['mean'])),final_state_distance_to_equilibrium=float(np.linalg.norm(X[-1]-eq)))
 else:
  first=moments(t,r,0,4);last=moments(t,r,4,8)
  err=float(np.max(np.abs(X[-1]-eq))); rateeq=float(nodes.nmm1_rate_P2(eq))
  base.update(state='stable_equilibrium_from_prescribed_initial_state',cycle_frequency_hz=None,rate_mean_per_s=last['mean'],rate_rms_per_s=last['rms'],
              rate_cycle_min_per_s=None,rate_cycle_max_per_s=None,
              residual_rms_first_per_s=first['rms'],residual_rms_last_per_s=last['rms'],
              final_state_max_abs_error_to_equilibrium=err,late_rate_mean_error_per_s=abs(last['mean']-rateeq),
              equilibrium_convergence_pass=bool(err<1e-5 and last['rms']<1e-7))
  assert base['equilibrium_convergence_pass'],base
 return base

def main():
 start=time.time();old=json.loads(PREVIOUS.read_text());net=rc.network()
 assert net['labels'][TARGET]=='L_rostralmiddlefrontal'
 ih,xh,*_=nf.hopf(nodes.NMM1,353.,356.);cubic=nf.normal_form(nodes.NMM1,ih,xh)['c1']
 gain=nodes.NMM1_a[2]/(nodes.NMM1_A[2]*nodes.NMM1_C[2]);sources={str(PREVIOUS.relative_to(ROOT)):sha(PREVIOUS)}
 for p in [Path(__file__),CODE/'nodes.py',CODE/'normal_form.py',CODE/'r1_core.py',CODE/'sl_compare.py',CODE/'sampler_nb.py']:
  sources[str(p.relative_to(ROOT))]=sha(p)
 out=dict(target=TARGET,label=net['labels'][TARGET],doses_mv=DOSES,acceleration=rc.K,hopf_input_per_s=ih,input_shift_per_mV_per_s=gain,
          scope='Isolated deterministic node at tonic or frozen native mean input, no incoming fluctuations/noise. A constant coordinate translation is exact for the neural field but is not a BOLD input or a ramp identity. No network trajectories.',
          backgrounds=[],step_checks=[],initial_amplitude_checks=[],field_translation_checks=[],path_hopf_proximity=old['path_hopf_proximity'],sources=sources)
 for br,info in old['branches'].items():
  folder='2026-10-22_klaus_comp' if br=='plus' else '2026-10-23_klaus_noiseens';cid=info['case']
  cp=ROOT/'notes'/folder/'cases'/(cid+'.json');ap=ROOT/'notes'/folder/'records'/(cid+'.npz');sp=ap.with_suffix('.json')
  c=json.loads(cp.read_text());side=json.loads(sp.read_text());assert sha(ap)==side['npz_sha256']
  pp=c['I']+c['beta']*net['rho'];assert hashlib.sha256(np.ascontiguousarray(pp).tobytes()).hexdigest()==c['p_sha']
  with np.load(ap) as a:mean=float(a['delivered_mean'][2,TARGET])
  for p in [cp,ap,sp]:sources[str(p.relative_to(ROOT))]=sha(p)
  for label,inp in [('tonic_only',float(pp[TARGET])),('frozen_native_mean',mean)]:
   rows=[]
   for u in DOSES:
    row=stats(inp,u,xh,cubic);rows.append(row)
    print(br,label,u,row['state'],row['linear_growth_per_s'],row['cycle_frequency_hz'],row['rate_rms_per_s'],flush=True)
   baseline=next(r for r in rows if r['u_mv']==0)
   for row in rows:
    row['cycle_frequency_change_hz']=None if row['cycle_frequency_hz'] is None or baseline['cycle_frequency_hz'] is None else row['cycle_frequency_hz']-baseline['cycle_frequency_hz']
   out['backgrounds'].append(dict(branch=br,background=label,input_per_s=inp,hopf_offset_mv=float((ih-inp)/gain),rows=rows))
   # New extremes and the near-threshold negative arm: timestep verification.
   for u in [-1.,-.25,1.]:
    primary=next(r for r in rows if r['u_mv']==u);fine=stats(inp,u,xh,cubic,dt=.00005)
    df=None if primary['cycle_frequency_hz'] is None else abs(primary['cycle_frequency_hz']-fine['cycle_frequency_hz'])
    dm=abs(primary['rate_mean_per_s']-fine['rate_mean_per_s']);dr=abs(primary['rate_rms_per_s']-fine['rate_rms_per_s'])
    assert (df is None or df<1e-4) and dm<1e-6 and dr<1e-6
    out['step_checks'].append(dict(branch=br,background=label,u_mv=u,frequency_error_hz=df,mean_rate_error_per_s=dm,rate_rms_error_per_s=dr,pass_=True))
   # Amplitude convergence at the large positive offset, not a global-basin proof.
   primary=next(r for r in rows if r['u_mv']==1.);other=stats(inp,1.,xh,cubic,amplitude_factor=.5)
   df=abs(primary['cycle_frequency_hz']-other['cycle_frequency_hz']);dr=abs(primary['rate_rms_per_s']/other['rate_rms_per_s']-1)
   assert df<1e-4 and dr<1e-5
   out['initial_amplitude_checks'].append(dict(branch=br,background=label,u_mv=1.,factors=[1.,.5],frequency_error_hz=df,rms_relative_error=dr,pass_=True))
   rng=np.random.default_rng(271127);eq0=nf.equilibrium(nodes.NMM1,inp,xh);err=0.
   for u in DOSES:
    for _ in range(2):
     x=eq0+rng.normal(size=10)*np.tile([.02,1.],5);v=nodes.nmm1_potentials(x)[0]
     dr=nodes.sigmoid(v+u,nodes.V0_P2)-nodes.sigmoid(v,nodes.V0_P2);rhs=nodes.nmm1_rhs(x,inp).copy()
     for j in (0,3):rhs[2*j+1]+=nodes.NMM1_a[j]*nodes.NMM1_A[j]*nodes.NMM1_C[j]*dr
     y=x.copy();y[4]+=u;err=max(err,float(np.max(np.abs(rhs-nodes.nmm1_rhs(y,inp+gain*u)))))
   assert err<1e-8
   out['field_translation_checks'].append(dict(branch=br,background=label,max_abs_rhs_error=err,pass_=True))
 # Check both IC/path proximity references against their source archives again.
 for r in out['path_hopf_proximity']['rows']:
  folder='2026-10-22_klaus_comp' if r['branch']=='plus' else '2026-10-23_klaus_noiseens';ap=ROOT/'notes'/folder/'records'/(r['case']+'.npz');sp=ap.with_suffix('.json')
  assert sha(ap)==json.loads(sp.read_text())['npz_sha256']
  with np.load(ap) as a:threshold=float((ih-a['delivered_mean'][2,TARGET])/gain)
  assert abs(threshold-r['local_hopf_offset_mv'])<1e-12
  for p in [ap,sp]:sources[str(p.relative_to(ROOT))]=sha(p)
 out['wall_s']=time.time()-start;out['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 (HERE/'local_screen.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print('done',out['wall_s'],out['peak_rss_bytes'],flush=True)

if __name__=='__main__':main()
