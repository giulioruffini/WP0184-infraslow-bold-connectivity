"""Independent saved-data audit of the completed carrier-rejection block."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'manuscript/code/ping'))
import r1_stage3 as s3

OUT = Path(__file__).parent
BLOCK = ROOT / 'notes/2026-10-22_klaus_beat'
W = s3.setup()['net']['W']
iu = np.triu_indices(82, 1)
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for x in iter(lambda:f.read(4*1024**2), b''): h.update(x)
    return h.hexdigest()
def corr(x,y):
    x=x-x.mean(); y=y-y.mean()
    return float(x@y / np.sqrt((x@x)*(y@y)))
def fc(A):
    K=A.real@A.real.T + A.imag@A.imag.T
    return K/np.sqrt(np.diag(K)[:,None]*np.diag(K)[None,:])
def quant(x): return np.percentile(x,[25,50,75]).tolist()
def isofft(x,t,lo,hi):
    y=x[:,(t>=lo)&(t<hi)]; n=y.shape[1]; h=np.hanning(n)
    F=np.fft.rfft((y-y.mean(1,keepdims=True))*h,axis=1)
    f=np.fft.rfftfreq(n,float(t[1]-t[0])); mk=(f>=.01)&(f<.1)
    return F[:,mk], 2/(n*np.sum(h*h))

ledger=json.loads((BLOCK/'ledger.json').read_text())['rows']
done=[r for r in ledger if r['kind']=='job_done']
closed=[r for r in ledger if r['kind']=='block_done'][-1]
assert len(done)==6 and closed.get('stopped') is None
out={'release':'ecd6fba','jobs_done':len(done),'wall_s':closed['wall_s'],
     'max_rss_gb':max(r['rss_monitor_max_gb'] for r in done), 'records':{}, 'contrasts':{},'fc_audit':{}}
Z={}
for ic in (1402,1401):
    for arm in ('lbase','lallp','lnotch'):
        cid=f's3b_q2b{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms'
        p=BLOCK/'records'/(cid+'.npz'); result=json.loads((BLOCK/'results'/(cid+'.json')).read_text())
        assert sha(p)==result['npz_sha256']
        dp=ROOT/result['demod']['file']; assert sha(dp)==result['demod']['sha256']
        z=np.load(p); Z[(ic,arm)]=z
        d=np.load(dp); a=d['a']; c=d['c']; s=d['s']; sc=d['sC']; t=d['t']; proxy=(a*c.conj()).imag
        row={'archive_hash_ok':True,'demod_hash_ok':True,'windows':[]}
        if arm=='lbase':
            prev=np.load(ROOT/f'notes/2026-10-22_klaus_comp/records/s3b_q2clpass_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz')
            row['replay_differing']=[k for k in prev.files if k in z.files and not np.array_equal(z[k],prev[k],equal_nan=True)]
            assert row['replay_differing']==['q_final','fast_bandpow'] or set(row['replay_differing'])=={'q_final','fast_bandpow'}
            assert np.array_equal(z['q_final'][:,:4],prev['q_final'])
            assert np.array_equal(z['fast_bandpow'][:,:,:5],prev['fast_bandpow'])
        Fs=[]; Fp=[]
        for w,(lo,hi) in enumerate(((1002,1998),(2002,2998))):
            S,scale=isofft(s,t,lo,hi); P,_=isofft(proxy,t,lo,hi); X,_=isofft(270*s+sc,t,lo,hi)
            ps=np.sum(abs(S)**2,axis=1)*scale; px=np.sum(abs(X)**2,axis=1)*scale
            cross=np.sum(P.conj()*S,axis=1)/np.sqrt(np.sum(abs(P)**2,axis=1)*np.sum(abs(S)**2,axis=1))
            assert np.max(abs(ps/z['beat_iso_s'][w]-1))<1e-10
            assert np.max(abs(px/z['beat_iso_x'][w]-1))<1e-10
            assert np.max(abs(abs(cross)-z['beat_coh_imp_s'][w]))<1e-10
            Fs.append(S); Fp.append(P)
            # Exact drive covariance split on original production coefficients.
            L=270*z['coef'][0,w,0]; D=z['coef'][1,w,0]; C=D-L
            K=(D.real@D.real.T+D.imag@D.imag.T); den=np.sqrt(np.outer(np.diag(K),np.diag(K)))
            LL=(L.real@L.real.T+L.imag@L.imag.T)/den
            total=K/den; incoming=total-LL
            row['windows'].append(dict(iso_s=float(np.median(ps)),iso_x=float(np.median(px)),
                beat_cross_abs=quant(abs(cross)),beat_cross_phase_deg=quant(np.angle(cross,deg=True)),
                drive_fc_sc=corr(total[iu],W[iu]),bold_fc_sc=corr(fc(z['coef'][2,w,0])[iu],W[iu]),
                rate_fc_sc=corr(fc(z['coef'][0,w,0])[iu],W[iu]),
                drive_fc_bold_fc=corr(total[iu],fc(z['coef'][2,w,0])[iu]),
                incoming_terms_projection=float(incoming[iu]@total[iu]/(total[iu]@total[iu])),
                incoming_terms_sc=corr(incoming[iu],W[iu]),
                rate_prod_demod_ratio=quant(z['bandpow'][w,0,1]/ps)))
        # One complex gain fitted on window 1, evaluated on window 2. This is
        # descriptive prediction; it is not a causal fraction or a new simulation.
        h=np.sum(Fp[0].conj()*Fs[0],axis=1)/np.sum(abs(Fp[0])**2,axis=1)
        err=np.sum(abs(Fs[1]-h[:,None]*Fp[1])**2,axis=1)/np.sum(abs(Fs[1])**2,axis=1)
        row['heldout_beat_prediction_1_minus_relative_squared_error']=quant(1-err)
        out['records'][f'{arm}_ic{ic}']=row
        del a,c,s,sc,t,proxy,d
    n=Z[(ic,'lnotch')]; control=Z[(ic,'lallp')]
    for w in range(2):
        out['contrasts'][f'ic{ic}_w{w+1}']={k:quant(np.log10(n[k][w]/control[k][w])) for k in ('beat_pc','beat_pa','beat_iso_s','beat_iso_x')}
        out['contrasts'][f'ic{ic}_w{w+1}']['bold']=quant(np.log10(n['power'][2,w,0]/control['power'][2,w,0]))

# Recompute every new FC comparison using real/imag covariance separately.
report=json.loads((ROOT/'notes/2026-10-22_klaus_fcpreserve/fcpreserve.json').read_text())
errors=[]; count=0
for pair in report['pairs']:
    if not pair['family'].startswith('Beating block'): continue
    z=np.load(ROOT/pair['test']); ref=np.load(ROOT/pair['native'])
    for k,signal in enumerate(('rate','drive','BOLD','envelope')):
        for w,row in enumerate(pair['rows'][signal]):
            A=z['env_coef'][w] if k==3 else z['coef'][k,w,0]
            B=ref['env_coef'][w] if k==3 else ref['coef'][k,w,0]
            f=fc(A)[iu]; g=fc(B)[iu]
            vals=dict(r_native=corr(f,g),rmse_native=float(np.sqrt(np.mean((f-g)**2))),fc_mean=float(f.mean()),r_sc=corr(f,W[iu]))
            errors.extend(abs(vals[q]-row[q]) for q in vals); count+=1
out['fc_audit']=dict(rows=count,max_abs_error=max(errors))
assert max(errors)<1e-10
(OUT/'results_audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
for name,r in out['records'].items():
    print(name,'heldout',r['heldout_beat_prediction_1_minus_relative_squared_error'],
          'C projection',[w['incoming_terms_projection'] for w in r['windows']],
          'drive-bold',[w['drive_fc_bold_fc'] for w in r['windows']])
