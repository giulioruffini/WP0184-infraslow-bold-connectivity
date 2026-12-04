"""Analysis-only tDCS report; no simulation driver is imported or executed.

The adapter below reads reviewed legacy archives without importing simulation
drivers. Production admission validates the released queue, ledger, complete
identities, baseline pins and worker witnesses before calling compare.
See notes/2026-11-27_kaiti_tdcs_plan/analysis_spec.md.

    ../.venv/bin/python r1_tdcs_report.py --witness [--output /path/to/evidence.json]
    ../.venv/bin/python r1_tdcs_report.py --report BLOCK_DIR --release RELEASE --output report.json
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TARGET = 25
CLOSURE_TOL = 1e-9
OBS = ("rate", "drive", "BOLD")
OPTIONAL = ("cn_coef", "cn_power", "cn_flag", "cn_mu", "cn_status", "bold_component_coef",
            "rate_window", "f_cross", "carrier_status", "phase_valid", "kuramoto", "physical_ok",
            "counters", "nnegdeliv_total", "nneg_onset", "sender_delivered_min", "fast_bandpow",
            "drive_mean_window", "fixed_bold_mean_window", "mean_drive", "cn_mean",
            "sender_delivered_min_window", "stage_min_onset", "stage_min_retained", "stage_neg_onset", "stage_neg_retained",
            "car_f", "car_f_slope", "car_low", "car_rel", "car_valid", "car_kur_rel", "car_slips", "car_amp", "car_amp_cv", "car_plv_t",
            "inc_f", "inc_f_slope", "inc_low", "inc_rel", "blk_f", "blk_f_slope", "blk_low", "blk_rel", "blk_inc_f_t", "blk_inc_rel_t",
            "ridge_f", "ridge_p", "ridge_fwhm", "ridge_band", "tgt_spec", "field_u_mv", "target_b")
PRIMARY = ("coef", "power", "flag", "scale", "bold_mu", "bold_status")
WITNESSES = ("archive_identity", "component_closure", "fixed_normalization", "bypass", "delivery")
CASE_VARY = {"id", "variant", "variant_desc", "id_prefix", "block", "release", "spec", "spec_notes", "task", "filter", "field", "carrier", "native_reference", "branch", "demod", "fast_measurement"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    """JSON-safe output: unavailable numerical quantities become explicit nulls."""
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, complex):
        return dict(real=value.real,imag=value.imag) if np.isfinite(value) else None
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 2 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return None
    aa, bb = a-a.mean(), b-b.mean()
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12: return None
    if np.array_equal(a, b): return 1.0
    return float(np.dot(aa, bb)/np.sqrt(np.dot(aa, aa)*np.dot(bb, bb)))


def distribution(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if not a.size: return dict(n=0, median=None, q1=None, q3=None, min=None, max=None)
    return dict(n=int(a.size), median=float(np.median(a)), q1=float(np.percentile(a,25)),
                q3=float(np.percentile(a,75)), min=float(a.min()), max=float(a.max()))


def fc(A):
    """Signed band FC; no zero-filling of undefined nodes."""
    A = np.asarray(A)
    K = np.real(A @ A.conj().T)
    d = np.diag(K)
    valid = np.all(np.isfinite(A), axis=1) & np.isfinite(d) & (d > 0)
    F = np.full(K.shape, np.nan)
    ix = np.flatnonzero(valid)
    F[np.ix_(ix,ix)] = K[np.ix_(ix,ix)] / np.sqrt(d[ix,None]*d[None,ix])
    return F, valid


def pattern_pair(a, b, structural):
    if len(a) == 0:
        return dict(edges=0, r_native=None, rmse_native=None, mean=None, native_mean=None,
                    mean_change=None, r_sc=None, native_r_sc=None, edge_sd=None, native_edge_sd=None)
    return dict(edges=len(a), r_native=correlation(a,b), rmse_native=float(np.sqrt(np.mean((a-b)**2))),
                mean=float(np.mean(a)), native_mean=float(np.mean(b)), mean_change=float(np.mean(a-b)),
                r_sc=correlation(a,structural), native_r_sc=correlation(b,structural),
                edge_sd=float(np.std(a)), native_edge_sd=float(np.std(b)))


def compare_signal(A, B, power, native_power, W, target=TARGET, flags=None, native_flags=None):
    """One observable/window, one common node mask for all FC comparisons."""
    if A.shape != B.shape or W.shape != (A.shape[0],A.shape[0]):
        raise ValueError("Coefficient grids or SC dimensions differ")
    F, valid = fc(A); Fn, vn = fc(B)
    common = valid & vn; nodes = np.flatnonzero(common)
    iu = np.triu_indices(nodes.size,1)
    ef, en = F[np.ix_(nodes,nodes)][iu], Fn[np.ix_(nodes,nodes)][iu]
    es = W[np.ix_(nodes,nodes)][iu]
    ratio = np.full(len(power),np.nan)
    pmask = np.isfinite(power) & np.isfinite(native_power) & (power >= 0) & (native_power > 0)
    ratio[pmask] = power[pmask]/native_power[pmask]
    out = dict(power=dict(per_region=power, native_per_region=native_power, ratio_per_region=ratio,
                          ratio_summary=distribution(ratio), target=float(power[target]),
                          native_target=float(native_power[target]), target_ratio=float(ratio[target])),
               FC=pattern_pair(ef,en,es), nodes=int(common.sum()), excluded_nodes=np.flatnonzero(~common),
               resolution=dict(test_flagged_nodes=None if flags is None else np.flatnonzero(flags),
                               native_flagged_nodes=None if native_flags is None else np.flatnonzero(native_flags),
                               note="Low-band flags are disclosed; they are not silently removed from the positive-variance FC mask."))
    out["FC"]["per_region_mean"] = np.array([np.mean(F[i,common & (np.arange(len(common)) != i)]) if common[i] and common.sum()>1 else np.nan for i in range(len(common))])
    out["FC"]["native_per_region_mean"] = np.array([np.mean(Fn[i,common & (np.arange(len(common)) != i)]) if common[i] and common.sum()>1 else np.nan for i in range(len(common))])
    if common[target]:
        peers = nodes[nodes != target]
        a,b = F[target,peers], Fn[target,peers]
        out["target_seed"] = dict(available=True, peer_nodes=peers, values=a, native_values=b, changes=a-b,
                                  **pattern_pair(a,b,W[target,peers]))
    else:
        out["target_seed"] = dict(available=False,reason="Target has undefined band variance in test or native",peer_nodes=[])
    return out


def adapt_legacy(arrays, case, provenance):
    """Canonical core view. Not production admission; no identity is inferred here."""
    A = np.asarray(arrays["coef"])[:,:,0]
    P = np.asarray(arrays["power"],float)[:,:,0].copy()
    flags = np.asarray(arrays["flag"],bool)[:,:,0]
    scale = np.asarray(arrays["scale"],float)[:,:,0]
    if A.ndim != 4 or A.shape[0] != 3 or P.shape != A.shape[:-1] or flags.shape != P.shape or scale.shape != A.shape[:2]:
        raise ValueError("Unexpected archived primary-band schema")
    mu = np.asarray(arrays["bold_mu"],float); status = np.asarray(arrays["bold_status"])
    if mu.shape != (A.shape[2],) or status.shape != mu.shape or not np.all(np.isin(status,(0,2))) or np.any((status==0)&(~np.isfinite(mu)|(mu<=0))):
        raise ValueError("Invalid mean-drive normalization")
    assessed=np.ones(P.shape,bool);assessed[2]=status[None,:]==0
    active_scale=np.any(assessed,axis=2)
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(P)) or np.any(P[assessed]<0) or not np.all(np.isfinite(scale)) or np.any(scale<0) or np.any(scale[active_scale]<=0):
        raise ValueError("Invalid primary coefficients, powers or scales")
    # r1_stage3.archive_auto uses -1 only where own BOLD is explicitly unassessed.
    if np.any(P[~assessed] != -1):
        raise ValueError("Unassessed own-BOLD power lacks its documented sentinel")
    expected = scale[:,:,None]*np.sum(abs(A)**2,axis=-1)
    if not np.allclose(P[assessed],expected[assessed],rtol=1e-10,atol=0):
        raise ValueError("Coefficient/power scale witness failed")
    P[~assessed]=np.nan
    return dict(coef=A,power=P,flags=flags,scale=scale,mu=mu,bold_status=status,case=case,provenance=provenance,
                arrays={k:np.asarray(v) for k,v in arrays.items() if k not in PRIMARY})


def load_reference(archive, expected_sha):
    """Pinned archive reader for development witnesses/reviewed references only."""
    p = Path(archive); actual = sha(p)
    if actual != expected_sha: raise ValueError("Archive SHA-256 mismatch")
    side = json.loads(p.with_suffix(".json").read_text())
    if side.get("npz_sha256") not in (None,expected_sha): raise ValueError("Sidecar/archive hash mismatch")
    with np.load(p,allow_pickle=False) as z:
        keys = PRIMARY+OPTIONAL
        data = {k:z[k] for k in keys if k in z.files}
    out=adapt_legacy(data,side["meta"]["case"],dict(archive=str(p),sha256=actual,
                        admission="Pinned reviewed-reference reader; not new production admission"))
    out["meta"]=side["meta"]
    if (out["case"].get("noise") or {}).get("sigma_input",0)>0:
        out["provenance"]["direct_noise_source"]=direct_noise_source(side,p)
    return out


def fixed_native_view(record, native, is_reference=False):
    """Use archived fixed normalization; never synthesize unavailable production data."""
    if is_reference:
        return record["coef"][2],record["power"][2],record["flags"][2],record["bold_status"]==0
    a=record["arrays"]
    names=("cn_coef","cn_power","cn_flag","cn_mu","cn_status")
    if not all(k in a for k in names): return None
    ok=np.asarray(a["cn_status"])==0
    if not np.array_equal(np.asarray(a["cn_mu"])[ok],native["mu"][ok]):
        raise ValueError("Fixed-normalization mean differs from pinned native mean")
    A,P,fl=np.asarray(a["cn_coef"]),np.asarray(a["cn_power"]),np.asarray(a["cn_flag"])
    if A.ndim==4: A,P,fl=A[:,0],P[:,0],fl[:,0]
    if A.shape != record["coef"][2].shape or P.shape != record["power"][2].shape or fl.shape != P.shape:
        raise ValueError("Unexpected fixed-normalization schema")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(P)) or np.any(P<0):
        raise ValueError("Invalid fixed-normalization arrays")
    exp=record["scale"][2,:,None]*np.sum(abs(A)**2,-1)
    if not np.allclose(P,exp,rtol=1e-10,atol=0): raise ValueError("Fixed power witness failed")
    return A,P,fl,ok


def component_summary(record):
    a=record["arrays"]
    if "bold_component_coef" not in a: return dict(available=False,reason="Component coefficients not saved")
    C=a["bold_component_coef"]; B=record["coef"][2]
    if C.ndim!=4 or C.shape[0] not in (2,3) or C.shape[1:] != B.shape or not np.all(np.isfinite(C)):
        raise ValueError("Invalid component coefficient schema")
    ok=record["bold_status"]==0
    if not np.any(ok):return dict(available=False,reason="No assessed own-BOLD normalization",unavailable_nodes=np.flatnonzero(~ok))
    norm=np.linalg.norm(B[:,ok])
    error=float(np.linalg.norm((C.sum(0)-B)[:,ok])/norm) if norm>0 else np.inf
    if not np.isfinite(error) or error>CLOSURE_TOL: raise ValueError("BOLD component closure failed")
    scale=record["scale"][2,:,None]
    names=("local","incoming","direct_noise")[:C.shape[0]]
    power={k:scale*np.sum(abs(C[i])**2,-1) for i,k in enumerate(names)}
    cross={f"{names[i]}__{names[j]}":2*scale*np.real(np.sum(C[i]*C[j].conj(),-1)) for i in range(len(names)) for j in range(i+1,len(names))}
    total=sum(power.values())+sum(cross.values())
    if not np.allclose(total[:,ok],record["power"][2][:,ok],rtol=1e-9,atol=1e-30): raise ValueError("Component power closure failed")
    for a in list(power.values())+list(cross.values()):a[:,~ok]=np.nan
    return dict(available=True,coefficient_relative_closure=error,power_per_region=power,signed_cross_power_per_region=cross,
                assessed_nodes=np.flatnonzero(ok),unavailable_nodes=np.flatnonzero(~ok),
                scope="Same-trajectory algebra under total normalization; cross terms retained; not causal fractions")


def gamma_summary(record,window,target=TARGET):
    a=record["arrays"]; out={}
    if "rate_window" in a:
        r=a["rate_window"][window]
        out["mean_rate_per_region"]=r[:,0];out["rate_rms_per_region"]=r[:,1]
        out["target_mean_rate"]=float(r[target,0]);out["target_rate_rms"]=float(r[target,1])
        out["observed_rate_min"]=float(r[:,2].min());out["observed_rate_max"]=float(r[:,3].max())
    if "f_cross" in a and "carrier_status" in a:
        ok=a["carrier_status"][window]==0; f=np.where(ok,a["f_cross"][window],np.nan)
        out.update(carrier_hz_per_region=f,carrier_assessed_nodes=np.flatnonzero(ok),target_carrier_hz=float(f[target]),
                   carrier_estimator="Archived production crossing estimator; failed statuses remain unavailable")
    if "kuramoto" in a:
        q=a["kuramoto"][window]
        out["kuramoto_all"]=float(q[0]) if np.isfinite(q[0]) and q[0]>=0 else None
        out["kuramoto_valid_subset"]=float(q[1]) if np.isfinite(q[1]) and q[1]>=0 else None
        out["phase_valid_nodes"]=np.flatnonzero(a["phase_valid"][window]) if "phase_valid" in a else None
        out["kuramoto_scope"]="Unpolarized-chart modal-phase diagnostic from zp; not raw-rate demodulation synchrony or a physical amplitude under the field shift."
    for name in ("physical_ok","counters","nnegdeliv_total","nneg_onset","sender_delivered_min",
                 "sender_delivered_min_window","stage_min_onset","stage_min_retained","stage_neg_onset","stage_neg_retained"):
        if name in a: out[name]=a[name]
    bands=record["case"].get("fast_measurement",{}).get("bands_hz")
    if "fast_bandpow" in a and bands:
        matches=[i for i,b in enumerate(bands) if list(b)==[25.0,60.0]]
        if len(matches)==1:
            out["gamma_25_60_power_per_region"]=dict(zip(("raw_rate","delivered_sender","incoming"),a["fast_bandpow"][window,:,matches[0]]))
    if "car_f" in a:
        required=("car_f_slope","car_low","car_rel","car_valid","inc_f","inc_rel")
        if not all(k in a for k in required) or "carrier" not in record["case"]:
            raise ValueError("Compact carrier arrays lack reliability masks or estimator metadata")
        valid=a["car_valid"][window].astype(bool); reliable=a["car_rel"][window].astype(bool)&valid
        reliable &= np.isfinite(a["car_f"][window])&np.isfinite(a["car_f_slope"][window])
        inc_ok=a["inc_rel"][window].astype(bool)&np.isfinite(a["inc_f"][window])
        compact=dict(estimator=record["case"]["carrier"],reliable_nodes=np.flatnonzero(reliable),
                     valid_nodes=np.flatnonzero(valid),f_hz=np.where(reliable,a["car_f"][window],np.nan),
                     phase_slope_hz=np.where(reliable,a["car_f_slope"][window],np.nan),
                     low_amplitude_fraction=a["car_low"][window],target_f_hz=float(a["car_f"][window,target]) if reliable[target] else None,
                     incoming_f_hz=np.where(inc_ok,a["inc_f"][window],np.nan),incoming_reliable_nodes=np.flatnonzero(inc_ok),
                     scope="Demodulation reliability is not proof of a resolved physical oscillator; compare the archived estimator and masks.")
        for k in ("car_kur_rel","car_slips","car_amp","car_amp_cv","car_plv_t","inc_f_slope","inc_low",
                  "blk_f","blk_f_slope","blk_low","blk_rel","blk_inc_f_t","blk_inc_rel_t",
                  "ridge_f","ridge_p","ridge_fwhm","ridge_band"):
            if k in a: compact[k]=a[k][window]
        compact["car_kur_rel_scope"]="Raw-rate demodulation phase synchrony under the declared carrier reliability rule; distinct from the legacy zp modal-phase diagnostic."
        out["compact_carrier"]=compact
    beat={k:a[k][window] for k in a if k.startswith("beat_") and not k.endswith("_status")}
    if beat:
        out["beat_diagnostics"]=dict(values=beat,scope="Archived guarded-window diagnostics, with unavailable values decoded; not a causal allocation")
    encoded=record.get("meta",{}).get("fields",{}).get("encoded",[])
    if encoded:
        out["diagnostic_status"]=dict(rule=record["meta"]["fields"].get("unavailable"),
            fields={k:(a[k+"_status"][window] if a[k+"_status"].shape[0]==len(record["case"]["windows"]) else a[k+"_status"]) for k in encoded})
    if "target_b" in a:out["frozen_target_mean_rate"]=a["target_b"]
    if "tgt_spec" in a:
        bands=record.get("meta",{}).get("tspec_bands")
        if bands is None: raise ValueError("Target spectra lack band metadata")
        S=a["tgt_spec"][window]
        ratio=np.full(S.shape[1],np.nan);np.divide(S[1],S[0],out=ratio,where=S[0]>0)
        out["target_output_spectra"]=dict(bands_hz=bands,raw_rate_power=S[0],delivered_deviation_power=S[1],
                                          delivered_over_rate_power=ratio,scope="Same-arm transfer diagnostic; not a native causal power fraction")
    return out


def window_variability(record,W,target=TARGET,fixed=None):
    """Descriptive within-record window comparison, not independent replication."""
    if record["coef"].shape[1] != 2:
        return dict(available=False,reason="This context requires exactly two analysis windows")
    signals={name:(record["coef"][k],record["power"][k],record["flags"][k]) for k,name in enumerate(OBS)}
    a,p,fl=signals["BOLD"];a=a.copy();p=p.copy();bad=record["bold_status"]!=0;a[:,bad]=0;p[:,bad]=np.nan
    signals["BOLD"]=(a,p,fl)
    if fixed is not None:
        a,p,fl,ok=fixed; a=a.copy();p=p.copy();a[:,~ok]=0;p[:,~ok]=np.nan
        signals["BOLD_fixed_native"]=(a,p,fl)
    out=dict(available=True,window_pair=[1,2],observables={},
             scope="Descriptive temporal variability on the same record; windows are not independent replicates")
    for name,(a,p,flags) in signals.items():
        pair=compare_signal(a[1],a[0],p[1],p[0],W,target,flags[1],flags[0])
        def temporal(s):
            return dict(r_windows=s["r_native"],rmse_windows=s["rmse_native"],mean_window1=s["native_mean"],
                        mean_window2=s["mean"],mean_change=s["mean_change"],edges=s["edges"])
        row=dict(nodes=pair["nodes"],excluded_nodes=pair["excluded_nodes"],global_FC=temporal(pair["FC"]))
        row["target_seed"]=(dict(available=True,peer_nodes=pair["target_seed"]["peer_nodes"],**temporal(pair["target_seed"]))
                            if pair["target_seed"]["available"] else pair["target_seed"])
        out["observables"][name]=row
    return out


def compare(record,native,W,target=TARGET,reference_self=False):
    """Compare already admitted matched records. No launch or admission side effects."""
    if record["coef"].shape != native["coef"].shape: raise ValueError("Coefficient grids differ")
    if reference_self and record is not native:
        raise ValueError("Reference-self mode requires the same record object")
    for key in ("windows","norm","dt","I","alpha","beta","G","m","ell","p_sha","W_sha","x0_sha","noise"):
        if record["case"].get(key) != native["case"].get(key): raise ValueError(f"Unmatched {key}")
    if target<0 or target>=W.shape[0] or W.shape!=(record["coef"].shape[2],)*2 or not np.all(np.isfinite(W)):
        raise ValueError("Invalid target/SC")
    W_sha=hashlib.sha256(np.ascontiguousarray(W).tobytes()).hexdigest()
    if native["case"].get("W_sha") != W_sha: raise ValueError("Numeric SC hash differs from the archived case")
    fixed=fixed_native_view(record,native,is_reference=reference_self)
    bfixed=fixed_native_view(native,native,is_reference=True)
    mu=np.where(record["bold_status"]==0,record["mu"],np.nan);mun=np.where(native["bold_status"]==0,native["mu"],np.nan)
    out=dict(schema="tdcs-analysis-core-v1",production_admission=record["provenance"].get("admission","Required from caller"),
             case_id=record["case"].get("id"),native_id=native["case"].get("id"),target=target,
             sources=dict(test=record["provenance"],native=native["provenance"]),windows=[],
             direct_noise_identity=record.get("direct_noise_identity",dict(available=False,reason="Not a production-admitted paired-noise contrast")),
             within_record_windows=dict(test=window_variability(record,W,target,fixed),native=window_variability(native,W,target,bfixed)),
             components=dict(test=component_summary(record),native=component_summary(native)),
             normalization=dict(own_mu=mu,native_mu=mun,own_status=record["bold_status"],native_status=native["bold_status"],mean_drive_change=mu-mun,
                                mean_drive_ratio=mu/mun,
                                note="Mean drive is distinct from demeaned ISO power and plateau FC; a positive constant scaling alone leaves Pearson FC unchanged."))
    for w in range(record["coef"].shape[1]):
        row=dict(window=w+1,observables={},regime=gamma_summary(record,w,target),native_regime=gamma_summary(native,w,target))
        for k,name in enumerate(OBS):
            a,b=record["coef"][k,w],native["coef"][k,w];p,pb=record["power"][k,w],native["power"][k,w]
            if name=="BOLD":
                a,b,p,pb=a.copy(),b.copy(),p.copy(),pb.copy()
                bad,badn=record["bold_status"]!=0,native["bold_status"]!=0;a[bad]=0;b[badn]=0;p[bad]=np.nan;pb[badn]=np.nan
            row["observables"][name]=compare_signal(a,b,p,pb,W,target,record["flags"][k,w],native["flags"][k,w])
        if fixed is not None:
            A,P,fl,ok=fixed; B,Pb,flb,okb=bfixed
            aa=A[w].copy();bb=B[w].copy();aa[~ok]=0;bb[~okb]=0
            pp=P[w].copy();ppb=Pb[w].copy();pp[~ok]=np.nan;ppb[~okb]=np.nan
            row["observables"]["BOLD_fixed_native"]=compare_signal(aa,bb,pp,ppb,W,target,fl[w],flb[w])
        else:
            row["observables"]["BOLD_fixed_native"]=dict(available=False,reason="Archived fixed-native coefficients not yet available")
        row["plateau_means"]={}
        for key in ("drive_mean_window","fixed_bold_mean_window"):
            if key in record["arrays"]:
                a=record["arrays"][key][w]
                ok=(record["arrays"]["cn_status"]==0) if key=="fixed_bold_mean_window" and "cn_status" in record["arrays"] else np.ones(a.size,bool)
                if key=="fixed_bold_mean_window" and "cn_mean_status" in record["arrays"]:
                    ok=ok&(record["arrays"]["cn_mean_status"][w]==0)
                if not np.all(np.isfinite(a[ok])): raise ValueError("Invalid assessed plateau means")
                a=np.where(ok,a,np.nan)
                if key in native["arrays"]:
                    b=native["arrays"][key][w]
                    if not np.all(np.isfinite(b)): raise ValueError("Invalid native plateau means")
                    row["plateau_means"][key]=dict(available=True,paired_window=True,per_region=a,native_per_region=b,change=a-b)
                else:
                    row["plateau_means"][key]=dict(available=True,paired_window=False,per_region=a,unavailable_nodes=np.flatnonzero(~ok),native_per_region=None,change=None,
                        reference="Native normalization reference level; not a matched native-window difference. Native window mean was not archived.")
            else: row["plateau_means"][key]=dict(available=False,reason="Not retained; not inferred from demeaned coefficients")
        out["windows"].append(row)
    return clean(out)


def require(condition, message):
    if not condition: raise ValueError(message)


def read_json(path):
    with open(path) as f: return json.load(f)


def repo_path(path, root=ROOT):
    """Pins are project-relative; reject traversal outside the declared source root."""
    root=Path(root).resolve(); p=(root/str(path)).resolve()
    require(p.is_relative_to(root),f"Source path outside project: {path}")
    return p


def declared_identity(c):
    br=c.get("branch")
    require(br in ("plus","minus"),"Unknown branch")
    return dict(id=c["id"],branch=br,realization=c.get("ic") if br=="plus" else c.get("seed"),
                arm=c["filter"]["arm"],u_mv=c["field"]["u_mv"],hp=c["filter"]["hp"])


def identity(c):
    return dict(case=c["id"],release=c["release"],block=c["block"],x0_sha=c["x0_sha"],
                chart_sha=c.get("chart_sha"),setting=None,variant=c["variant"],W_sha=c["W_sha"])


def check_closure(closure):
    require(isinstance(closure,dict) and closure.get("pass") is True,"Component closure did not pass")
    vals=[closure.get("waveform_max_rel")]
    for row in closure.get("windows",[]):
        vals.extend((row.get("cov_rel_frobenius"),row.get("coef_max_abs_rel")))
    require(len(vals)>=5 and all(isinstance(x,(int,float)) and np.isfinite(x) and 0<=x<CLOSURE_TOL for x in vals),
            "Component closure is missing, nonfinite or exceeds the report tolerance")


def direct_noise_source(side,archive):
    """Archived pre-retirement hash of the filtered direct-noise observation."""
    archive=Path(archive);rows=[x for x in side.get("raw_sources",[]) if Path(x.get("path","")).name.endswith("_x.dat")]
    require(len(rows)==1,"Exactly one filtered direct-noise source is required")
    x=rows[0];h=x.get("sha256","")
    require(Path(x["path"]).name==archive.stem+"_x.dat" and isinstance(x.get("bytes"),int) and x["bytes"]>0,
            "Filtered direct-noise source identity/size invalid")
    require(len(h)==64 and all(ch in "0123456789abcdef" for ch in h),"Filtered direct-noise source hash invalid")
    return dict(path=x["path"],bytes=x["bytes"],sha256=h,archive=str(archive),archive_sha256=side["npz_sha256"],sidecar_sha256=sha(archive.with_suffix(".json")))


def check_direct_noise(record,native):
    a=record["provenance"].get("direct_noise_source");b=native["provenance"].get("direct_noise_source")
    require(a is not None and b is not None,"Paired filtered-noise provenance missing")
    require(a["archive_sha256"]==record["provenance"]["sha256"] and b["archive_sha256"]==native["provenance"]["sha256"],"Filtered-noise archive provenance differs")
    require((a["bytes"],a["sha256"])==(b["bytes"],b["sha256"]),"Filtered direct-noise bytes/hash differ from the matched native")
    return dict(available=True,identical=True,test=a,native=b,
                scope="Pre-retirement archived filtered-noise size/hash identity; own-normalized noise BOLD components can still change through bold_mu. This is not a new read of retired scratch.")


def decode_diagnostics(record):
    """Decode only explicit producer statuses, never infer assessment from sentinels."""
    fields=record.get("meta",{}).get("fields",{});encoded=fields.get("encoded")
    require(isinstance(encoded,list) and bool(encoded) and len(set(encoded))==len(encoded),"Diagnostic status encoding metadata missing")
    a=record["arrays"]
    for name in encoded:
        require(name in a and name+"_status" in a,f"Encoded diagnostic/status missing: {name}")
        x,status=a[name],a[name+"_status"]
        require(x.shape==status.shape and np.all(np.isfinite(x)) and np.all(np.isin(status,(0,2))),f"Invalid diagnostic encoding: {name}")
        sentinel=0.0 if name=="cn_mean" else -1.0
        require(np.all(x[status==2]==sentinel),f"Wrong unavailable sentinel: {name}")
        a[name]=np.where(status==0,x,np.nan)
    for freq,flag in (("car_f","car_rel"),("inc_f","inc_rel"),("blk_f","blk_rel"),("blk_inc_f_t","blk_inc_rel_t")):
        if freq in a:
            require(flag in a and a[flag].shape==a[freq].shape and np.all(np.isin(a[flag],(0,1))),f"Invalid reliability flags: {flag}")
            require(not np.any(a[flag].astype(bool)&~np.isfinite(a[freq])),f"Unavailable frequency labeled reliable: {freq}")


def load_admitted_record(block,c,res,done,start,pins):
    """Independent read-only implementation of worker acceptance plus report checks."""
    cid=c["id"]; ap=block/"records"/(cid+".npz"); sp=ap.with_suffix(".json")
    require(res.get("id")==cid and res.get("status")=="ok","Worker id/status invalid")
    require(res.get("branch")==c["branch"] and res.get("arm")==c["filter"]["arm"],"Worker branch/arm invalid")
    require(done.get("exit_code")==0 and done.get("problems")==[],"Worker exit or ledger problems invalid")
    require(all(res.get("witnesses",{}).get(k) is True for k in WITNESSES),"Required worker witness absent or failed")
    require(all(v is True for v in res["witnesses"].values()),"Additional worker witness failed")
    require(done.get("witnesses")==res["witnesses"],"Ledger/worker witnesses differ")
    require(res.get("retention",{}).get("retired") is True and done.get("retention")==res["retention"],"Scratch retirement incomplete")
    h=sha(ap); side=read_json(sp)
    require(h==res.get("npz_sha256")==side.get("npz_sha256")==done.get("npz_sha256"),"Archive hashes differ")
    require(side.get("identity")==identity(c),"Archive identity differs")
    meta=side.get("meta",{})
    require(meta.get("case")==c,"Archived case differs from submitted case")
    require(meta.get("pins")==pins,"Worker source pins differ from release")
    for key,source in (("component_bold_closure","component_bold_closure"),("c_witness","c_witness"),("bypass_witness","bypass_witness")):
        require(meta.get(key)==res.get(source),f"Worker/meta {key} differs")
    check_closure(res["component_bold_closure"])
    require(res.get("c_witness",{}).get("within_bound") is True and res.get("bypass_witness",{}).get("pass_") is True,"Delivery or bypass witness failed")
    cnw=res.get("fixed_normalization",{})
    require(meta.get("common_normalization",{}).get("witness")==cnw and cnw.get("pass_") is True and cnw.get("cn_mu_equal") is True and cnw.get("cn_status_ok") is True,"Fixed normalization witness failed")
    ret=read_json(ap.with_name(ap.stem+"_retention.json"))
    require(ret.get("identity")==identity(c) and ret.get("completed"),"Retirement identity/completion missing")
    require(Path(ret.get("archive","")).resolve()==ap.with_suffix("").resolve(),"Retirement archive path differs")
    require(ret.get("intent")==side.get("raw_sources"),"Retirement inventory differs")
    require(ret.get("deleted")==[x["path"] for x in ret["intent"]],"Retirement deletion list incomplete")
    with np.load(ap,allow_pickle=False) as z:
        actual={k:dict(shape=list(z[k].shape),dtype=str(z[k].dtype)) for k in z.files}
        require(actual==side.get("schema"),"Archive schema differs from sidecar")
        encoded=meta.get("fields",{}).get("encoded",[])
        arrays={k:z[k] for k in set(PRIMARY+OPTIONAL+tuple(encoded)+tuple(k+"_status" for k in encoded)) if k in z.files}
    out=adapt_legacy(arrays,c,dict(archive=str(ap),sha256=h,case_sha256=sha(block/"cases"/(cid+".json")),
                                 result_sha256=sha(block/"results"/(cid+".json")),sidecar_sha256=sha(sp),
                                 admission="Complete release-bound queue/ledger/worker/hash admission; no simulation imported"))
    out["meta"]=meta; a=out["arrays"]; n=out["coef"].shape[2]; nw=out["coef"].shape[1]
    if c["branch"]=="minus":out["provenance"]["direct_noise_source"]=direct_noise_source(side,ap)
    decode_diagnostics(out)
    require(all(k in a for k in ("cn_coef","cn_power","cn_flag","cn_mu","cn_status","bold_component_coef")),"Required BOLD analysis arrays missing")
    require(a["bold_component_coef"].shape[0]==(2 if c["branch"]=="plus" else 3),"Wrong number of observation components for branch")
    require("mean_drive" in a and a["mean_drive"].shape==(nw+1,n) and np.all(np.isfinite(a["mean_drive"])),"Mean-drive schema invalid")
    ok=out["bold_status"]==0
    require(np.allclose(a["mean_drive"][-1,ok],out["mu"][ok],rtol=1e-10,atol=1e-10),"Mean-drive norm interval differs from bold_mu")
    require("cn_mean" in a and a["cn_mean"].shape==(nw,n),"Fixed-native BOLD means missing")
    require("field_u_mv" in a and a["field_u_mv"].shape==(1,) and a["field_u_mv"][0]==c["field"]["u_mv"],"Archived field amplitude differs")
    refmeta=meta.get("native_reference",{})
    require(refmeta==res.get("native_reference") and all(refmeta.get(k)==c["native_reference"].get(k) for k in ("id","archive","npz_sha256")),"Worker native-reference provenance differs")
    a["drive_mean_window"]=a["mean_drive"][:-1];a["fixed_bold_mean_window"]=a["cn_mean"]
    component_summary(out)
    return out


def load_matched_reference(c,pins,root=ROOT):
    nr=c["native_reference"]
    require(nr.get("self") is False,"Production comparison requires an archived native")
    ap=repo_path(nr["archive"],root);sp=ap.with_suffix(".json"); cp=ap.parent.parent/"cases"/(nr["id"]+".json");rp=ap.parent.parent/"results"/(nr["id"]+".json")
    for path,expected in ((ap,nr["npz_sha256"]),(cp,nr["case_sha256"])):
        require(pins.get(str(path.relative_to(root)))==expected and sha(path)==expected,"Native archive/case pin missing or differs")
    require(pins.get(str(sp.relative_to(root)))==sha(sp),"Native sidecar pin missing or differs")
    side=read_json(sp);nc=read_json(cp);result=read_json(rp)
    require(nc==side.get("meta",{}).get("case") and nc.get("id")==nr["id"],"Native archived/submitted case differs")
    require(result.get("status")=="ok" and result.get("id")==nr["id"] and result.get("npz_sha256")==nr["npz_sha256"],"Native result not accepted")
    require(nc.get("filter",{}).get("arm")=="native" and nc.get("filter",{}).get("kind")==0 and nc.get("field",{}).get("u_mv",0)==0,"Reference is not a native")
    require(nr.get("branch")==c["branch"] and nr.get("realization")==declared_identity(c)["realization"],"Native branch/realization differs")
    changed=[k for k in set(c)|set(nc) if k not in CASE_VARY and c.get(k)!=nc.get(k)]
    require(not changed,f"Intervention changes unapproved native fields: {changed}")
    reference=load_reference(ap,nr["npz_sha256"])
    reference["provenance"].update(case_sha256=sha(cp),sidecar_sha256=sha(sp),result_sha256=sha(rp))
    if c["filter"].get("hp"):
        require(c["field"]["u_mv"]==0 and c["filter"].get("kind")==3,"High-pass/field combination is outside this design")
        bl=c["filter"]["baseline"];b=np.load(repo_path(bl["file"],root),allow_pickle=False)
        require(hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()==bl["sha"],"Frozen high-pass baseline hash differs")
        expected=reference["arrays"]["rate_window"][:,:,0].mean(0)
        require(np.array_equal(b,expected) and float(b[TARGET])==bl["b_t"],"Frozen sender mean differs from native archive")
        require(bl["source"]==nr["archive"] and bl["source_sha256"]==nr["npz_sha256"],"Frozen mean source differs")
    return reference


def admit_production(block,release,root=ROOT):
    """Admit a complete closed block only; no source execution or launch side effects."""
    require(isinstance(release,str) and bool(release.strip()),"Explicit reviewed release required")
    block=Path(block).resolve();root=Path(root).resolve()
    man=read_json(block/"manifest.json");queue=read_json(block/"queue.json")["queue"];rows=read_json(block/"ledger.json")["rows"]
    require(man.get("block")=="fit_tdcs" and queue,"Wrong or empty block")
    ids=[c["id"] for c in queue]
    require(len(ids)==len(set(ids)) and ids==man.get("ids"),"Declared ids missing, duplicated or out of order")
    require([declared_identity(c) for c in queue]==man.get("declared"),"Declared arm/branch/dose/realization differs")
    require({c["id"]:c["native_reference"] for c in queue}==man.get("native_references"),"Declared reference mapping differs")
    require(all(c.get("release") is None for c in queue),"Queue is not an unbound prospective queue")
    qsha=sha(block/"queue.json");require(qsha==man.get("queue_sha256"),"Queue hash differs")
    pins=man.get("pins",{});require(pins,"Source pins absent")
    for path,expected in pins.items(): require(sha(repo_path(path,root))==expected,f"Source pin differs: {path}")
    require(pins.get(man["driver"])==man.get("driver_sha256")==sha(repo_path(man["driver"],root)),"Driver pin differs")
    for name in ("checks","fixture"):
        d=read_json(block/(name+".json"));require(d.get("pass_all") is True and d.get("pins")==pins,f"{name} did not pass on the release pins")
    opens=[r for r in rows if r.get("kind")=="block_open"];ends=[r for r in rows if r.get("kind")=="block_done"]
    require(len(opens)==len(ends)==1,"Exactly one block opening and completion required")
    op,en=opens[0],ends[0]
    require(rows[0]==op and rows[-1]==en and op.get("block")==en.get("block")==man["block"] and op.get("release")==en.get("release")==release,"Release/block boundary mismatch")
    require(op.get("queue_sha")==qsha and op.get("manifest_sha")==sha(block/"manifest.json") and op.get("pins")==pins,"Ledger release pins differ")
    require(en.get("stopped","missing") is None,"Stopped/incomplete block cannot be reported as complete")
    require(not any(r.get("kind") in ("job_failed","job_skipped","submissions_stopped") for r in rows),"Failed/skipped jobs in complete report")
    starts=[r for r in rows if r.get("kind")=="job_start"];done=[r for r in rows if r.get("kind")=="job_done"]
    require([r.get("job") for r in starts]==ids and [r.get("job") for r in done]==ids,"Completion does not match declared queue order/count")
    require([(r["kind"],r.get("job")) for r in rows if r.get("kind") in ("job_start","job_done")]==
            [(kind,cid) for cid in ids for kind in ("job_start","job_done")],"Single-worker ledger order differs")
    for folder,suffix in (("cases",".json"),("results",".json"),("records",".npz")):
        require({p.stem for p in (block/folder).glob("*"+suffix)}==set(ids),f"Undeclared or missing {folder}")
    admitted=[];refs={};noise_by_seed={}
    for queued,st,dn in zip(queue,starts,done):
        c=dict(queued,release=release);cid=c["id"];cp=block/"cases"/(cid+".json")
        require(read_json(cp)==c and st.get("case_sha")==sha(cp),"Submitted case differs from queue/release/start hash")
        require(rows.index(st)<rows.index(dn),"Job completion precedes submission")
        require(c.get("block")==man["block"] and c["field"].get("target")==c["filter"].get("target")==TARGET,"Block/target differs")
        record=load_admitted_record(block,c,read_json(block/"results"/(cid+".json")),dn,st,pins)
        key=(c["native_reference"]["archive"],c["native_reference"]["npz_sha256"])
        native=load_matched_reference(c,pins,root)
        fixed_native_view(record,native)
        if c["branch"]=="minus":
            record["direct_noise_identity"]=check_direct_noise(record,native)
            x=record["provenance"]["direct_noise_source"];key_noise=str(c["seed"]);fingerprint=dict(bytes=x["bytes"],sha256=x["sha256"])
            require(key_noise not in noise_by_seed or noise_by_seed[key_noise]==fingerprint,"Same-seed arms have different filtered direct-noise sources")
            noise_by_seed[key_noise]=fingerprint
        if key not in refs: refs[key]=native
        admitted.append((record,refs[key]))
    return admitted,dict(block=str(block),release=release,declared=len(ids),admitted=len(admitted),partial=False,
                         manifest_sha256=sha(block/"manifest.json"),queue_sha256=qsha,ledger_sha256=sha(block/"ledger.json"),
                         script_sha256=sha(__file__),pins=pins,direct_noise_by_seed=noise_by_seed)


def report_block(block,release,root=ROOT):
    admitted,evidence=admit_production(block,release,root)
    sc=repo_path("manuscript/code/data/sc_enigma82/strucMatrix_with_sctx.csv",root)
    W=np.loadtxt(sc,delimiter=",");W/=np.max(abs(np.linalg.eigvalsh(W)))
    reports=[]
    for record,native in admitted:
        r=compare(record,native,W);r["intervention"]=declared_identity(record["case"]);reports.append(r)
    return clean(dict(admission=evidence,comparisons=reports,scope="Matched-path intervention contrasts; windows and regions are not independent replicates. No clinical current or montage conversion. Own-normalized noise-component changes can reflect changed mean drive, not changed input noise."))


def markdown_report(report):
    def fmt(x): return "unavailable" if x is None else f"{x:.3g}"
    lines=["# Left-DLPFC model-polarization and target-output comparison", "",f"Release `{report['admission']['release']}`: {report['admission']['admitted']} of {report['admission']['declared']} declared records admitted.","",report["scope"],"",
           "| Branch | Arm | IC/path | Window | Target rate ISO ratio | Target BOLD ISO ratio | Network median BOLD ratio | Target BOLD seed RMSE | BOLD FC–SC |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report["comparisons"]:
        d=r["intervention"]
        for w in r["windows"]:
            rate=w["observables"]["rate"];bold=w["observables"]["BOLD"]
            vals=(d["branch"],d["arm"],str(d["realization"]),str(w["window"]),fmt(rate["power"]["target_ratio"]),fmt(bold["power"]["target_ratio"]),fmt(bold["power"]["ratio_summary"]["median"]),fmt(bold["target_seed"].get("rmse_native")),fmt(bold["FC"]["r_sc"]))
            lines.append("| "+" | ".join(vals)+" |")
    lines.extend(("","All signed FC comparisons use a common valid-node mask. Regional distributions are not confidence intervals. The JSON retains fixed-native-normalization results, norm-interval mean-drive changes, per-window means, component powers and cross terms, native and intervention window-to-window variability, and carrier/delivery diagnostics. Native window means that were not archived remain unavailable; new fixed-native BOLD plateau means are reference-level values, not paired native-window changes.",""))
    return "\n".join(lines)


def admission_witnesses():
    """Temporary synthetic metadata around saved arrays; never an intervention result."""
    audit=read_json(ROOT/"notes/2026-11-27_kaiti_tdcs_plan/baseline_audit.json")
    s=next(s for s in audit["sources"] if s["role"]=="native archive" and "klaus_natc" in s["path"] and "ic1402" in s["path"])
    source=ROOT/s["path"];require(sha(source)==s["sha256"],"Witness reference hash changed")
    side0=read_json(source.with_suffix(".json"));nc=copy.deepcopy(side0["meta"]["case"])
    with np.load(source,allow_pickle=False) as z:
        arrays={k:z[k] for k in PRIMARY+("bold_component_coef","rate_window","physical_ok")}
    report_names=[]
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcs_report_") as tmp:
        root=Path(tmp);block=root/"block";baseline=root/"baseline"
        for b in (block,baseline):
            for d in ("cases","results","records"): (b/d).mkdir(parents=True)
        def put(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False))
        def save(path,data,ident,meta):
            np.savez(path,**data)
            st=dict(identity=ident,schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in data.items()},npz_sha256=sha(path),meta=meta,raw_sources=[])
            put(path.with_suffix(".json"),st);return st
        nc["id"]="synthetic_native";ncp=baseline/"cases"/(nc["id"]+".json");put(ncp,nc)
        nap=baseline/"records"/(nc["id"]+".npz");ns=save(nap,arrays,{},dict(case=nc))
        put(baseline/"results"/(nc["id"]+".json"),dict(id=nc["id"],status="ok",npz_sha256=sha(nap)))
        nr=dict(id=nc["id"],archive="baseline/records/synthetic_native.npz",npz_sha256=sha(nap),case_sha256=sha(ncp),branch="plus",realization=1402,self=False)
        c=copy.deepcopy(nc);c.update(id="synthetic_pol005",variant="tdcspol005",block="fit_tdcs",branch="plus",release=None,native_reference=nr)
        c["field"]=dict(target=TARGET,u_mv=.05);c["filter"]=dict(arm="pol005",target=TARGET,hp=False,kind=0)
        c["carrier"]=dict(estimator="Synthetic mask witness only; not measured carriers")
        driver=root/"driver_stub.py";driver.write_text("# Synthetic provenance witness only; not executable simulation evidence.\n")
        pinpaths=[driver,nap,ncp,nap.with_suffix(".json")]
        pins={str(p.relative_to(root)):sha(p) for p in pinpaths}
        put(block/"queue.json",dict(queue=[c]));qsha=sha(block/"queue.json")
        man=dict(block="fit_tdcs",driver="driver_stub.py",driver_sha256=sha(driver),pins=pins,ids=[c["id"]],declared=[declared_identity(c)],native_references={c["id"]:nr},queue_sha256=qsha)
        put(block/"manifest.json",man)
        for name in ("checks","fixture"):put(block/(name+".json"),dict(pass_all=True,pins=pins))
        release="synthetic-release";submitted=dict(c,release=release);cp=block/"cases"/(c["id"]+".json");put(cp,submitted)
        closure=dict(pass_=True,**{"pass":True},waveform_max_rel=0.,windows=[dict(cov_rel_frobenius=0.,coef_max_abs_rel=0.) for _ in range(2)])
        cnw=dict(pass_=True,cn_mu_equal=True,cn_status_ok=True);cw=dict(within_bound=True);byp=dict(pass_=True)
        refmeta={k:nr[k] for k in ("id","archive","npz_sha256")}
        meta=dict(case=submitted,pins=pins,component_bold_closure=closure,c_witness=cw,bypass_witness=byp,
                  native_reference=refmeta,common_normalization=dict(witness=cnw))
        aa={k:v.copy() for k,v in arrays.items()};aa.update(cn_coef=arrays["coef"][2],cn_power=arrays["power"][2],cn_flag=arrays["flag"][2],
               cn_mu=arrays["bold_mu"].copy(),cn_status=arrays["bold_status"].copy(),cn_mean=np.zeros((2,82)),
               mean_drive=np.tile(arrays["bold_mu"],(3,1)),field_u_mv=np.array([.05]),
               car_f=np.full((2,82),41.),car_f_slope=np.full((2,82),41.),car_low=np.zeros((2,82)),car_valid=np.ones((2,82)),
               car_rel=np.ones((2,82)),inc_f=np.full((2,82),41.),inc_rel=np.ones((2,82)))
        aa["car_rel"][:,TARGET]=0
        aa["car_f"][:,TARGET]=-1;aa["ridge_fwhm"]=np.full((2,82),-1.);aa["beat_x_rep_s"]=np.full((2,82),1+2j)
        enc=["car_f","car_f_slope","car_low","inc_f","cn_mean","ridge_fwhm","beat_x_rep_s"]
        for name in enc:aa[name+"_status"]=np.zeros(aa[name].shape,dtype=np.int64)
        aa["car_f_status"][:,TARGET]=2;aa["ridge_fwhm_status"][:]=2;aa["cn_mean_status"][:,TARGET]=2
        meta["fields"]=dict(encoded=enc,unavailable="Synthetic witness of producer 0 assessed / 2 unavailable coding")
        ap=block/"records"/(c["id"]+".npz");ss=save(ap,aa,identity(submitted),meta)
        rp=block/"results"/(c["id"]+".json");wit={k:True for k in WITNESSES}
        result=dict(id=c["id"],status="ok",branch="plus",arm="pol005",npz_sha256=sha(ap),witnesses=wit,retention=dict(retired=True),
                    component_bold_closure=closure,c_witness=cw,bypass_witness=byp,fixed_normalization=cnw,native_reference=refmeta)
        put(rp,result)
        retpath=ap.with_name(ap.stem+"_retention.json");put(retpath,dict(archive=str(ap.with_suffix("")),identity=identity(submitted),intent=[],deleted=[],completed="synthetic"))
        op=dict(kind="block_open",block="fit_tdcs",release=release,queue_sha=qsha,manifest_sha=sha(block/"manifest.json"),pins=pins)
        st=dict(kind="job_start",job=c["id"],case_sha=sha(cp));dn=dict(kind="job_done",job=c["id"],exit_code=0,problems=[],npz_sha256=sha(ap),witnesses=wit,retention=dict(retired=True))
        en=dict(kind="block_done",block="fit_tdcs",release=release,stopped=None)
        lp=block/"ledger.json";put(lp,dict(rows=[op,st,dn,en]))
        admitted,evidence=admit_production(block,release,root)
        require(len(admitted)==1 and evidence["admitted"]==1,"Consistent synthetic block refused")
        W=np.loadtxt(ROOT/"manuscript/code/data/sc_enigma82/strucMatrix_with_sctx.csv",delimiter=",");W/=np.max(abs(np.linalg.eigvalsh(W)))
        cr=compare(*admitted[0],W)
        require(all(w["observables"]["BOLD"]["FC"]["rmse_native"]==0 for w in cr["windows"]),"Admitted synthetic saved-array comparison differs")
        require(all(w["regime"]["compact_carrier"]["target_f_hz"] is None for w in cr["windows"]),"Unreliable compact target carrier was reported as assessed")
        require(all(w["plateau_means"]["fixed_bold_mean_window"]["per_region"][TARGET] is None for w in cr["windows"]),"Unavailable encoded cn_mean reported as zero")
        require(all(w["regime"]["compact_carrier"]["ridge_fwhm"]==[None]*82 for w in cr["windows"]),"Unavailable ridge sentinel reported as estimate")
        require(cr["windows"][0]["regime"]["beat_diagnostics"]["values"]["beat_x_rep_s"][0]==dict(real=1.,imag=2.),"Complex diagnostic encoding lost phase")
        def reject(name,path,mutation):
            original=path.read_bytes();data=read_json(path);mutation(data);put(path,data)
            try: admit_production(block,release,root)
            except (ValueError,KeyError,FileNotFoundError): report_names.append(name)
            else: raise AssertionError(f"Admission accepted mutation: {name}")
            finally:path.write_bytes(original)
        reject("wrong_release",lp,lambda d:d["rows"][0].update(release="wrong"))
        reject("incomplete_block",lp,lambda d:d["rows"].pop())
        reject("stopped_block",lp,lambda d:d["rows"][-1].update(stopped="resource guard"))
        reject("failed_worker",rp,lambda d:d.update(status="failed"))
        reject("missing_required_witness",rp,lambda d:d["witnesses"].pop("delivery"))
        reject("failed_retirement",rp,lambda d:d["retention"].update(retired=False))
        reject("wrong_submitted_dose",cp,lambda d:d["field"].update(u_mv=.1))
        reject("wrong_archived_window",ap.with_suffix(".json"),lambda d:d["meta"]["case"].update(windows=[[0,1],[1,2]]))
        reject("wrong_archived_input_path",ap.with_suffix(".json"),lambda d:d["meta"]["case"].update(seed=9999))
        reject("wrong_archived_source_pin",ap.with_suffix(".json"),lambda d:d["meta"]["pins"].update(driver_stub="0"*64))
        reject("wrong_archive_hash",rp,lambda d:d.update(npz_sha256="0"*64))
        reject("changed_native_pin",block/"manifest.json",lambda d:d["pins"].update({nr["archive"]:"0"*64}))
        reject("missing_checks",block/"checks.json",lambda d:d.update(pass_all=False))
        reject("retirement_identity",retpath,lambda d:d["identity"].update(release="wrong"))
        extra=block/"results"/"undeclared.json";put(extra,{})
        try:admit_production(block,release,root)
        except ValueError:report_names.append("undeclared_result")
        else:raise AssertionError("Undeclared result admitted")
        extra.unlink()
        # Coherent hash updates exercise scientific-array checks rather than stale-hash rejection.
        saved={p:p.read_bytes() for p in (ap,ap.with_suffix(".json"),rp,lp)}
        for name,mutate in (
            ("nonfinite_primary_array_with_updated_hashes",lambda a:a["coef"].__setitem__((0,0,0,0,0),np.nan)),
            ("wrong_cn_mu_with_updated_hashes",lambda a:a["cn_mu"].__setitem__(TARGET,a["cn_mu"][TARGET]+1)),
            ("wrong_mean_drive_with_updated_hashes",lambda a:a["mean_drive"].__setitem__((2,TARGET),a["mean_drive"][2,TARGET]+1)),
            ("wrong_field_amplitude_with_updated_hashes",lambda a:a["field_u_mv"].__setitem__(0,.1)),
            ("invalid_encoded_status",lambda a:a["cn_mean_status"].__setitem__((0,TARGET),7)),
            ("unavailable_frequency_declared_reliable",lambda a:a["car_rel"].__setitem__((0,TARGET),1)),
            ("component_coefficients_fail_closure",lambda a:a["bold_component_coef"].__setitem__((0,0,0,0),a["bold_component_coef"][0,0,0,0]+1))):
            broken={k:v.copy() for k,v in aa.items()};mutate(broken)
            save(ap,broken,identity(submitted),meta);r2=copy.deepcopy(result);r2["npz_sha256"]=sha(ap);put(rp,r2)
            d2=copy.deepcopy(dn);d2["npz_sha256"]=sha(ap);put(lp,dict(rows=[op,st,d2,en]))
            try:admit_production(block,release,root)
            except ValueError:report_names.append(name)
            else:raise AssertionError(f"Scientific mutation admitted: {name}")
            for path,data in saved.items():path.write_bytes(data)
        admit_production(block,release,root)
    return dict(status="pass",script_sha256=sha(__file__),source_archive_sha256=s["sha256"],consistent_synthetic_block_admitted=True,
                unreliable_compact_carrier_masked=True,encoded_cn_mean_ridge_unavailable=True,complex_cross_terms_preserved=True,
                refusal_witnesses=report_names,scope="Temporary metadata mutations and saved native coefficients only; no simulations, no intervention evidence or frozen production hashes.")


def independent_fc(A):
    """Loop witness deliberately independent of the matrix implementation."""
    n=A.shape[0]; K=np.empty((n,n))
    for i in range(n):
        for j in range(n): K[i,j]=sum((A[i,k]*A[j,k].conjugate()).real for k in range(A.shape[1]))
    return np.array([[K[i,j]/np.sqrt(K[i,i]*K[j,j]) for j in range(n)] for i in range(n)])


def witnesses():
    plans=ROOT/"notes/2026-11-27_kaiti_tdcs_plan/baseline_audit.json"
    audit=json.loads(plans.read_text()); records=[]; evidence=[]
    W=np.loadtxt(ROOT/"manuscript/code/data/sc_enigma82/strucMatrix_with_sctx.csv",delimiter=",")
    W/=np.max(abs(np.linalg.eigvalsh(W)))
    if hashlib.sha256(W.tobytes()).hexdigest()!=audit["normalized_SC"]["sha256"]: raise AssertionError("SC pin differs")
    for s in audit["sources"]:
        p=s["path"]
        if s["role"]=="native archive" and (("klaus_natc" in p and "native" in p) or ("klaus_noiseens" in p and any(f"seed{x}" in p for x in (4201,4202)))):
            records.append(load_reference(ROOT/p,s["sha256"]))
    if len(records)!=4: raise AssertionError("Expected four primary native records")
    for d in records:
        report=compare(d,d,W,reference_self=True)
        for w in report["windows"]:
            for o in w["observables"].values():
                assert o["FC"]["r_native"]==1 and o["FC"]["rmse_native"]==0 and o["FC"]["mean_change"]==0
                assert all(v==1 for v in o["power"]["ratio_per_region"])
                assert o["target_seed"]["rmse_native"]==0 and all(v==0 for v in o["target_seed"]["changes"])
        evidence.append(dict(case=d["case"]["id"],archive=d["provenance"]["archive"],sha256=d["provenance"]["sha256"],self_exact=True))
    errors=[]; temporal_errors=[]
    for d in (records[0],records[-1]):
        temporal=window_variability(d,W)
        for k in range(3):
            A=d["coef"][k,0]
            F,_=fc(A);F0=independent_fc(A);errors.append(float(np.max(abs(F-F0))))
            F1=independent_fc(d["coef"][k,1]);iu=np.triu_indices(82,1);mask=np.arange(82)!=TARGET
            for key,a,b in (("global_FC",F1[iu],F0[iu]),("target_seed",F1[TARGET,mask],F0[TARGET,mask])):
                ref=temporal["observables"][OBS[k]][key]
                temporal_errors.extend((abs(ref["r_windows"]-float(np.corrcoef(a,b)[0,1])),
                                        abs(ref["rmse_windows"]-float(np.sqrt(np.mean((a-b)**2))))))
    assert max(errors)<2e-14
    assert max(temporal_errors)<2e-14
    A=records[0]["coef"][0,0]; P=records[0]["power"][0,0]
    scaled=compare_signal(2*A,A,4*P,P,W)
    assert scaled["FC"]["rmse_native"]==0 and all(x==4 for x in scaled["power"]["ratio_per_region"])
    bad=A.copy();bad[7]=0
    masked=compare_signal(bad,A,np.where(np.arange(82)==7,0,P),P,W)
    assert masked["nodes"]==81 and masked["excluded_nodes"].tolist()==[7]
    assert correlation(np.ones(5),np.arange(5)) is None
    changed=copy.deepcopy(records[0]); changed["case"]["G"]+=1
    try: compare(changed,records[0],W)
    except ValueError: pass
    else: raise AssertionError("Changed native coupling admitted")
    means=copy.deepcopy(records[0]);means["arrays"]["fixed_bold_mean_window"]=np.full((2,82),.02)
    # Use own arrays as fixed-native data for this exact-baseline synthetic witness.
    means["arrays"].update(cn_coef=means["coef"][2],cn_power=means["power"][2],cn_flag=means["flags"][2],cn_mu=means["mu"].copy(),cn_status=means["bold_status"].copy())
    mean_report=compare(means,records[0],W)
    mr=mean_report["windows"][0]["plateau_means"]["fixed_bold_mean_window"]
    assert mr["available"] and not mr["paired_window"] and mr["change"] is None and mr["native_per_region"] is None
    unavailable=copy.deepcopy(means)
    unavailable["arrays"]["cn_status"][TARGET]=1
    originals={k:unavailable["arrays"][k].copy() for k in ("cn_coef","cn_power","cn_status")}
    unavailable_report=compare(unavailable,records[0],W)
    for w in unavailable_report["windows"]:
        o=w["observables"]["BOLD_fixed_native"]
        assert o["power"]["target"] is None and o["power"]["target_ratio"] is None
        assert o["power"]["ratio_per_region"][TARGET] is None and o["power"]["ratio_summary"]["n"]==81
        assert o["nodes"]==81 and not o["target_seed"]["available"]
    tv=unavailable_report["within_record_windows"]["test"]["observables"]["BOLD_fixed_native"]
    assert tv["nodes"]==81 and not tv["target_seed"]["available"]
    assert all(np.array_equal(unavailable["arrays"][k],v) for k,v in originals.items())
    # Reproduce the producer's legacy own-BOLD encoding on saved arrays.
    with np.load(records[0]["provenance"]["archive"],allow_pickle=False) as z:
        saved={k:z[k] for k in PRIMARY+("bold_component_coef",)}
    own=copy.deepcopy(saved);own["bold_status"][TARGET]=2;own["bold_mu"][TARGET]=-1
    own["power"][2,:,:,TARGET]=-1;own["coef"][2,:,:,TARGET]=0;own["flag"][2,:,:,TARGET]=True
    own["bold_component_coef"][:,:,TARGET]=0
    originals={k:v.copy() for k,v in own.items()}
    own_record=adapt_legacy(own,records[0]["case"],dict(admission="Synthetic unavailable-node witness on saved arrays"))
    own_report=compare(own_record,records[0],W)
    for w in own_report["windows"]:
        o=w["observables"]["BOLD"]
        assert o["power"]["target"] is None and o["power"]["target_ratio"] is None
        assert o["nodes"]==81 and o["excluded_nodes"]==[TARGET] and not o["target_seed"]["available"]
    assert own_report["within_record_windows"]["test"]["observables"]["BOLD"]["nodes"]==81
    assert own_report["normalization"]["mean_drive_change"][TARGET] is None
    assert own_report["components"]["test"]["power_per_region"]["local"][0][TARGET] is None
    assert all(np.array_equal(own[k],v) for k,v in originals.items())
    noisy=records[-1];same_noise=copy.deepcopy(noisy)
    assert check_direct_noise(same_noise,noisy)["identical"]
    same_noise["provenance"]["direct_noise_source"]["sha256"]="0"*64
    try:check_direct_noise(same_noise,noisy)
    except ValueError:pass
    else:raise AssertionError("Changed filtered direct-noise hash admitted")
    negative=copy.deepcopy(saved);negative["power"][2,0,0,TARGET]=-1
    try:adapt_legacy(negative,records[0]["case"],{})
    except ValueError:pass
    else:raise AssertionError("Negative assessed BOLD power admitted")
    d=copy.deepcopy(records[0]); d["arrays"].update(cn_coef=d["coef"][2],cn_power=d["power"][2],cn_flag=d["flags"][2],cn_mu=d["mu"].copy(),cn_status=d["bold_status"].copy())
    assert fixed_native_view(d,records[0]) is not None
    d["arrays"]["cn_mu"][TARGET]+=1
    try: fixed_native_view(d,records[0])
    except ValueError: pass
    else: raise AssertionError("Wrong native normalization admitted")
    try: load_reference(records[0]["provenance"]["archive"],"0"*64)
    except ValueError: pass
    else: raise AssertionError("Wrong archive pin admitted")
    try: admit_production("/deliberately/not/a/block","")
    except ValueError: pass
    else: raise AssertionError("Missing explicit release admitted")
    return dict(status="pass",script_sha256=sha(__file__),baseline_audit_sha256=sha(plans),records=evidence,
                independent_loop_fc_max_abs=max(errors),independent_temporal_metrics_max_abs=max(temporal_errors),
                self_comparisons="4 records × 2 windows × 4 observables; power ratio 1, FC r 1, RMSE 0, seed changes 0 exactly",
                witnesses=dict(amplitude_power_scaling=True,zero_variance_common_mask=True,constant_pattern_undefined=True,
                    changed_native_coupling_refused=True,missing_native_window_mean_not_imputed=True,
                    unassessed_fixed_power_unavailable_originals_unchanged=True,
                    own_bold_sentinel_decoded_originals_unchanged=True,negative_assessed_power_refused=True,
                    saved_direct_noise_identity_pass=True,changed_direct_noise_hash_refused=True,
                    wrong_native_normalization_refused=True,wrong_archive_hash_refused=True,missing_explicit_release_refused=True),
                limits="Reference/core tests only. Current-driver fixture and final release-pin validation remain pending.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--witness",action="store_true")
    mode.add_argument("--admission-witness",action="store_true")
    mode.add_argument("--report",type=Path,metavar="BLOCK_DIR")
    ap.add_argument("--release")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    if args.report and not args.release: ap.error("--report requires an explicit --release")
    result=report_block(args.report,args.release) if args.report else admission_witnesses() if args.admission_witness else witnesses()
    text=json.dumps(clean(result),indent=2,allow_nan=False)+"\n"
    if args.output: args.output.write_text(text)
    if args.report and args.output: args.output.with_suffix(".md").write_text(markdown_report(result))
    print(text)
