"""Saved-data audit of d046459/2bcaedf; no integration or edits to reviewed sources."""
from pathlib import Path
import contextlib
import datetime
import io
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'manuscript/code/ping'))
import r1_ping_ic as ic
import r1_ping_ic_report as rep

b=ROOT/'notes/2026-10-23_klaus_pingic'
load=lambda p: json.loads(Path(p).read_text())
m=load(b/'manifest.json'); q=load(b/'queue.json')['queue']
checks=load(b/'checks.json'); fix=load(b/'fixture.json')
pins=ic._pins(); bad=ic.pin_problems(m['pins'],pins)
assert not bad and m['pins']==checks['pins']==fix['pins']
gate=ic.launch_problems(m,q,str(b/'queue.json'),pins); assert not gate,gate
assert all(load(b/f)['pass_all'] for f in ['checks.json','fixture.json','witnesses.json','report_witnesses.json'])
src,natives,admission=rep.admit_fixture(); assert admission['admitted']==2
oldout=ic.OUT
with tempfile.TemporaryDirectory(prefix='kaiti_pingic_repair_') as td:
    try:
        ic.OUT=td
        with contextlib.redirect_stdout(io.StringIO()): witnesses=rep.witness_main()
    finally:
        ic.OUT=oldout
assert witnesses['pass_all']
dep=witnesses['dependence_2x2']; assert dep['rows']==32 and dep['by_path_rows']==dep['by_state_rows']==16
synthetic={(st,sd):src[4203,4201] for st in (4203,4204) for sd in (4201,4202)}
nb={sd:natives[4201] for sd in (4201,4202)}
with tempfile.TemporaryDirectory(prefix='kaiti_pingic_integer_keys_') as td:
    with contextlib.redirect_stdout(io.StringIO()): out=rep.report(synthetic,nb,dict(admission,declared=4,admitted=4),td,tag='_keys')
assert len(out['dependence'])==32
assert all(r['onset_rate_mean_abs_diff_vs_baseline']['600s']['value'] is None for r in out['startup'])
assert all('without a validated envelope' in r['modal_note'] for r in out['startup'])
fw=load(b/'witnesses.json')['forced_failures']; kept={}
for kind in ['startup_mismatch','startup_nonfinite']:
    w=fw[kind]; folder=ROOT/w['witness_dirs'][1]; files=list(folder.glob('*.dat'))
    assert len(files)==6 and sum(p.stat().st_size for p in files)==w['scratch_bytes_kept']
    assert w['retire_calls']==0 and not w['archive_written'] and w['verifier_refuses']
    assert not w['startup']['witness_equal'] and w['retention']['retired'] is False
    if kind=='startup_nonfinite': assert w['startup']['witness_finite'] is False
    kept[kind]={'files':len(files),'bytes':sum(p.stat().st_size for p in files),'retire_calls':0,'archive_written':False}
release_files=[ROOT/'manuscript/code/ping/r1_ping_ic.py',ROOT/'manuscript/code/ping/r1_ping_ic_report.py',
    *[b/n for n in ['manifest.json','queue.json','checks.json','fixture.json','witnesses.json','report_witnesses.json','record_diff.txt','wait_and_run.sh']]]
release_pins={str(p.relative_to(ROOT)):ic.rc.sha(str(p)) for p in release_files}
r={'timestamp':datetime.datetime.now().astimezone().isoformat(),'reviewed_commit':'d046459; README correction 2bcaedf',
    'scope':'Confined source repair review and independently rerun launch, fixture admission, report key and refusal checks; forced-failure evidence and retained files verified. No new trajectories.',
    'source_pins':len(pins),'pin_mismatches':bad,'launch_problems':gate,'fixture_admission':admission,
    'report_witnesses_rerun':witnesses,'original_integer_key_witness_rows':len(out['dependence']),
    'fixture_600s_unavailable':True,'modal_magnitude_diagnostic':True,
    'forced_failure_evidence_and_scratch_verified':kept,'free_gb':ic.ne.s3b.free_gb(),
    'release_pins':release_pins,'pass_all':True,
    'interpretation':'Two physical states crossed with two fixed noise paths test initial-state sensitivity at this operating point. They are not four independent noise realizations, a basin search, or a contraction proof.'}
(ROOT/'notes/2026-10-23_kaiti_synthesis/ping_ic_repair_audit.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({k:r[k] for k in ['pass_all','source_pins','fixture_admission','original_integer_key_witness_rows','free_gb']},indent=2))
