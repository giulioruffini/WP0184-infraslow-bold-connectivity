"""Saved-data review of b369221; no trajectories and no changes to the reviewed sources."""
from pathlib import Path
import contextlib, io, json, sys, tempfile, datetime
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'manuscript/code/ping'))
import r1_noise_spectrum as ns
import r1_noise_spectrum_report as rep
out=ROOT/'notes/2026-10-23_kaiti_synthesis/noise_spectrum_repair_audit.json'
b=ROOT/'notes/2026-10-23_klaus_noisespectrum'
load=lambda p:json.loads(Path(p).read_text())
m=load(b/'manifest.json');q=load(b/'queue.json')['queue'];checks=load(b/'checks.json');fixture=load(b/'fixture.json')
pins=ns._pins();bad=ns.pin_problems(m['pins'],pins)
assert not bad,bad
assert m['pins']==checks['pins']==fixture['pins']
problems=ns.launch_problems(m,q,str(b/'queue.json'),pins);assert not problems,problems
assert all(load(b/n).get('pass_all') for n in ['checks.json','fixture.json','witnesses.json','report_witnesses.json'])
src,natives,adm=rep.admit_fixture();assert adm['admitted']==3 and not adm['problems']
oldout=ns.OUT
with tempfile.TemporaryDirectory(prefix='kaiti_noisespectrum_repair_') as td:
 try:
  ns.OUT=td
  with contextlib.redirect_stdout(io.StringIO()): rw=rep.witness_main()
 finally: ns.OUT=oldout
assert rw['pass_all']
fw=load(b/'witnesses.json')['forced_failures'];kept={}
for kind in ['observation_witness','latent_identity']:
 w=fw[kind]; folder=ROOT/w['witness_dirs'][1];files=list(folder.glob('*.dat'))
 assert len(files)==7 and sum(p.stat().st_size for p in files)==w['scratch_bytes_kept']
 assert w['retire_calls']==0 and not w['archive_written'] and w['verifier_refuses']
 kept[kind]={'files':len(files),'bytes':sum(p.stat().st_size for p in files),'retire_calls':0,'archive_written':False}
release_pins={str(p.relative_to(ROOT)):ns.rc.sha(str(p)) for p in [ROOT/'manuscript/code/ping/r1_noise_spectrum.py',ROOT/'manuscript/code/ping/r1_noise_spectrum_report.py',*[b/n for n in ['manifest.json','queue.json','checks.json','fixture.json','witnesses.json','report_witnesses.json','record_diff.txt','wait_and_run.sh']]]}
r={'timestamp':datetime.datetime.now().astimezone().isoformat(),'reviewed_commit':'b369221','scope':'Source review of the two confined repair diffs plus independently rerun launch, fixture admission and saved-data report refusal checks; previous numerical-kernel review remains applicable. No new trajectories.','source_pins':len(pins),'source_pin_mismatches':bad,'launch_problems':problems,'fixture_admission':adm,'report_witnesses_rerun':rw,'forced_failure_evidence_and_scratch_verified':kept,'free_gb':ns.s3b.free_gb(),'release_pins':release_pins,'pass_all':True,'interpretation':'The input intervention is released; approximate binwise linear transfer, LP-input deconvolution and coarse leakage are not linear-regime or resolution tests. Paired input does not remove finite-realization uncertainty. Two seeds form a small reproducibility sample.'}
out.write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({'pass_all':True,'pins':len(pins),'release_pins':len(release_pins),'fixture_admitted':adm['admitted'],'report_witnesses_pass':rw['pass_all'],'free_gb':r['free_gb']},indent=2))
