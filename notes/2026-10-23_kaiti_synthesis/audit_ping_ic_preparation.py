"""Saved-data audit of ab68e2f; no new trajectory and no edits to the reviewed source."""
from pathlib import Path
import contextlib,io,json,sys,tempfile,datetime
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'manuscript/code/ping'))
import r1_ping_ic as ic
import r1_ping_ic_report as rep
b=ROOT/'notes/2026-10-23_klaus_pingic';load=lambda p:json.loads(Path(p).read_text())
m=load(b/'manifest.json');q=load(b/'queue.json')['queue'];checks=load(b/'checks.json');fix=load(b/'fixture.json')
pins=ic._pins();bad=ic.pin_problems(m['pins'],pins);assert not bad
assert m['pins']==checks['pins']==fix['pins'];gate=ic.launch_problems(m,q,str(b/'queue.json'),pins);assert not gate,gate
src,natives,admission=rep.admit_fixture();assert admission['admitted']==2
# Reuse one saved record in all four slots to test report indexing, not scientific independence.
# The API's production keys are integer state seeds. Every valid 2x2 input requires 32 dependence rows.
synthetic={(st,sd):src[4203,4201] for st in (4203,4204) for sd in (4201,4202)}
nb={sd:natives[4201] for sd in (4201,4202)}
with tempfile.TemporaryDirectory(prefix='kaiti_pingic_keys_') as td:
 with contextlib.redirect_stdout(io.StringIO()):out=rep.report(synthetic,nb,dict(admission,declared=4,admitted=4),td,tag='_synthetic_keys')
expected=2*2*len(rep.OBS)*2
r={'timestamp':datetime.datetime.now().astimezone().isoformat(),'reviewed_commit':'ab68e2f','source_pins':len(pins),'pin_mismatches':bad,'launch_problems':gate,'fixture_admission':admission,'report_integer_key_witness':{'purpose':'Only indexing: the same accepted compressed record is deliberately reused under all four integer state/path keys. No new simulation or scientific replication is implied.','expected_dependence_rows':expected,'actual_dependence_rows':len(out['dependence']),'defect_reproduced':len(out['dependence'])!=expected},'startup_retirement_gate_source_review':{'witness_computed':True,'worker_raises_when_witness_false':False,'scratch_retirement_depends_on_component_closure_only':True,'parent_rejects_startup_after_retirement':True},'fixture_startup_labels':{'requested_600s_outside_300s_fixture':True,'nearest_time_is_silently_substituted':True},'release':False}
(ROOT/'notes/2026-10-23_kaiti_synthesis/ping_ic_preparation_audit.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
