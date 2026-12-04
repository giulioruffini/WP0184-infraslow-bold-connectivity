"""Saved-data audit of e423698. No trajectories or helper-owned files are changed."""
from pathlib import Path
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'manuscript/code/ping'))
import r1_noise_ens as ne
import r1_noise_ens_report as report


def main():
    folder = Path(ne.OUT)
    manifest = json.loads((folder / 'manifest.json').read_text())
    queue_path = folder / 'queue.json'
    cases = json.loads(queue_path.read_text())['queue']
    pins = ne._pins()
    problems = ne.launch_problems(manifest, cases, str(queue_path), pins)
    assert not problems, problems
    assert len(cases) == 8 and len(pins) == 108
    declared = [dict(id=c['id'], model=c['model'], seed=ne.case_seed(c)) for c in cases]
    assert declared == manifest['declared']
    refusal = {}
    for key in ('driver_sha256', 'queue_sha256'):
        changed = copy.deepcopy(manifest)
        changed[key] = '0' * 64
        refusal[key] = ne.launch_problems(changed, cases, str(queue_path), pins)
        assert refusal[key]
    changed_pins = dict(pins)
    changed_pins['manuscript/code/ping/r1_slcal.py'] = '0' * 64
    refusal['source_pin'] = ne.launch_problems(manifest, cases, str(queue_path), changed_pins)
    assert refusal['source_pin']
    fixture = json.loads((folder / 'fixture.json').read_text())
    fixture_rows = []
    for row in fixture['rows']:
        cid = row['id']
        c = json.loads((Path(ne.FIX_DIR) / 'cases' / (cid + '.json')).read_text())
        result = json.loads((Path(ne.FIX_DIR) / 'results' / (cid + '.json')).read_text())
        ok, archive, pr = ne.verify_record(c, result, ne.FIX_DIR, 0, None)
        assert ok and not pr
        alterations = {'release': 'audit-wrong-release', 'windows': [[0, 1], [1, 2]],
                      ('seed' if c['model'] == 'ping' else 'noise_seed'): 9999}
        refused = {}
        for key, value in alterations.items():
            test = dict(c, **{key: value})
            accepted, _, reasons = ne.verify_record(test, result, ne.FIX_DIR, 0, None)
            assert not accepted
            refused[key] = reasons
        left = ne.scratch_left(cid, ne.FIX_SCRATCH)
        assert not left
        fixture_rows.append(dict(id=cid, accepted=ok, archive=archive, refused=refused, scratch_left=left))
    assert len(fixture_rows) == 4
    assert ne.duplicate_launch([dict(kind='block_open', release='audit')], 'audit')

    with tempfile.TemporaryDirectory(prefix='noise-repair-audit-') as tmp:
        old_out = report.ENS
        report.ENS = tmp
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                witnesses = report.witness_main()
                src, admission = report.sources_reviewed()
                regenerated = report.report(src, admission, tmp, 'Audit of reviewed paired records', tag='_audit')
        finally:
            report.ENS = old_out
    assert witnesses['pass_all']
    saved = json.loads((folder / 'ensemble_report_reviewed_dryrun.json').read_text())
    for key in ('records', 'within', 'cross', 'ensemble'):
        assert regenerated[key] == saved[key], key
    closure = max(r['closure'] for r in regenerated['records'])
    power_witness = max(r['component_power_witness_max_rel'] for r in regenerated['records'])
    # Independently recover local-plus-incoming power from the known Hann scale.
    independent_power_error = []
    for source in regenerated['sources'].values():
        with np.load(ROOT / source['archive']) as archive:
            local_incoming = archive['bold_component_coef'][0] + archive['bold_component_coef'][1]
            expected = (4 / 3) * 1e-12 * np.sum(np.abs(local_incoming) ** 2, axis=-1)
        actual = report.load_record(source['archive'], source['sha256'])['power_nodes']['BOLD_local_incoming']
        err = float(np.max(np.abs(actual / expected - 1)))
        independent_power_error.append(err)
        assert err < 1e-12
    bold_cross = [r for r in regenerated['cross'] if r['observable'] == 'BOLD']
    ranges = {name: [min(r['r'] for r in bold_cross if r['shared_path'] == shared),
                     max(r['r'] for r in bold_cross if r['shared_path'] == shared)]
              for name, shared in [('shared', True), ('crossed', False)]}
    out = dict(reviewed_commit='e423698', source_pins=len(pins), launch_problems=problems,
               declared_cases=declared, launch_refusals=refusal, fixture_records=fixture_rows,
               report_refusal_witnesses=witnesses, reviewed_dryrun_numeric_rows_exact=True,
               component_closure_max=closure, component_power_witness_max=power_witness,
               independent_component_power_max_relative_error=max(independent_power_error),
               total_bold_cross_ranges=ranges, free_gb=ne.s3b.free_gb(),
               requirements=manifest['requirements'], new_trajectories=0,
               release_pins={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in [ROOT / 'manuscript/code/ping/r1_noise_ens.py',
                                       ROOT / 'manuscript/code/ping/r1_noise_ens_report.py'] +
                                      [folder / name for name in ('manifest.json', 'queue.json', 'checks.json', 'fixture.json', 'witnesses.json', 'report_witnesses.json')]})
    destination = Path(__file__).with_suffix('.json')
    destination.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: out[k] for k in ('source_pins', 'launch_problems', 'reviewed_dryrun_numeric_rows_exact',
                                        'component_closure_max', 'component_power_witness_max',
                                        'independent_component_power_max_relative_error', 'total_bold_cross_ranges',
                                        'free_gb', 'new_trajectories')}, indent=2))


if __name__ == '__main__':
    main()
