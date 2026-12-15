"""Verify the MICA-MICs model choices and the main numerical experiments."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(folder, script, *args):
    env = os.environ.copy()
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        env[name] = '1'
    subprocess.run([sys.executable, '-E', '-s', '-B', script, *args],
                   cwd=ROOT/folder, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--hashes',action='store_true',help='Check the repository manifest only.')
    mode.add_argument('--smoke',action='store_true',help='Also integrate the first second of the twelve fits.')
    mode.add_argument('--full',action='store_true',help='Also integrate the twelve full 4,100 s trajectories.')
    parser.add_argument('--extended',action='store_true',
                        help='Also check local stability, nonlinear expansion and finite scans.')
    parser.add_argument('--plots',type=Path,help='Generate selected panels in a new output directory.')
    parser.add_argument('--cache',type=Path,help='Recompute empirical FC and intervals from cached participant data.')
    args = parser.parse_args()
    if args.hashes and (args.cache or args.extended or args.plots):
        parser.error('Use --hashes on its own.')
    if not __debug__:
        parser.error('Use Python with assertions enabled.')
    if (args.extended or args.smoke or args.full) and not (ROOT/'fit/replay/5HT2a_cimbi_hc29_beliveau.csv').is_file():
        parser.error('See fit/replay/README.md to obtain the cortical receptor atlas input.')
    entries = (ROOT/'MANIFEST.sha256').read_text().splitlines()
    for line in entries:
        expected, file = line.split('  ', 1)
        path = ROOT/file
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise ValueError(f'Unexpected path {file}')
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'File changed since release preparation. Check {file}')
    print(f'Checked all {len(entries)} entries in the manifest.',flush=True)
    if args.hashes:
        return
    for folder in ('fit','interventions','mechanisms'):
        run(folder, 'verify.py')
    if args.cache:
        run('fit','article.py','--cache',str(args.cache.resolve()))
    if args.extended:
        run('fit/local','audit.py')
        run('fit/local','check.py')
        run('mechanisms/controls','finite_scans.py')
        run('interventions/phases','check_expansion.py')
    if args.plots:
        run('mechanisms/plots','panels.py',str(args.plots.resolve()))
    if args.smoke or args.full:
        run('fit/replay','simulate.py','both',*(['--smoke'] if args.smoke else []))
    print('All requested checks passed.')


if __name__ == '__main__':
    main()
