"""Verify this entire archive, then run its portable numerical checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def verify(only_hashes=False):
    if not __debug__:
        raise RuntimeError('Run without -O so that all numerical assertions are active.')
    plan = json.loads((HERE / 'contents.json').read_text())
    for name, signature in plan['sha256'].items():
        item = HERE / name
        if not item.resolve().is_relative_to(HERE) or item.is_symlink():
            raise ValueError(f'Unexpected path {item}')
        if hashlib.sha256(item.read_bytes()).hexdigest() != signature:
            raise ValueError(f'Digest mismatch for {item}')
    print('All', len(plan['sha256']), 'file digests match.', flush=True)
    if only_hashes:
        return
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        env[key] = '1'
    for entry in plan['checks']:
        script = HERE / entry
        print('\nChecking', entry, flush=True)
        subprocess.run([sys.executable, '-E', '-s', '-B', script.name],
                       cwd=script.parent, env=env, check=True)
    print('\nVerified', plan['title'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hashes', action='store_true', help='Check file integrity only.')
    verify(parser.parse_args().hashes)
