"""Reconstruct the fitted tonic inputs from the published PET map without bundling it."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
NAME = '5HT2a_cimbi_hc29_beliveau.csv'
SOURCE = ('https://raw.githubusercontent.com/netneurolab/hansen_receptors/'
          'f8b41da92a733f99368c1f39d4959731aa1316c1/data/PET_parcellated/scale033/' + NAME)
SIGNATURE = '5b724b1575e3f5bff256dbe2c9ad30bd5bfc8b77b805f56db07348a6ecda651e'


def verified(payload):
    if sha256(payload).hexdigest() != SIGNATURE:
        raise ValueError('The PET file differs from the published input pinned for this study.')
    values = np.loadtxt(io.BytesIO(payload), delimiter=',')
    if values.shape != (83,) or not np.isfinite(values).all():
        raise ValueError('Expected 83 finite regional measurements.')
    return values


def prepare_tonic(cases, data, source=None):
    """Populate only the in-memory drive arrays. Check every parcel before integration."""
    if source is None:
        source = HERE / NAME
    if not source.exists():
        raise FileNotFoundError('Place the verified PET input in this folder or run '
                                'python3 receptors.py --download first. See README.md.')
    values = verified(source.read_bytes())
    with (HERE / 'regions.csv').open() as stream:
        regions = list(csv.DictReader(stream))
    labels = [r['label'] for r in regions]
    if labels != list(data['labels']) or len(labels) != 82:
        raise ValueError('Inconsistent region labels or order.')
    regions = [int(r['scale033_index']) for r in regions if r['structure'] == 'cortex']
    if len(set(regions)) != 68:
        raise ValueError('Expected 68 distinct cortical indices.')
    cortex = values[regions]
    h = np.zeros(82)
    h[:68] = (cortex - cortex.mean()) / cortex.std(ddof=0)
    for name, record in cases.items():
        model = record['setting']
        p = model['I'] + model['beta'] * h
        numeric = p.astype('<f8', copy=False)
        if sha256(numeric.tobytes()).hexdigest() != record['tonic_sha256']:
            # A different floating-point reduction can move the last bit.
            raise ValueError(f'Tonic input for {name} differs from the stored float64 digest. '
                             'Check the NumPy version and the platform before replaying.')
        data[name + '_p'] = p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--download', action='store_true', help='Fetch the pinned input from the atlas authors.')
    source.add_argument('--from-file', type=Path, help='Use an existing copy of the exact source file.')
    args = parser.parse_args()
    target = HERE / NAME
    if target.exists():
        payload = target.read_bytes()
    elif args.from_file:
        payload = args.from_file.read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=45) as response:
            payload = response.read()
    verified(payload)
    if not target.exists():
        with target.open('xb') as stream:
            stream.write(payload)
    import json
    with np.load(HERE / 'initial.npz', allow_pickle=False) as pack:
        data = {'labels': pack['labels']}
    cases = json.loads((HERE / 'cases.json').read_text())['cases']
    prepare_tonic(cases, data)
    print(f'PET input and all {len(cases)} vectors of 82 tonic inputs verified.')


if __name__ == '__main__':
    main()
