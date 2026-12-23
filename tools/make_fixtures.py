"""Write the test fixtures: two small .tgs files encoded by TEA and what TEA's decoder reads from them.

Run with a checkout of the Trajectory Encoder Agent (branch with the splats scope) on the path:

    TEA_DIR=/path/to/trajectory-encoder-agent python tools/make_fixtures.py

For each scene (`plain`: positions and rotations; `scale`: Gaussians that also change size; `dc`: Gaussians whose base
colour changes, the SH rest held at its time mean) it writes
`tests/fixtures/<scene>.tgs` and `tests/fixtures/<scene>.json`. The JSON holds, per block and field, the SHA-256 of the
moving rows' samples as little-endian float32 [moving rows, frames, 3] in stored order; the SHA-256 of the static
rows' state per field; and the appearance as numbers (the higher SH coefficients per Gaussian, `rest`, as TEA expands
them from the palette), which the test compares within a float32 rounding.
"""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

TEA = Path(os.environ['TEA_DIR']).resolve()
sys.path.insert(0, str(TEA))
from trajectory_agent.splats import select_splat_encoder  # noqa: E402
from trajectory_codec.splats import archive  # noqa: E402

spec = importlib.util.spec_from_file_location('example', TEA / 'scripts' / 'make_splat_example.py')
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)

OUT = Path(__file__).resolve().parent.parent / 'tests' / 'fixtures'
ROWS, FRAMES = 600, 40
EPSILON = dict(position=0.002, rotvec=0.004)


def sha(values):
    return hashlib.sha256(np.ascontiguousarray(values, '<f4').tobytes()).hexdigest()


def numbers(values):
    return None if values is None else np.asarray(values, np.float64).ravel().tolist()


def write(name, scale=False, dc=False):
    position, rotvec, _, _, ply = example.scene(ROWS, FRAMES, sh_degree=2, seed=7)
    epsilon = dict(EPSILON)
    options = {}
    if scale:
        epsilon['scale'] = 0.0005
        options['scale'] = example.scale_field(ply, FRAMES)
    if dc:
        sh = example.sh_field(ply, FRAMES)
        epsilon['dc'] = 0.02
        options['dc'] = np.ascontiguousarray(sh[:, :, 0, :])
        options['rest'] = sh[:, :, 1:, :].mean(axis=1).transpose(0, 2, 1).astype(np.float32)
    blob, _ = select_splat_encoder(
        position, rotvec, ply, epsilon, allow_reorder=True, profile='fast', palette_entries=16, kmeans_iters=2,
        **options,
    )
    index, start = archive.read(blob)
    ref = archive.reference(blob, index, start)
    blocks = []
    for block, decoded in archive.iter_blocks(blob, index, start):
        blocks.append({field: sha(values) for field, values in decoded.items()})
    a = ref['attributes']
    expected = dict(
        rows=index['rows'], static_rows=index['static_rows'], frames=index['frames'], fields=list(index['epsilon']),
        blocks=blocks,
        static={key[len('static_'):]: sha(values) for key, values in ref.items() if key.startswith('static_')},
        attributes=dict(log_scale=numbers(a['log_scale']), dc=numbers(a['dc']), opacity=numbers(a['opacity']),
                        rest=numbers(a.get('rest'))),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + '.tgs')).write_bytes(blob)
    (OUT / (name + '.json')).write_text(json.dumps(expected) + '\n')
    print(name, len(blob), 'bytes,', index['static_rows'], 'static rows of', index['rows'])


if __name__ == '__main__':
    write('plain')
    write('scale', scale=True)
    write('dc', dc=True)
