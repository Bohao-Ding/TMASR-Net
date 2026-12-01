"""Shared paths and read-only data for the frozen single-seed comparison."""
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT/'artifacts/external_comparison_v1'
CONFIG_PATH = PROJECT/'configs/external_comparison_v1.json'
CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
UPSTREAM = PROJECT/'.external_methods'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def admission_matches(lease, seconds_limit, ancestor_pids):
    return lease['supervisor_pid'] in ancestor_pids and lease['seconds_limit'] == seconds_limit


def split_manifest(recording):
    return PROJECT/f'paper_training_package/runs/neurofinder/{recording}/w2/bf8_d3_standard_full_reference/seed0/split.json'


def check_upstream(method):
    checkout = UPSTREAM/method
    sha = subprocess.check_output(['git', '-c', 'safe.directory='+checkout.as_posix(),
                                  '-C', str(checkout), 'rev-parse', 'HEAD']).decode().strip()
    if sha != CONFIG[method]['commit']:
        raise ValueError(f'{method}: upstream commit changed')
    return sha


def cache_path(recording, split):
    return OUTPUT/f'cache/{recording}/{split}.npy'


def prepare_cache(recording):
    import sys
    import tifffile
    sys.path.insert(0, str(PROJECT/'src'))
    from deepinterpolation_improve.experiments.paper_evidence_v1.data import find_frames, recording_normalisation
    manifest_path = split_manifest(recording)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    paths = find_frames(PROJECT/f'paper_data/processed/neurofinder/neurofinder.{recording}')
    assert len(paths) == manifest['total_frames']
    metadata_path = OUTPUT/f'cache/{recording}/metadata.json'
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        assert metadata['split_sha256'] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        return metadata
    normalisation = recording_normalisation(paths).to_dict()
    shape = tifffile.imread(paths[0]).shape
    for split, (start, end) in manifest['raw_splits'].items():
        destination = cache_path(recording, split)
        destination.parent.mkdir(parents=True, exist_ok=True)
        array = np.lib.format.open_memmap(destination, mode='w+', dtype='float32',
                                          shape=(end-start+1, *shape))
        for local, source in enumerate(paths[start:end+1]):
            array[local] = tifffile.imread(source)
        array.flush()
        del array
    metadata = dict(recording=recording, source_kind='derived_shared_cache',
                    raw_splits=manifest['raw_splits'], shape=list(shape),
                    normalisation=normalisation,
                    split_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    config_sha256=hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                    source_files=[dict(path=p.relative_to(PROJECT).as_posix(), bytes=p.stat().st_size) for p in paths])
    write_json(metadata_path, metadata)
    return metadata


def load_movie(recording, split):
    return np.load(cache_path(recording, split), mmap_mode='r')


def common_centres(n_frames):
    # Native DeepCAD-RT uses 150-frame inference tiles; exclude edge contexts.
    return np.arange(75, n_frames-75, dtype=int)


def deepcad_grid(shape):
    t, h, w = shape
    patch, gap = 150, 112
    nx, ny = (h-patch+gap)//gap, (w-patch+gap)//gap
    gap_t = int(np.floor((t-2*patch)/(np.ceil(6000/(nx*ny))-1)))
    if gap_t < 1:
        raise ValueError('Native patch grid requires a longer training block')
    return gap_t, nx*ny*((t-2*patch+gap_t)//gap_t)


def paired_block_bootstrap(values, replicates=10000, block_frames=150, seed=20261013):
    """Outer records, inner moving time blocks; columns share identical samples."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(v, dtype=float) for v in values]
    if not arrays or any(v.ndim != 2 or len(v) == 0 or not np.isfinite(v).all() for v in arrays):
        raise ValueError('Expected finite nonempty frame-by-method arrays')
    if len({v.shape[1] for v in arrays}) != 1:
        raise ValueError('Method columns differ')
    draws = np.empty((replicates, arrays[0].shape[1]))
    for i in range(replicates):
        means = []
        for record in rng.integers(len(arrays), size=len(arrays)):
            data = arrays[record]
            n = len(data)
            length = min(block_frames, n)
            starts = rng.integers(0, n-length+1, size=int(np.ceil(n/length)))
            indices = np.concatenate([np.arange(start, start+length) for start in starts])[:n]
            means.append(data[indices].mean(axis=0))
        draws[i] = np.mean(means, axis=0)
    return draws
