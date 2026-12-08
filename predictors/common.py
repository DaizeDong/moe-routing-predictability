"""Shared helpers for the step-level predictors.

Every script in this folder reads and writes under a single data root
(``--root``, default ``data`` relative to the working directory) with the
layout described in README.md. Nothing here touches the network.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

# Short names used for folders, mapped to the Hugging Face repository ids.
MODELS = {
    'Qwen3-Instruct-2507': 'Qwen/Qwen3-30B-A3B-Instruct-2507',
    'Qwen3-Thinking-2507': 'Qwen/Qwen3-30B-A3B-Thinking-2507',
    'Moonlight-Instruct': 'moonshotai/Moonlight-16B-A3B-Instruct',
    'Instella-SFT': 'amd/Instella-MoE-16B-A3B-SFT',
    'Instella-Think': 'amd/Instella-MoE-16B-A3B-Think',
}
# Folder names of the experiment-10 fork captures under <root>/fork/.
FORK_DIRS = {name: repo.split('/')[1] for name, repo in MODELS.items()}

DEFAULT_ROOT = Path('data')


def sha(path):
    """SHA-256 of a file, streamed."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_text(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def atomic(path, value):
    """Write JSON through a temporary file so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def save_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **values)
    temp.replace(path)


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))


def dense(ids, E):
    """Top-k expert ids [..., k] -> binary activation indicators [..., E]."""
    # from 代码/step_history_v1.py
    result = np.zeros((*ids.shape[:-1], E), np.float32)
    np.put_along_axis(result, ids.astype(np.int64), 1, axis=-1)
    return result


def decision_positions(row, count=16, salt='20261105'):
    """Seeded decision positions of one sequence (sampled without replacement from 0..n-2).

    salt '20261105' gives the frozen experiment-11 TEST positions; the training
    sampler of the streaming heads uses salt 'nl/20261107'.
    """
    # from 代码/step_hidden_cache_v1.py and 代码/step_nonlinear_v1.py
    n = len(row['gen_ids']) if 'gen_ids' in row else row['generated_length']
    seed = int(hashlib.sha256(f"{salt}/{row['id']}/{row['sample']}".encode()).hexdigest()[:16], 16)
    return np.sort(np.random.default_rng(seed).choice(n-1, min(count, n-1), replace=False))


def records(root, model, mode='free'):
    """Iterate (npz path, metadata row) over the teacher-forced capture of the clean generations.

    Layout: <root>/tf/<model>/manifest.json lists slices under manifest[mode]['slices'];
    each slice folder holds meta*.parquet (one row per sequence, with a 'shard' file
    name) and the per-shard NPZ files written by the experiment 2/3 capture.
    """
    # from 代码/denoise_v2.py (manifests, records)
    import pyarrow.parquet as pq
    base = Path(root)/'tf'/model
    top = json.loads((base/'manifest.json').read_text())
    for item in top[mode]['slices']:
        folder = (base/item['manifest']).parent
        for row in pq.read_table(next(folder.glob('meta*.parquet'))).to_pylist():
            yield folder/row['shard'], row


def find_moe_layers(model):
    """(decoder index, router module) for every MoE layer of a Hugging Face model."""
    # from 代码/capture.py
    out = []
    for i, layer in enumerate(model.model.layers):
        gate = getattr(layer.mlp, 'gate', None)
        if gate is not None and hasattr(gate, 'weight') and gate.weight.shape[0] in (64, 128, 256):
            out.append((i, gate))
    return out


def step_cache():
    """DynamicCache that also answers the pre-4.56 get_usable_length call.

    The pinned Moonlight and Instella remote code still uses that API. Dynamic
    caches are unbounded, so every cached token remains usable.
    """
    # from 代码/step_features_v1.py (StepCache)
    from transformers.cache_utils import DynamicCache

    class StepCache(DynamicCache):
        def get_usable_length(self, new_seq_length, layer_idx=0):
            return self.get_seq_length(layer_idx)
    return StepCache()


def attention_implementation(model):
    """Moonlight's remote code needs eager attention; the others use SDPA."""
    return 'eager' if 'Moonlight' in model else 'sdpa'


def reference_rho(path, horizons):
    """Experiment-10 ceiling rho(N) per model: layer 'all', cohort 'horizon_complete'."""
    import csv
    wanted = set(map(str, horizons))
    return {(r['model'], int(r['N'])): float(r['rho']) for r in csv.DictReader(Path(path).open())
            if r['layer'] == 'all' and r['cohort'] == 'horizon_complete' and r['N'] in wanted}
