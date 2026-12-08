#!/usr/bin/env python3
"""Centered joint linear dynamics of the route subspace (CPU).

The state is z (all MoE layers x 32 router row-space coordinates), standardized
on TRAIN. A ridge regression z_{t+1} = z_t A is fitted on TRAIN hash >= 4,
its penalty chosen on hash 2..3 from (1e-4, 1e-3, 1e-2), then refit on hash >= 2.
Also saves a spectrally capped copy (radius 0.999), a block-diagonal per-layer
control, the top-64 principal directions, and A**N for every horizon.
Writes dynamics.npz, powers_{joint,stable,block}.npy, dyn_*.npy, global_pc.npy, dynamics.json.
"""
# from 代码/step_hidden_dynamics_v1.py
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from common import DEFAULT_ROOT, MODELS
from scorer import HORIZONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    a = p.parse_args()
    o = a.root/'step/hidden'/a.model
    m = json.loads((o/'cache.json').read_text())
    L = m['L']
    D = L*32
    full = np.load(o/'full_z.npy', mmap_mode='r')
    offsets = json.loads((o/'offsets.json').read_text())
    pairs = [np.arange(r['start'], r['end']-1) for r in offsets if r['train'] and r['fold'] >= 2]
    fit = np.concatenate([np.arange(r['start'], r['end']-1) for r in offsets if r['train'] and r['fold'] >= 4])
    select = np.concatenate([np.arange(r['start'], r['end']-1) for r in offsets if r['train'] and 2 <= r['fold'] < 4])
    allbase = np.concatenate(pairs)
    mean = np.mean(full[fit].reshape(-1, D), axis=0, dtype=np.float64)
    std = np.std(full[fit].reshape(-1, D).astype(np.float64), axis=0)+1e-3

    def stats(ids):
        gram = np.zeros((D, D))
        rhs = np.zeros((D, D))
        for b in range(0, len(ids), 4096):
            ix = ids[b:b+4096]
            x = (full[ix].reshape(-1, D)-mean)/std
            y = (full[ix+1].reshape(-1, D)-mean)/std
            gram += x.T @ x
            rhs += x.T @ y
        return gram, rhs
    begin = time.perf_counter()
    g, r = stats(fit)
    val = np.sort(np.random.default_rng(20261105).choice(select, min(4096, len(select)), replace=False))
    xv = (full[val].reshape(-1, D)-mean)/std
    yv = (full[val+1].reshape(-1, D)-mean)/std
    losses = {}
    for lam in (1e-4, 1e-3, 1e-2):
        A = np.linalg.solve(g+np.eye(D)*lam*len(fit), r)
        losses[str(lam)] = float(np.mean((xv @ A-yv)**2))
    lam = float(min(losses, key=losses.get))
    mean = np.mean(full[allbase].reshape(-1, D), axis=0, dtype=np.float64)
    std = np.std(full[allbase].reshape(-1, D).astype(np.float64), axis=0)+1e-3
    g, r = stats(allbase)
    A = np.linalg.solve(g+np.eye(D)*lam*len(allbase), r).astype(np.float32)
    eig = np.linalg.eigvals(A)
    rho = float(np.abs(eig).max())
    Astable = A*min(1., .999/max(rho, 1e-9))
    Ablock = np.zeros((D, D), np.float32)
    for j in range(L):
        s = slice(j*32, (j+1)*32)
        Ablock[s, s] = np.linalg.solve(g[s, s]+np.eye(32)*lam*len(allbase), r[s, s])
    vals, U = eigh(g, subset_by_index=(D-64, D-1))
    pc = U[:, ::-1].astype(np.float32)
    X = np.load(o/'z.npy').reshape(-1, D)
    Xp = np.load(o/'zprev.npy').reshape(-1, D)
    ix = np.load(o/'index.npz')
    Xp[ix['t'] == 0] = mean
    X = ((X-mean)/std).astype(np.float32)
    Xp = ((Xp-mean)/std).astype(np.float32)
    np.save(o/'global_pc.npy', X @ pc)
    np.save(o/'dyn_prev.npy', ((Xp @ A)*std+mean).reshape(-1, L, 32).astype(np.float32))
    for name, mat in [('joint', A), ('stable', Astable), ('block', Ablock)]:
        arr = np.lib.format.open_memmap(o/('dyn_'+name+'.npy'), mode='w+', dtype=np.float32, shape=(m['M'], 7, L, 32))
        powers = []
        for ni, N in enumerate(HORIZONS):
            power = np.linalg.matrix_power(mat, N)
            powers.append(power)
            arr[:, ni] = ((X @ power)*std+mean).reshape(-1, L, 32)
        arr.flush()
        np.save(o/('powers_'+name+'.npy'), np.stack(powers))
    np.savez(o/'dynamics.npz', A=A, A_stable=Astable, A_block=Ablock, mean=mean, std=std, global_pc=pc)
    info = dict(model=a.model, D=D, base_pairs=len(allbase), fit_pairs=len(fit), selection_pairs=len(select),
                chosen_lambda=lam, validation_state_mse=losses, spectral_radius=rho, unstable_modes=int((np.abs(eig) >= 1).sum()),
                convention='row vectors: standardized centered z_next = z @ A',
                fit_and_prediction_wall_seconds=time.perf_counter()-begin)
    (o/'dynamics.json').write_text(json.dumps(info, indent=2))
    print(a.model, 'dynamics done', D, rho, flush=True)


if __name__ == '__main__':
    main()
