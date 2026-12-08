#!/usr/bin/env python3
"""Train-only token -> route table (CPU).

counts[v, l, e] = how often expert e fired at layer l on token v, over the base
TRAIN folds (hash >= 2) of the hidden cache. The smoothed table
(counts + alpha * prior) / (freq + alpha) gives a route distribution per token;
the next-token expectation weights it by the top-50 next-token probabilities
and assigns the missing or unseen mass to the TRAIN prior.
Writes token_counts.npy, token_table.npz, token_next_{2,20}.npy, token_current.npy.
"""
# from 代码/step_hidden_token_v1.py
import argparse
import json
from pathlib import Path

import numpy as np

from common import DEFAULT_ROOT, MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    a = p.parse_args()
    out = a.root/'step/hidden'/a.model
    m = json.loads((out/'cache.json').read_text())
    E, L, k = m['E'], m['L'], m['k']
    rows = json.loads((out/'offsets.json').read_text())
    ids = np.concatenate([np.arange(r['start'], r['end']) for r in rows if r['train'] and r['fold'] >= 2])
    tokens = np.load(out/'full_token.npy', mmap_mode='r')
    routes = np.load(out/'full_route.npy', mmap_mode='r')
    vocab, tid, freq = np.unique(tokens[ids], return_inverse=True, return_counts=True)
    counts = np.zeros((len(vocab), L, E), np.float32)
    for j in range(L):
        yy = routes[ids, j]
        for h in range(k):
            np.add.at(counts[:, j], (tid, yy[:, h]), 1)
    prior = counts.sum(0)/len(ids)
    current = np.load(out/'token.npy')
    top = np.load(out/'top50_id.npy')
    prob = np.load(out/'top50_prob.npy')
    prob /= np.maximum(1., prob.sum(-1, keepdims=True))
    np.save(out/'token_counts.npy', counts)
    np.savez(out/'token_table.npz', vocab=vocab, freq=freq, prior=prior)
    for alpha in (2., 20.):
        table = (counts+alpha*prior)/(freq[:, None, None]+alpha)
        pred = np.empty((m['M'], L, E), np.float32)
        for b in range(0, m['M'], 32):
            t = top[b:b+32]
            pp = prob[b:b+32]
            ix = np.minimum(np.searchsorted(vocab, t), len(vocab)-1)
            known = vocab[ix] == t
            w = pp*known
            pred[b:b+32] = (table[ix]*w[..., None, None]).sum(1)+(1-w.sum(-1))[:, None, None]*prior
        np.save(out/f'token_next_{alpha:g}.npy', np.clip(pred, 0, 1))
        if alpha == 20:
            ix = np.minimum(np.searchsorted(vocab, current), len(vocab)-1)
            known = vocab[ix] == current
            np.save(out/'token_current.npy', np.where(known[:, None, None], table[ix], prior))
    (out/'token_info.json').write_text(json.dumps(dict(model=a.model, base_training_tokens=len(ids), vocabulary=len(vocab),
        causal='next-token uses the observed top-50 of the LM head at t; missing or unseen mass gets the base-TRAIN prior'), indent=2))
    print(a.model, 'token table done', flush=True)


if __name__ == '__main__':
    main()
