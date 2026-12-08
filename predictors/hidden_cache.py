#!/usr/bin/env python3
"""Compact, causal step cache of the 400-sequence cohort per model (CPU; no raw hidden states).

Reads the compact features (capture_step_features.py, <root>/step/feat/<model>)
and the original teacher-forced capture (prompt histogram, router candidates).
For up to 16 seeded decision positions t per sequence it stores the signal
families used by the linear stack and their targets at every horizon:

  history: current route, prompt histogram, generated-prefix mean, previous route,
           EMA8/32/128 (and their one-step-older versions)
  router:  raw router logits at t
  hidden:  z = 32-dim router row-space projection of the RMS-normalized h, zprev
  lens:    router lens from layer l-1 (lens1) and l-4 (lens4), cross-layer lenses
  token:   next-token embedding score, top-50 ids and probabilities, current token
  attention: attention-weighted earlier routes at three sampled layers
  targets: route at t+N for N in 1..64, and the native routing distribution q

Full per-token z / route / token arrays (full_*) feed route_dynamics.py and token_table.py.
Fold of a prompt = sha256(prompt id) mod 10:
  TRAIN hash < 2: stack only; 2..3: family selection; 4..9: family fit;
  the chosen families are refit on hash >= 2.
"""
# from 代码/step_hidden_cache_v1.py
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit, logit, softmax

from common import DEFAULT_ROOT, MODELS, decision_positions, dense, records
from scorer import HORIZONS


def fold(pid):
    return int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16) % 10


def native(g, model):
    q = softmax(g, axis=-1) if model.startswith('Qwen') else expit(g)
    return q/np.maximum(q.sum(-1, keepdims=True), 1e-20)


def proxy(ci, cs, E, bias, model):
    """Fallback logits from the stored router candidates when full logits are missing."""
    cs = cs.astype(np.float32)
    if model.startswith('Qwen'):
        tail = np.maximum(1-cs.sum(-1), 1e-7)/(E-ci.shape[-1])
        q = np.broadcast_to(tail[..., None], (*ci.shape[:-1], E)).copy()
        np.put_along_axis(q, ci.astype(int), cs, axis=-1)
        q /= q.sum(-1, keepdims=True)
        return np.log(np.maximum(q, 1e-9))
    raw = np.maximum(cs-np.take_along_axis(np.broadcast_to(bias, (*ci.shape[:-1], E)), ci.astype(int), -1), 1e-7)
    tail = .5*np.where(cs > 0, raw, np.inf).min(-1)
    s = np.broadcast_to(tail[..., None], (*ci.shape[:-1], E)).copy()
    np.put_along_axis(s, ci.astype(int), np.where(cs > 0, raw, tail[..., None]), axis=-1)
    return logit(np.clip(s, 1e-7, 1-1e-7))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('model', choices=MODELS)
    a.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    args = a.parse_args()
    model, root = args.model, args.root
    p = root/'step/feat'/model
    m = json.loads((p/'manifest.json').read_text())
    rows = m['sequences']
    L, E, k = len(m['moe_layers']), m['E'], m['k']
    o = root/'step/hidden'/model
    o.mkdir(parents=True, exist_ok=True)
    geo = np.load(o/'geometry.npz')
    meta = json.loads((o/'geometry.json').read_text())
    original = {(r['id'], r['sample']): (path, r) for path, r in records(root, model, 'free')}
    M = sum(min(16, r['generated_length']-1) for r in rows)
    T = sum(r['generated_length'] for r in rows)
    specs = dict(current=(M, L, E), prompt=(M, L, E), prefix=(M, L, E), previous=(M, L, E), past_prefix=(M, L, E),
                 raw=(M, L, E), next_embed=(M, L, E), lens1=(M, L, E), lens4=(M, L, E), cross_lens=(M, 3, L, E),
                 att=(M, 3, E), z=(M, L, 32), zprev=(M, L, 32), full_z=(T, L, 32), full_route=(T, L, k),
                 full_token=(T,), top50_id=(M, 50), top50_prob=(M, 50), current_target=(M, L, k),
                 target=(M, 7, L, k), qtarget=(M, 7, L, E), valid=(M, 7), token=(M,))
    for tau in (8, 32, 128):
        specs[f'ema{tau}'] = (M, L, E)
        specs[f'past_ema{tau}'] = (M, L, E)
    dtype = {name: np.float32 for name in specs}
    for name in ['full_route', 'current_target', 'target']:
        dtype[name] = np.uint8
    for name in ['full_token', 'top50_id', 'token']:
        dtype[name] = np.int32
    dtype['valid'] = bool
    ar = {n: np.lib.format.open_memmap(o/(n+'.npy'), mode='w+', dtype=dtype[n], shape=shape) for n, shape in specs.items()}
    pairs = {tuple(pair): i for i, pair in enumerate(m['lens_pairs'])}
    exact = np.zeros((3, L), bool)

    def one(job):
        si, r, offset, start = job
        n = r['generated_length']
        t = decision_positions(r)
        sl = slice(offset, offset+len(t))
        fs = slice(start, start+n)
        path, rr = original[r['id'], r['sample']]
        with np.load(path) as old, np.load(p/r['file']) as z:
            assert np.array_equal(z['token_id'], old['token_id'][rr['prompt_length']:rr['prompt_length']+n])
            h = z['row'].astype(np.float32)/np.sqrt(z['rms'].astype(np.float32)[..., None]**2+meta['norm_eps'])
            route = z['topk_idx']
            y = dense(route, E)
            ph = old['histogram'][0].astype(np.float32)/rr['prompt_length']
            if 'router_logits' in z.files:
                raw = z['router_logits'].astype(np.float32)
            else:
                pl = rr['prompt_length']
                raw = proxy(old['candidate_idx'][pl:pl+n], old['candidate_score'][pl:pl+n], E, geo['bias'], model)
            q = native(raw, model)
            ar['full_z'][fs] = h
            ar['full_route'][fs] = route
            ar['full_token'][fs] = z['token_id']
            ar['z'][sl] = h[t]
            ar['zprev'][sl] = h[np.maximum(t-1, 0)]
            ar['zprev'][offset+np.flatnonzero(t == 0)] = 0
            ar['raw'][sl] = raw[t]
            ar['current_target'][sl] = route[t]
            ar['current'][sl] = y[t]
            ar['prompt'][sl] = ph
            pref = y.cumsum(0)/(np.arange(n, dtype=np.float32)+1)[:, None, None]
            ar['prefix'][sl] = pref[t]
            ar['past_prefix'][sl] = np.concatenate([ph[None], pref])[t]
            prev = np.concatenate([dense(old['topk_idx'][rr['prompt_length']-1:rr['prompt_length']], E), y[:-1]])
            ar['previous'][sl] = prev[t]
            for tau in (8, 32, 128):
                decay = np.float32(np.exp(-1/tau))
                v, _ = lfilter(np.array([1-decay], np.float32), np.array([1, -decay], np.float32), y, axis=0, zi=(ph*decay)[None])
                ar[f'ema{tau}'][sl] = v[t]
                ar[f'past_ema{tau}'][sl] = np.concatenate([ph[None], v])[t]
            lens = z['lens'][t].astype(np.float32)
            own = np.einsum('nlr,ler->nle', h[t], geo['B'])
            for j, J in enumerate(m['moe_layers']):
                ar['lens1'][sl, j] = lens[:, pairs[J-1, J]] if (J-1, J) in pairs else own[:, j]
                ar['lens4'][sl, j] = lens[:, pairs[J-4, J]] if (J-4, J) in pairs else ar['lens1'][sl, j]
                for di, d in enumerate((1, 2, 4)):
                    if j < d:
                        ar['cross_lens'][sl, di, j] = 0
                        continue
                    source = m['moe_layers'][j-d]
                    exact[di, j] = (source, J) in pairs
                    cross = geo['Wt'][j] @ geo['V'][j-d]
                    ar['cross_lens'][sl, di, j] = lens[:, pairs[source, J]] if exact[di, j] else h[t, j-d] @ cross.T
            ar['att'][sl] = z['attention_route'][t]
            ar['next_embed'][sl] = z['next_embed_score'][t]
            ar['top50_id'][sl] = z['top50_id'][t]
            ar['top50_prob'][sl] = z['top50_prob'][t]
            ar['token'][sl] = z['token_id'][t]
            for ni, N in enumerate(HORIZONS):
                ar['valid'][sl, ni] = t+N < n
                ix = np.minimum(t+N, n-1)
                ar['target'][sl, ni] = route[ix]
                ar['qtarget'][sl, ni] = q[ix]

    pid, seq, tt, train, folds, offsets, jobs = [], [], [], [], [], [], []
    start = offset = 0
    for si, r in enumerate(rows):
        n = r['generated_length']
        t = decision_positions(r)
        jobs.append((si, r, offset, start))
        pid.extend([r['id']]*len(t))
        seq.extend([si]*len(t))
        tt.extend(t.tolist())
        train.extend([r['split'] == 'train']*len(t))
        folds.extend([fold(r['id'])]*len(t))
        offsets.append(dict(start=start, end=start+n, train=r['split'] == 'train', fold=fold(r['id']), id=r['id'], sample=r['sample']))
        start += n
        offset += len(t)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, jobs))
    for v in ar.values():
        v.flush()
    np.savez(o/'index.npz', pid=np.asarray(pid), seq=np.asarray(seq), t=np.asarray(tt), train=np.asarray(train),
             fold=np.asarray(folds), cross_exact=exact)
    (o/'offsets.json').write_text(json.dumps(offsets))
    info = dict(model=model, M=M, T=T, L=L, E=E, k=k, layers=m['moe_layers'], full_logits=bool(m.get('full_router_logits', False)),
                sampled_attention_layers=m['attention_layers'], train_sequences=sum(r['split'] == 'train' for r in rows),
                test_sequences=sum(r['split'] == 'test' for r in rows),
                folds='train hash%10<2: stack only; 2..3: family selection; 4..9: family fit; chosen families refit hash>=2',
                horizons=HORIZONS, decision_positions='same seeded up-to-16 positions per sequence, all horizons reuse them')
    (o/'cache.json').write_text(json.dumps(info, indent=2))
    print(model, 'cache done', flush=True)


if __name__ == '__main__':
    main()
