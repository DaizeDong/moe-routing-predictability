#!/usr/bin/env python3
"""Linear stack on the matched N=1 fork TEST cohort of the six newer MoE models (CPU).

Same causal families and ridge/mix/stack as linear_stack.py (history, router
score, transition, hidden subspace with block/joint/stable dynamics, router
lens, next-token embedding and token table, attention), fitted on TRAIN folds
(hash >= 4 fit, 2..3 validation, < 2 meta stack) and scored on TEST against the
8-branch q8 with a 1,000-draw TEST-prompt bootstrap (seed 20261107).
Output: <out>/linear.csv (one row per predictor and layer group) and done.json.
The 'stack_all' rows give the one-step linear capture of the cross-model comparison.

Inputs come from the multi-model fork collection:
  --collection  its done.json: files[] with id, file, sha256, feature_split
  --traces      folder holding those trace NPZ files
  --prepared    folder with geometry.pt and receipt.json for this model
  --weights     checkpoint folder with model.safetensors.index.json (embedding only)
"""
# from 代码/e14_fit.py, with ridge/mix from 代码/e14_linear.py and statistics from 代码/e14_statistics.py
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from linear_stack import ridge, mix


def dense64(ids, E):
    # from 代码/e14_statistics.py (dense)
    assert np.all((ids >= 0) & (ids < E))
    y = np.zeros((*ids.shape[:-1], E), np.float64)
    np.put_along_axis(y, ids.astype(np.int64), 1, axis=-1)
    return y


def components(q, within, weights):
    # from 代码/e14_statistics.py; q[S,E], within[S] = trace of the unbiased branch covariance
    q = np.asarray(q, np.float64)
    within = np.asarray(within, np.float64)
    w = np.asarray(weights, np.float64)
    n = w.sum(-1)
    mean = (w @ q)/n[:, None]
    W = w @ within/n
    V = (w @ np.square(q).sum(-1)/n-np.square(mean).sum(-1))*n/np.maximum(n-1, 1)
    B = V-W/8
    B[n <= 1] = np.nan
    W[n <= 1] = np.nan
    return B, W


def scores(q, within, pred, weights):
    # from 代码/e14_statistics.py
    B, W = components(q, within, weights)
    n = weights.sum(-1)
    D = weights @ (np.square(np.asarray(pred)-q).sum(-1)-within/8)/n
    with np.errstate(divide='ignore', invalid='ignore'):
        return dict(B=B, W=W, D=D, rho=B/(B+W), kappa=(B-D)/(B+W), capture=(B-D)/B, brier=(D+W)/q.shape[-1])


def recall(pred, target, k, multipliers=(1, 2, 4, 8)):
    # from 代码/e14_statistics.py
    order = np.argsort(-pred, axis=-1, kind='stable')
    return np.stack([np.take_along_axis(target, order[:, :min(m*k, target.shape[-1])], axis=-1).sum(-1)/k for m in multipliers], -1)


def summary(values):
    # from 代码/e14_statistics.py
    values = np.asarray(values, np.float64)
    finite = values[1:][np.isfinite(values[1:])]
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                low=float(np.quantile(finite, .025)) if len(finite) else None,
                high=float(np.quantile(finite, .975)) if len(finite) else None, finite_bootstraps=len(finite))


def bootstrap_weights(all_ids, state_ids, counts):
    # from 代码/e14_analyze.py (weights)
    where = {pid: i for i, pid in enumerate(all_ids)}
    return np.vstack((np.ones(len(state_ids)), counts[:, [where[x] for x in state_ids]])).astype(np.float64)


def unit(value, eps):
    return value/np.sqrt(np.square(value).mean(-1, keepdims=True)+eps)


def bf16(bits):
    return (bits.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def select(raw, config, bias, k):
    """Native top-k choice, including sigmoid + correction bias and group-limited routing."""
    if config['model_type'] in ['deepseek_v2', 'gpt_oss', 'olmoe']:
        choice = raw
    else:
        choice = 1/(1+np.exp(-np.clip(raw, -80, 80)))+bias
    ng = config.get('n_group', 1)
    tg = config.get('topk_group', ng)
    if ng > tg:
        grouped = choice.reshape(-1, ng, choice.shape[-1]//ng)
        gs = np.sort(grouped, axis=-1)[:, :, -2:].sum(-1)
        ix = np.argsort(-gs, axis=-1, kind='stable')[:, :tg]
        mask = np.zeros_like(gs, dtype=bool)
        np.put_along_axis(mask, ix, True, axis=-1)
        choice = np.where(np.repeat(mask, grouped.shape[-1], -1), choice, -1e6)
    return np.argsort(-choice, axis=-1, kind='stable')[:, :k]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--collection', type=Path, required=True)
    p.add_argument('--traces', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    begin = time.time()
    done = json.loads(a.collection.read_text())
    geo = torch.load(a.prepared/'geometry.pt', map_location='cpu', weights_only=True)
    cfg_receipt = json.loads((a.prepared/'receipt.json').read_text())
    config = geo['config']
    G = geo['geometry']
    layer_ids = sorted(map(int, G))
    L = len(layer_ids)
    E = config.get('n_routed_experts', config.get('num_experts', config.get('num_local_experts')))
    k = config['num_experts_per_tok']
    eps = config['rms_norm_eps']
    V = np.stack([G[str(j)]['V'].numpy() for j in layer_ids])
    WG = np.stack([(G[str(j)]['router_weight']*G[str(j)]['gamma'][None]).numpy() for j in layer_ids])
    RB = np.stack([G[str(j)].get('router_bias', torch.zeros(E)).numpy() for j in layer_ids])
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    records, trajectories, validation_trajectories = [], [], []
    for file_number, item in enumerate(done['files']):
        if file_number % 50 == 0:
            print(a.model, 'read feature files', file_number, flush=True)
        if not item['feature_split']:
            continue
        file = a.traces/item['file']
        assert sha256(file) == item['sha256']
        with np.load(file, allow_pickle=False) as data:
            trunk = data['trunk_routes']
            fold = int(hashlib.sha256(item['id'].encode()).hexdigest()[:8], 16) % 10
            istrain = item['feature_split'] == 'train'
            if istrain and fold >= 4:
                trajectories.append((data['trunk_tokens'].copy(), trunk.copy(), data['trunk_z32'].copy()))
            if istrain and 2 <= fold < 4:
                validation_trajectories.append(data['trunk_z32'].copy())
            prefix = np.concatenate((data['prompt_routes'], trunk), 0)
            history_all = dense64(prefix, E).astype(np.float32)
            P = len(data['prompt_ids'])
            ph = history_all[:P].mean(0)
            for t in (16, 64, 256):
                if f'b{t}_routes' not in data.files or min(data[f'b{t}_lengths']) < 1:
                    continue
                assert (f'h{t}_bf16_bits' in data.files or f'h{t}_f32' in data.files) and f'fork{t}_attention' in data.files
                h = data[f'h{t}_f32'].copy() if f'h{t}_f32' in data.files else bf16(data[f'h{t}_bf16_bits'])
                assert h.shape == (L, config['hidden_size']) and np.isfinite(h).all()
                normalized = unit(h, eps)
                z = np.einsum('lh,lhr->lr', normalized, V)
                gen = history_all[P:P+t]
                current = gen[-1]
                history = [current, ph, gen.mean(0)]
                for span in (2, 8, 32, 128):
                    decay = np.exp(-1/span)
                    value = ph.copy()
                    for y in gen:
                        value = decay*value+(1-decay)*y
                    history.append(value)
                attention = data[f'fork{t}_attention'].astype(np.float64)
                assert attention.shape == (5, P+t)
                assert np.isfinite(attention).all() and np.all(attention.sum(-1) > 0)
                attention /= attention.sum(-1, keepdims=True)
                agg = np.einsum('qs,sle->qle', attention, history_all[:P+t])
                query_layers = np.asarray(cfg_receipt.get('attention_capture_layers',
                    sorted(set(round(j*(config['num_hidden_layers']-1)/4) for j in range(5)))))
                near = np.argmin(abs(query_layers[:, None]-np.asarray(layer_ids)[None]), 0)
                at = np.stack((agg[near, np.arange(L)], agg.mean(0)))
                lens = []
                for distance in (1, 4):
                    source = np.maximum(0, np.arange(L)-distance)
                    lens.append(np.einsum('lh,leh->le', normalized[source], WG)+RB)
                target = dense64(data[f'b{t}_routes'][:, 0], E)
                prob = data[f'fork{t}_next50_probs'].copy()
                assert prob.sum() <= 1.00001
                records.append(dict(pid=item['id'], t=t, train=istrain, fold=fold, current=current, raw=data[f'fork{t}_logits'].copy(),
                    history=np.stack(history), z=z, lens=np.stack(lens), attention=at, q=target.mean(0),
                    within=target.var(0, ddof=1).sum(-1), next_ids=data[f'fork{t}_next50_ids'].copy(), next_prob=prob))
    assert records and trajectories
    pid = np.asarray([r['pid'] for r in records])
    ts = np.asarray([r['t'] for r in records])
    train = np.asarray([r['train'] for r in records])
    fold = np.asarray([r['fold'] for r in records])
    fit = train & (fold >= 4)
    val = train & (fold >= 2) & (fold < 4)
    meta = train & (fold < 2)
    test = ~train
    hashes = np.asarray([int(hashlib.sha256((r['pid']+'/meta').encode()).hexdigest()[:8], 16) % 3 for r in records])
    sf = meta & (hashes != 0)
    sv = meta & ~sf
    assert min(fit.sum(), val.sum(), sf.sum(), sv.sum(), test.sum()) > 0, 'Insufficient independent TRAIN folds'
    # Joint and stabilized linear dynamics and trajectory principal components, TRAIN only.
    zall = np.stack([r['z'].reshape(-1) for r in records])
    fit_paths = [tr[2].reshape(len(tr[2]), -1) for tr in trajectories if len(tr[2]) > 1]
    val_paths = [tr.reshape(len(tr), -1) for tr in validation_trajectories if len(tr) > 1]
    X = np.concatenate([tr[:-1] for tr in fit_paths]).astype(np.float64)
    Y = np.concatenate([tr[1:] for tr in fit_paths]).astype(np.float64)
    VX = np.concatenate([tr[:-1] for tr in val_paths]).astype(np.float64)
    VY = np.concatenate([tr[1:] for tr in val_paths]).astype(np.float64)
    mean = X.mean(0)
    std = X.std(0)+1e-3
    X = (X-mean)/std
    Y = (Y-mean)/std
    VX = (VX-mean)/std
    VY = (VY-mean)/std
    yi = Y.mean(0)
    gram = X.T @ X
    rhs = X.T @ (Y-yi)
    grid = (.001, .01, .1)
    loss, matrices = [], []
    for penalty in grid:
        matrix = np.linalg.solve(gram+np.eye(len(gram))*penalty*len(X), rhs)
        matrices.append(matrix)
        loss.append(float(np.square(VX @ matrix+yi-VY).mean()))
    choice = int(np.argmin(loss))
    joint = matrices[choice]
    operator_norm = float(np.linalg.svd(joint, compute_uv=False)[0])
    caps = (.95, .99, 1.)
    stable_loss = [float(np.square(VX @ (joint/max(1, operator_norm/cap))+yi-VY).mean()) for cap in caps]
    cap = caps[int(np.argmin(stable_loss))]
    stable = joint/max(1, operator_norm/cap)
    ev, u = np.linalg.eigh(gram)
    pc = u[:, np.argsort(ev)[::-1][:32]].copy()
    global_pc = (zall-mean)/std @ pc
    joint_next = (((zall-mean)/std @ joint+yi)*std+mean).reshape(len(records), L, 32)
    stable_next = (((zall-mean)/std @ stable+yi)*std+mean).reshape(len(records), L, 32)
    np.savez(out/'joint-parameters.npz', mean=mean, std=std, A=joint, stable=stable, intercept=yi, PC=pc)
    del X, Y, VX, VY, matrices, gram, rhs
    index = json.loads((a.weights/'model.safetensors.index.json').read_text())['weight_map']
    embkey = 'model.embed_tokens.weight' if 'model.embed_tokens.weight' in index else 'model.word_embeddings.weight'
    embedding = safe_open(a.weights/index[embkey], framework='pt', device='cpu').get_tensor(embkey)
    embnorm = None
    if config['model_type'] == 'inkling2_loop_text':
        name = 'model.embed_tokens.embed_norm.weight'
        with safe_open(a.weights/index[name], framework='pt', device='cpu') as source:
            embnorm = source.get_tensor(name).float()
    mixed = []
    for r in records:
        selected = embedding[torch.from_numpy(r['next_ids'].astype(np.int64))]
        if embnorm is not None:
            native = selected.float()
            selected = (native*torch.rsqrt(native.square().mean(-1, keepdim=True)+eps)*embnorm).to(selected.dtype)
        mixed.append(unit((selected.float().numpy()*r['next_prob'][:, None]).sum(0), eps))
    mixed = np.asarray(mixed)
    test_all = [r['id'] for r in cfg_receipt['feature_membership'] if r['split'] == 'test']
    bs = np.random.default_rng(20261107).multinomial(len(test_all), np.full(len(test_all), 1/len(test_all)), size=1000)
    w = bootstrap_weights(test_all, pid[test].tolist(), bs)
    n = w.sum(-1)
    all_scores, all_recalls = {}, {}
    for j, layer in enumerate(layer_ids):
        layer_out = out/f'layer-{layer:03}'
        layer_out.mkdir(exist_ok=True)
        q = np.stack([r['q'][j] for r in records])
        within = np.asarray([r['within'][j] for r in records])
        history = np.stack([r['history'][:, j] for r in records])
        current = history[:, 0]
        z = np.stack([r['z'][j] for r in records])
        raw = np.stack([r['raw'][j] for r in records])
        lens = np.stack([r['lens'][:, j] for r in records])
        at = np.stack([r['attention'][:, j] for r in records])
        cross = np.stack([r['current'][max(j-1, 0)] for r in records])

        def probe(name, X):
            return ridge(X, q, fit, val, fit, layer_out/(name+'.npz'))

        def family(name, parts):
            return mix(parts, q, fit, val, fit, layer_out/(name+'.npz'))
        bias = G[str(layer)].get('correction_bias', torch.zeros(E)).numpy()

        def calibrated(name, value):
            return family(name, [dense64(select(value, config, bias, k), E), probe(name+'-probe', value)])
        P = {}
        P['prior'] = np.broadcast_to(q[fit].mean(0), q.shape).copy()
        P['current'] = current
        P['history'] = family('history', [history[:, i] for i in range(7)]+[np.exp(-1/13)*current+(1-np.exp(-1/13))*history[:, 1]])
        P['score'] = calibrated('score', raw)
        T = current[fit].T @ q[fit]+.001
        T /= T.sum(-1, keepdims=True)
        C = cross[fit].T @ q[fit]+.001
        C /= C.sum(-1, keepdims=True)
        P['transition'] = family('transition', [np.clip(current @ T, 0, 1), np.clip(cross @ C, 0, 1)])
        x = np.concatenate([tr[2][:-1, j] for tr in trajectories if len(tr[2]) > 1]).astype(np.float64)
        y = np.concatenate([tr[2][1:, j] for tr in trajectories if len(tr[2]) > 1]).astype(np.float64)
        xm = x.mean(0)
        ym = y.mean(0)
        A = np.linalg.solve((x-xm).T @ (x-xm)+np.eye(32)*.01*len(x), (x-xm).T @ (y-ym))
        intercept = ym-xm @ A
        B = WG[j] @ V[j]
        P['dynamics_block'] = calibrated('dynamics-block', (z @ A+intercept) @ B.T+RB[j])
        P['dynamics_joint'] = calibrated('dynamics-joint', joint_next[:, j] @ B.T+RB[j])
        P['dynamics_stable'] = calibrated('dynamics-stable', stable_next[:, j] @ B.T+RB[j])
        P['dynamics'] = family('dynamics', [P['dynamics_block'], P['dynamics_joint'], P['dynamics_stable']])
        subspace = family('subspace', [probe('local', z), probe('global', np.concatenate((z, global_pc), -1)), P['dynamics']])
        lensed = family('lens', [probe('lens1', lens[:, 0]), probe('lens4', lens[:, 1])])
        P['hidden'] = family('hidden', [subspace, lensed])
        # The label-based token table uses only base-fit TRAIN trajectories, never TEST.
        tokens = np.concatenate([tr[0] for tr in trajectories])
        routes = np.concatenate([tr[1][:, j] for tr in trajectories])
        seen, inv, counts = np.unique(tokens, return_inverse=True, return_counts=True)
        sums = np.zeros((len(seen), E), np.float32)
        for slot in range(k):
            np.add.at(sums, (inv, routes[:, slot]), 1)
        prior = sums.sum(0)/len(tokens)
        table = (sums+20*prior)/(counts[:, None]+20)
        next_table = []
        for r in records:
            ids = r['next_ids']
            loc = np.searchsorted(seen, ids)
            known = loc < len(seen)
            known[known] &= seen[loc[known]] == ids[known]
            value = np.broadcast_to(prior, (len(ids), E)).copy()
            value[known] = table[loc[known]]
            next_table.append((value*r['next_prob'][:, None]).sum(0)+(1-r['next_prob'].sum())*prior)
        next_lens = mixed @ WG[j].T+RB[j]
        P['token_next'] = family('token-next', [probe('next', next_lens), np.asarray(next_table)])
        P['attention_raw'] = np.clip(at[:, 0], 0, 1)
        P['attention'] = family('attention', [P['attention_raw'], probe('attention-near', at[:, 0]), probe('attention-mean', at[:, 1])])
        families = ['history', 'score', 'transition', 'hidden', 'token_next', 'attention']
        P['stack_history'] = mix([P[f] for f in families[:3]], q, sf, sv, meta, layer_out/'stack-history.npz')
        P['stack_all'] = mix([P[f] for f in families], q, sf, sv, meta, layer_out/'stack-all.npz')
        for name, pred in P.items():
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            all_scores.setdefault(name, []).append(scores(q[test], within[test], pred[test], w))
            all_recalls.setdefault(name, []).append(w @ recall(pred[test], q[test], k)/n[:, None])
        print(a.model, 'linear layer', layer, 'TEST prefixes', test.sum(), flush=True)
    output = []
    groups = ([('all', np.arange(L))]+[(name, np.asarray(jj)) for name, jj in zip(['early', 'middle', 'late'], np.array_split(np.arange(L), 3))]
              + [(str(layer_ids[j]), np.asarray([j])) for j in range(L)])
    for name, parts in all_scores.items():
        for label, jj in groups:
            B = np.stack([r['B'] for r in parts], 1)[:, jj].sum(-1)
            W = np.stack([r['W'] for r in parts], 1)[:, jj].sum(-1)
            D = np.stack([r['D'] for r in parts], 1)[:, jj].sum(-1)
            with np.errstate(divide='ignore', invalid='ignore'):
                values = dict(rho=B/(B+W), kappa=(B-D)/(B+W), capture=(B-D)/B, brier=(D+W)/(E*len(jj)))
            row = dict(model=a.model, N=1, predictor=name, layer=label, prompts=len(set(pid[test])), prefixes=int(test.sum()))
            for metric, value in values.items():
                s = summary(value)
                row[metric], row[metric+'_low'], row[metric+'_high'] = s['point'], s['low'], s['high']
            rr = np.stack(all_recalls[name], 1)[:, jj].mean(1)
            for bi, budget in enumerate((1, 2, 4, 8)):
                s = summary(rr[:, bi])
                row[f'recall_{budget}k'], row[f'recall_{budget}k_low'], row[f'recall_{budget}k_high'] = s['point'], s['low'], s['high']
            output.append(row)
    with (out/'linear.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    (out/'done.json').write_text(json.dumps(dict(complete=True, model=a.model, N=1, fit_rows=int(fit.sum()),
        validation_rows=int(val.sum()), meta_fit_rows=int(sf.sum()), meta_val_rows=int(sv.sum()), test_prefixes=int(test.sum()),
        bootstrap=1000, bootstrap_unit='prompt, conditional on frozen fitted heads', seconds=time.time()-begin), indent=2))


if __name__ == '__main__':
    main()
