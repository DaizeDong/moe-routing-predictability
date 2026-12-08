#!/usr/bin/env python3
"""Distill the frozen best heads into small students (CPU only).

Stages (run in order, per model):
  prepare  pick 128 fit prompts from the original TRAIN cohort and 32 validation
           prompts from clean TRAIN sequences that never entered teacher fitting
           (domain-stratified fixed-hash samples, one sequence per prompt)
  capture  CPU BF16 replay of those sequences: store the causal student inputs
           (route history + EMA, a fixed 64-dim Rademacher projection of the final
           hidden state), the actual future routes, and the soft labels of the
           teachers: arch (N=1) and the nl3 MLP and TF1 heads (N=2/4/16)
  train    choose the N=2/4/16 teacher (MLP or TF1) by validation Brier, then fit
           six student families (linear, mlp8, mlp16, tf32, last32, last64) with
           pure soft-label BCE (16 epochs, seed 20261109); keep the epoch with the
           best validation Brier per N
  test     replay the TEST fork prefixes on CPU and write student predictions to
           <work>/<model>/fork/<id>.npz (scored by report_distill.py)
No full hidden state is serialized. The blog's "Distilled 8-Wide Student" is mlp8.
"""
# from 代码/step_distill_v1.py, with Student and history from
# 代码/prefetch12_amort_student.py and 代码/prefetch12_amort_common.py
import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.signal import lfilter

from common import DEFAULT_ROOT, MODELS, attention_implementation, sha, sha_text, atomic, save_npz as npz

SEED = 20261109
NS = (1, 2, 4, 16)
CANDIDATES = ('linear', 'mlp8', 'mlp16', 'tf32', 'last32', 'last64')


def history(route, E):
    """Source step t includes only known generated routes through t, no prompt."""
    # from 代码/prefetch12_amort_common.py
    truth = np.zeros((*route.shape[:2], E), np.float32)
    np.put_along_axis(truth, route.astype(int), 1., -1)
    values = [truth]
    for alpha in (np.float32(2/9), np.float32(2/33)):
        values.append(lfilter(np.array([alpha], np.float32), np.array([1, -(1-alpha)], np.float32), truth, axis=0))
    return np.stack(values, axis=-1).astype(np.float16)


class AmortStudent(nn.Module):
    """History-only per-expert linear or MLP soft-label student."""
    # from 代码/prefetch12_amort_student.py

    def __init__(self, cfg, arch):
        super().__init__()
        self.L, self.E, self.k = (cfg[n] for n in ('L', 'E', 'k'))
        self.arch = arch
        D = 3 if arch == 'linear' else 16
        if arch == 'mlp':
            self.w1 = nn.Parameter(torch.randn(self.L, self.E, 3, D)*.2)
            self.b1 = nn.Parameter(torch.zeros(self.L, self.E, D))
        self.w = nn.Parameter(torch.zeros(4, self.L, self.E, D))
        self.b = nn.Parameter(torch.full((4, self.L, self.E), float(np.log((self.k/self.E)/(1-self.k/self.E)))))

    def forward(self, x, horizon=None):
        x = x.float()
        if self.arch == 'mlp':
            x = F.gelu((x[..., None]*self.w1).sum(-2)+self.b1)
        if horizon is not None:
            return (x*self.w[horizon]).sum(-1)+self.b[horizon]
        return (x[:, None]*self.w).sum(-1)+self.b


def sample(rows, count, salt):
    """Domain-stratified, fixed-hash sample; at most one sequence per prompt."""
    rows = sorted(rows, key=lambda r: hashlib.sha256(f'{salt}/{r["id"]}/{r["sample"]}'.encode()).hexdigest())
    unique = {}
    for r in rows:
        unique.setdefault(r['id'], r)
    rows = list(unique.values())
    domains = sorted({r['domain'] for r in rows})
    sizes = np.array([sum(r['domain'] == d for r in rows) for d in domains])
    count = min(count, len(rows))
    quota = sizes/sizes.sum()*count
    take = np.floor(quota).astype(int)
    take[np.argsort(-(quota-take), kind='stable')[:count-take.sum()]] += 1
    return [r for d, n in zip(domains, take) for r in [r for r in rows if r['domain'] == d][:n]]


def prepare(a):
    import pandas as pd
    root, work = a.root, a.work
    bundle = json.loads(a.registry.read_text())
    assignments = json.loads((root/'clean/split.json').read_text())['assignments']
    text = {r['id']: hashlib.sha256(r['text'].encode()).hexdigest()
            for r in map(json.loads, (root/'inputs/inputs.jsonl').read_text().splitlines())}
    testtext = {text[p] for p, s in assignments.items() if s == 'test'}
    for model in a.models:
        dest = work/model
        dest.mkdir(parents=True, exist_ok=True)
        if (dest/'prepared.json').exists():
            continue
        inp = root/'step/nl-v1/inputs'/model
        original = list(map(json.loads, (inp/'inputs.jsonl').read_text().splitlines()))
        fitrows = [r for r in original if r['split'] == 'train']
        oldids = {r['id'] for r in original}
        teacher_tokens = {sha_text(r['prompt_ids']) for r in original}
        teacher_text = {text[p] for p in oldids}
        ix = np.load(inp/'fork/index.npz')
        fork_test = set(map(str, ix['prompts'][ix['pid'][~ix['train']]]))
        clean = pd.read_parquet(root/'clean'/model/'sequences.parquet')
        allowed = set(zip(clean.id, clean['sample'].astype(int)))
        pool = []
        # Only the original clean generations, never later generated additions.
        for path in sorted((root/'gen'/model).glob('*.jsonl')):
            for r in map(json.loads, path.read_text().splitlines()):
                if ((r['id'], r['sample']) in allowed and not r['is_control']
                        and assignments[r['id']] == 'train' and r['id'] not in oldids | fork_test
                        and text[r['id']] not in testtext | teacher_text and sha_text(r['prompt_ids']) not in teacher_tokens
                        and len(r['gen_ids']) > 1):
                    pool.append(dict(r, split='validation'))
        fits = sample([r for r in fitrows if assignments[r['id']] == 'train'
                       and r['id'] not in fork_test and text[r['id']] not in testtext
                       and len(r['gen_ids']) > 1], a.fit_sequences, 'distill-fit')
        vals = sample(pool, a.validation_sequences, 'distill-validation')
        assert len(vals) >= 16 and len(fits) >= 32
        assert not {r['id'] for r in fits} & {r['id'] for r in vals}
        assert not {r['id'] for r in vals} & {r['id'] for r in fitrows}
        for side, rows in [('fit', fits), ('validation', vals)]:
            (dest/(side+'.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
        baseline = root/'step/nl-v1'/model/'full/checkpoint.pt'
        atomic(dest/'prepared.json', dict(model=model, fit_sequences=len(fits), validation_sequences=len(vals),
            fit_domains=dict(Counter(r['domain'] for r in fits)), validation_domains=dict(Counter(r['domain'] for r in vals)),
            input_sha256=sha(inp/'inputs.jsonl'), fit_sha256=sha(dest/'fit.jsonl'), validation_sha256=sha(dest/'validation.jsonl'),
            nl3_checkpoint=baseline.relative_to(root).as_posix(), nl3_checkpoint_sha256=sha(baseline),
            n1=bundle['horizons']['1'][model],
            projection='fixed seeded Rademacher 64-dimensional projection of normalized final hidden plus log RMS',
            positions=32, context=8, candidates=CANDIDATES))


def projection_matrix(H):
    value = np.random.default_rng(SEED).choice([-1., 1.], size=(H, 64)).astype(np.float32)
    return torch.from_numpy(value/np.float32(np.sqrt(64)))


class Student(nn.Module):
    def __init__(self, cfg, name):
        super().__init__()
        self.name = name
        self.cfg = cfg
        L, E, k = (cfg[n] for n in ('L', 'E', 'k'))
        self.L, self.E = L, E
        if name in ('linear', 'mlp16'):
            self.amort = AmortStudent(cfg, 'linear' if name == 'linear' else 'mlp')
        elif name == 'mlp8':
            self.amort = AmortStudent(cfg, 'mlp')
            # Same soft-BCE per-expert architecture, half the hidden width.
            self.amort.w1 = nn.Parameter(self.amort.w1.detach()[..., :8].clone())
            self.amort.b1 = nn.Parameter(self.amort.b1.detach()[..., :8].clone())
            self.amort.w = nn.Parameter(self.amort.w.detach()[..., :8].clone())
        elif name == 'tf32':
            self.project = nn.Linear(E*3, 32)
            self.layer = nn.Parameter(torch.zeros(L, 32))
            self.position = nn.Parameter(torch.zeros(8, 32))
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 4, 64, dropout=0.,
                activation='gelu', norm_first=True, batch_first=True), 1, enable_nested_tensor=False)
            self.heads = nn.ModuleList(nn.Linear(32, E) for _ in NS)
        else:
            D = int(name[4:])
            self.project = nn.Linear(D+1, 64)
            self.body = nn.Sequential(nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.heads = nn.ModuleList(nn.Linear(64, L*E) for _ in NS)
        if hasattr(self, 'heads'):
            for h in self.heads:
                nn.init.normal_(h.weight, std=.005)
                nn.init.constant_(h.bias, math.log((k/E)/(1-k/E)))

    def forward(self, x, z=None, horizon=None):
        if hasattr(self, 'amort'):
            return self.amort(x[:, -1], horizon)
        if self.name == 'tf32':
            B, C, L, E, D = x.shape
            h = self.project(x.float().permute(0, 2, 1, 3, 4).flatten(-2))
            h = h+self.layer[None, :, None]+self.position[None, None, -C:]
            h = h.reshape(B*L, C, 32)
            mask = torch.ones(C, C, dtype=torch.bool, device=x.device).triu(1)
            h = self.body(h, mask=mask)[:, -1].reshape(B, L, 32)
        else:
            D = int(self.name[4:])
            inp = torch.cat((z[:, :D], z[:, -1:]), -1).float()
            h = self.body(self.project(inp))
        if horizon is not None:
            return self.heads[horizon](h).reshape(-1, self.L, self.E)
        return torch.stack([v(h).reshape(-1, self.L, self.E) for v in self.heads], 1)


def cheap(record, routes, pos, plen, projection):
    """Student inputs: 8-step route/EMA history window and the projected final hidden state."""
    h = history(routes[plen:], projection['E'])
    windows = np.maximum(0, pos[:, None]+np.arange(-7, 1))
    x = h[windows]
    at = record['window'][:, -1]
    final = record['x'][at, len(record['selected'])].float()
    rms = final.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    z = torch.cat((final/rms @ projection['matrix'], rms.log()), -1).numpy().astype(np.float16)
    return x, z


def load_lm(a):
    from transformers import AutoModelForCausalLM
    lm = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16 if a.lm_dtype == 'bf16' else torch.float32,
        device_map={'': 'cpu'}, trust_remote_code=True, attn_implementation=attention_implementation(a.model)).eval()
    lm.requires_grad_(False)
    return lm


def capture(a):
    import arch_search as arch
    import stream_heads as nl
    dest = a.work/a.model
    meta = json.loads((dest/'prepared.json').read_text())
    n1 = meta['n1']
    torch.set_num_threads(a.threads)
    torch.manual_seed(SEED)
    lm = load_lm(a)
    stream = arch.Capture(lm, dest, a.chunk)
    info = stream.info
    assert info['L'] == n1['model_dimensions']['L'] and info['E'] == n1['model_dimensions']['E']
    spec = n1['architecture']
    base_spec = arch.config()
    selected = sorted(set(arch.selected_layers(info, spec['source'])+arch.selected_layers(info, 'nl3')))
    context = max(32, spec['context'])
    memory = spec['memory'] != 'none'
    t1 = arch.Architecture(spec, n1['model_dimensions']).eval()
    n1_checkpoint = a.root/n1['checkpoint']
    assert sha(n1_checkpoint) == n1['checkpoint_sha256']
    t1.load_state_dict(torch.load(n1_checkpoint, map_location='cpu', weights_only=False)['model'])
    nl3_checkpoint = a.root/meta['nl3_checkpoint']
    assert sha(nl3_checkpoint) == meta['nl3_checkpoint_sha256']
    state = torch.load(nl3_checkpoint, map_location='cpu', weights_only=False)
    models = {}
    for kind in ('mlp', 'tf1'):
        m = nl.Predictor(info['H'], len(arch.selected_layers(info, 'nl3'))+2, info['L'], info['E'], info['k'], kind).eval()
        m.load_state_dict(state['models'][kind])
        models[kind] = m
    del state
    projection = dict(E=info['E'], matrix=projection_matrix(info['H']))
    atomic(dest/'config.json', dict(L=info['L'], E=info['E'], k=info['k'], H=info['H'], sources=selected, projection_seed=SEED,
        projection_sha256=hashlib.sha256(projection['matrix'].numpy().tobytes()).hexdigest(),
        runtime=dict(torch=torch.__version__, lm_dtype=a.lm_dtype, threads=a.threads),
        teacher_precision_note='frozen weights; CPU BF16 replay is a different numerical path from the GPU teacher predictions'))

    def row_capture(r, side):
        path = dest/'capture'/side/f"{r['id']}_s{r['sample']}.npz"
        if path.exists():
            return
        pos = arch.positions(r, 32)
        plen = len(r['prompt_ids'])
        ids = r['prompt_ids']+r['gen_ids']
        # Future labels for fit/validation only; every input gather stays at or before the endpoint.
        record, routes = stream.extract(ids, plen+pos, selected, context, memory, side+'/'+path.stem)
        x, z = cheap(record, routes, pos, plen, projection)
        y, valid = nl.targets(routes[plen:], pos, info['E'])
        with torch.inference_mode():
            xx, mem = arch.batch(record, spec, info, torch.arange(len(pos)), torch.device('cpu'))
            p1 = torch.cat([t1(xx[s:s+8], {k: (v[0][s:s+8], v[1][s:s+8]) for k, v in mem.items()}).sigmoid()
                            for s in range(0, len(pos), 8)]).numpy()
            # Keep the nl3 window-32 LM-head row grouping inside the union capture.
            needed = np.unique(np.maximum(0, plen+pos[:, None]+np.arange(-31, 1)))
            union = np.unique(np.maximum(0, plen+pos[:, None]+np.arange(1-context, 1)))
            for start in range(0, len(ids), a.chunk):
                wanted = needed[(needed >= start) & (needed < min(start+a.chunk, len(ids)))]
                if not len(wanted):
                    continue
                at = torch.as_tensor(np.searchsorted(union, wanted))
                h = record['x'][at, len(selected)].to(lm.lm_head.weight.dtype)
                top = lm.lm_head(h).float().softmax(-1).topk(50, dim=-1)
                expected = (lm.model.embed_tokens.weight[top.indices].float()*top.values[..., None]).sum(1).half()
                record['x'][at, -1] = expected
            bx, _ = arch.batch(record, base_spec, info, torch.arange(len(pos)), torch.device('cpu'))
            pred = {k: torch.cat([m(b).sigmoid() for b in bx.split(8)]).numpy() for k, m in models.items()}
        npz(path, x=x, z=z, target=y.numpy().astype(np.uint8), valid=valid.numpy(), t=pos,
            n1=p1.astype(np.float16), mlp=pred['mlp'].astype(np.float16), tf1=pred['tf1'].astype(np.float16))
        print(side, path.stem, 'complete', flush=True)
    for side in ('validation', 'fit'):
        for r in map(json.loads, (dest/(side+'.jsonl')).read_text().splitlines()):
            row_capture(r, side)
    atomic(dest/'capture-train-done.json', dict(complete=True, updated=time.time(), threads=a.threads, lm_dtype=a.lm_dtype))
    del lm, stream, t1, models
    gc.collect()


def select_teacher(dest):
    meta = json.loads((dest/'prepared.json').read_text())
    cfg = json.loads((dest/'config.json').read_text())
    rows = list(map(json.loads, (dest/'validation.jsonl').read_text().splitlines()))
    score = {k: np.zeros(4, np.float64) for k in ('mlp', 'tf1')}
    counts = np.zeros(4, np.int64)
    for r in rows:
        with np.load(dest/'capture/validation'/f"{r['id']}_s{r['sample']}.npz") as z:
            for ni in range(4):
                valid = z['valid'][:, ni]
                counts[ni] += int(valid.sum())*cfg['L']*cfg['E']
                for k in score:
                    score[k][ni] += np.square(z[k][valid, ni].astype(np.float64)-z['target'][valid, ni]).sum()
    assert (counts > 0).all()
    scores = {k: (s/counts).tolist() for k, s in score.items()}
    chosen = ['arch']+[min(score, key=lambda k: (scores[k][i], k)) for i in (1, 2, 3)]
    atomic(dest/'teacher-selection.json', dict(chosen=dict(zip(map(str, NS), chosen)), validation_brier=scores,
        validation_counts=counts.tolist(), test_used=False, validation_sha256=meta['validation_sha256']))
    return chosen


def training_arrays(dest, side, chosen):
    values = {k: [] for k in ('x', 'z', 'y', 'truth', 'valid')}
    for r in map(json.loads, (dest/(side+'.jsonl')).read_text().splitlines()):
        with np.load(dest/'capture'/side/f"{r['id']}_s{r['sample']}.npz") as z:
            values['x'].append(z['x'])
            values['z'].append(z['z'])
            values['y'].append(np.stack([z['n1']]+[z[chosen[i]][:, i] for i in (1, 2, 3)], 1))
            values['truth'].append(z['target'])
            values['valid'].append(z['valid'])
    return {k: torch.from_numpy(np.concatenate(v)) for k, v in values.items()}


def brier(net, arrays):
    sums = np.zeros(4)
    counts = np.zeros(4)
    net.eval()
    with torch.inference_mode():
        for s in range(0, len(arrays['x']), 32):
            p = net(arrays['x'][s:s+32], arrays['z'][s:s+32]).sigmoid()
            mse = (p-arrays['truth'][s:s+32].float()).square().mean((-1, -2))
            mask = arrays['valid'][s:s+32]
            sums += (mse*mask).sum(0).numpy()
            counts += mask.sum(0).numpy()
    return sums/counts


def train(a):
    dest = a.work/a.model
    cfg = json.loads((dest/'config.json').read_text())
    chosen = select_teacher(dest)
    torch.set_num_threads(a.threads)
    data = training_arrays(dest, 'fit', chosen)
    val = training_arrays(dest, 'validation', chosen)
    for name in CANDIDATES:
        out = dest/'students'/name
        if (out/'trained.json').exists():
            continue
        torch.manual_seed(SEED)
        net = Student(cfg, name)
        opt = torch.optim.AdamW(net.parameters(), lr=.01 if name[:3] == 'mlp' or name == 'linear' else .001, weight_decay=.001)
        start = 0
        best = np.full(4, np.inf)
        epochs = [0]*4
        if (out/'checkpoint.pt').exists():
            ck = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=False)
            net.load_state_dict(ck['net'])
            opt.load_state_dict(ck['opt'])
            start, best, epochs = ck['epoch'], np.array(ck['best']), ck['best_epochs']
            torch.set_rng_state(ck['rng'])
        for epoch in range(start, a.epochs):
            net.train()
            order = np.random.default_rng(SEED+epoch).permutation(len(data['x']))
            for s in range(0, len(order), a.batch):
                ix = order[s:s+a.batch]
                opt.zero_grad(set_to_none=True)
                logits = net(data['x'][ix], data['z'][ix])
                losses = F.binary_cross_entropy_with_logits(logits, data['y'][ix].float(), reduction='none').mean((-1, -2))
                mask = data['valid'][ix]
                loss = (losses*mask).sum()/mask.sum()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step()
                if s % (a.batch*10) == 0:
                    print(name, epoch+1, s, 'soft BCE', float(loss.detach()), flush=True)
            scores = brier(net, val)
            for ni, N in enumerate(NS):
                if scores[ni] < best[ni]:
                    best[ni] = scores[ni]
                    epochs[ni] = epoch+1
                    torch.save(dict(net=net.state_dict(), cfg=cfg, name=name, N=N, epoch=epoch+1,
                                    validation_brier=float(scores[ni])), out/f'N{N}.pt')
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), epoch=epoch+1, best=best.tolist(),
                            best_epochs=epochs, rng=torch.get_rng_state()), out/'checkpoint.pt')
            atomic(out/'validation.json', dict(best_brier=best.tolist(), best_epochs=epochs, latest_brier=scores.tolist(), test_used=False))
        atomic(out/'trained.json', dict(complete=True, params=sum(p.numel() for p in net.parameters()), epochs=a.epochs,
            fit_positions=len(data['x']), validation_positions=len(val['x']), validation_brier=best.tolist(), best_epochs=epochs,
            objective='pure soft Bernoulli BCE to the frozen selected teachers; no hard-label mixing'))
    atomic(dest/'trained.json', dict(complete=True, updated=time.time()))


def test_capture(a):
    """Student predictions on every TEST fork state (CPU replay of the fork prefixes)."""
    import arch_search as arch
    dest = a.work/a.model
    cfg = json.loads((dest/'config.json').read_text())
    assert (dest/'trained.json').exists(), 'Freeze all choices before opening TEST'
    torch.set_num_threads(a.threads)
    assert cfg['runtime'].get('lm_dtype', 'bf16') == a.lm_dtype, 'Keep TRAIN and TEST replay precision identical'
    lm = load_lm(a)
    stream = arch.Capture(lm, dest, a.chunk)
    proj = dict(E=cfg['E'], matrix=projection_matrix(cfg['H']))
    inp = a.root/'step/nl-v1/inputs'/a.model
    ix = np.load(inp/'fork/index.npz')
    lookup = {(str(ix['prompts'][p]), int(t)): i for i, (p, t) in enumerate(zip(ix['pid'], ix['t']))}
    students = {}
    for name in CANDIDATES:
        for ni, N in enumerate(NS):
            net = Student(cfg, name).eval()
            net.load_state_dict(torch.load(dest/'students'/name/f'N{N}.pt', map_location='cpu', weights_only=False)['net'])
            students[name, ni] = net
    for r in map(json.loads, (inp/'fork-inputs.jsonl').read_text().splitlines()):
        ts = sorted(r['forks'])
        inds = np.array([lookup[r['id'], t] for t in ts])
        if not len(ts) or ix['train'][inds].all():
            continue
        assert not ix['train'][inds].any()
        out = dest/'fork'/(r['id']+'.npz')
        if out.exists():
            continue
        plen = len(r['prompt_ids'])
        pos = np.array(ts)-1
        rec, routes = stream.extract(r['prompt_ids']+r['trunk_ids'][:max(ts)], plen+pos, [], 8, False, 'test/'+r['id'])
        x, z = cheap(rec, routes, pos, plen, proj)
        preds = {}
        with torch.inference_mode():
            for name in CANDIDATES:
                preds[name] = np.stack([torch.cat([students[name, ni](torch.from_numpy(x[s:s+8]), torch.from_numpy(z[s:s+8]), ni).sigmoid()
                    for s in range(0, len(x), 8)]).numpy() for ni in range(4)], 1).astype(np.float16)
        npz(out, index=inds, **preds)
        print('test', r['id'], 'complete', flush=True)
    atomic(dest/'done.json', dict(complete=True, updated=time.time(), threads=a.threads, lm_dtype=a.lm_dtype))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('prepare', 'capture', 'train', 'test'))
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--work', type=Path, help='default <root>/step/distill-v1')
    p.add_argument('--registry', type=Path, help='best_arch.json from report_arch.py (prepare only)')
    p.add_argument('--model', choices=MODELS, help='one model (capture/train/test)')
    p.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS), help='models for prepare')
    p.add_argument('--checkpoint', help='frozen MoE model, Hugging Face id or local folder (capture/test)')
    p.add_argument('--fit-sequences', type=int, default=128)
    p.add_argument('--validation-sequences', type=int, default=32)
    p.add_argument('--threads', type=int, default=24)
    p.add_argument('--chunk', type=int, default=256)
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lm-dtype', choices=('bf16', 'fp32'), default='bf16')
    a = p.parse_args()
    a.work = a.work or a.root/'step/distill-v1'
    a.work.mkdir(parents=True, exist_ok=True)
    if a.mode == 'prepare':
        assert a.registry, '--registry is required for prepare'
        prepare(a)
        return
    assert a.model, '--model is required'
    if a.mode in ('capture', 'test'):
        assert a.checkpoint, '--checkpoint is required'
    dict(capture=capture, train=train, test=test_capture)[a.mode](a)


if __name__ == '__main__':
    main()
