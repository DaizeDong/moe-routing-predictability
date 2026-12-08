#!/usr/bin/env python3
"""Streaming nonlinear heads over full hidden states (GPU): MLP and causal Transformers.

The frozen MoE model is teacher-forced over each TRAIN sequence in chunks; the
features of up to 32 seeded positions (salt nl/20261107) are captured into RAM
and the heads are updated online with binary cross-entropy against the actual
routes at t+N for N in {1, 2, 4, 16}. Additional shuffled passes replay the RAM
buffer (one online pass + --epochs replay passes, default 1 + 7 = 8). Hidden
states never leave host or GPU memory; checkpoints hold only head, optimizer
and RNG state.

Per position the input is a window of the last --context (32) tokens, each with
four full pre-MLP hidden states (MoE quartile layers and the last MoE layer),
the final hidden state, and the top-50 next-token probability-weighted input
embedding. Each source keeps all H coordinates plus its log RMS.

Phases: pilot400 (first 400 TRAIN sequences) then full (all 1,400 TRAIN).
After each phase the heads are scored on every TEST fork state (fork/<id>.npz)
and on the 120 frozen TEST step sequences (step/<id>_s<k>.npz), and timed.
The N=2/4/16 frozen heads of the blog are full/checkpoint.pt (MLP or TF1,
chosen per model and N by held-out validation Brier, see distill.py).
"""
# from 代码/step_nonlinear_v1.py
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from common import attention_implementation, find_moe_layers, step_cache

NS = (1, 2, 4, 16)
ARCHES = ('mlp', 'tf1', 'tf2')
BATCHES = (1, 8, 32, 64, 128)
SEED = 20261107


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def checkpoint(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)


class Predictor(nn.Module):
    def __init__(self, H, sources, L, E, k, arch, width=256, context=32):
        super().__init__()
        self.H, self.sources, self.L, self.E = H, sources, L, E
        self.k, self.arch, self.context = k, arch, context
        self.project = nn.Linear(sources*(H+1), width)
        self.position = nn.Parameter(torch.zeros(context, width)) if arch != 'mlp' else None
        if arch == 'mlp':
            self.body = nn.Sequential(nn.GELU(), nn.Linear(width, width), nn.GELU())
        else:
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(
                width, 4, width*2, dropout=0., activation='gelu', batch_first=True,
                norm_first=True), num_layers=int(arch[-1]), enable_nested_tensor=False)
        self.heads = nn.ModuleList([nn.Linear(width, L*E) for _ in NS])
        for head in self.heads:
            nn.init.normal_(head.weight, std=.005)
            nn.init.constant_(head.bias, float(np.log((k/E)/(1-k/E))))

    def forward(self, features, horizon=None):
        if self.arch=='mlp':features=features[:, -1:]
        # Each source retains ALL H coordinates. Log RMS retains the discarded
        # scale, so this deterministic preprocessing is invertible up to FP16.
        x = features.float().reshape(*features.shape[:-1], self.sources, self.H)
        rms = x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        x = torch.cat((x/rms, rms.log()), dim=-1).flatten(-2)
        if self.arch == 'mlp':
            h = self.body(self.project(x[:, -1]))
        else:
            h = self.project(x)+self.position[None, -x.shape[1]:]
            mask = torch.ones(h.shape[1], h.shape[1], device=h.device, dtype=torch.bool).triu(1)
            h = self.body(h, mask=mask)[:, -1]
        if horizon is not None:
            return self.heads[horizon](h).reshape(-1, self.L, self.E)
        return torch.stack([head(h).reshape(-1, self.L, self.E) for head in self.heads], dim=1)


class Stream:
    def __init__(self, net, args, out):
        self.net, self.args, self.out = net, args, out
        self.gates = find_moe_layers(net)
        self.layers = [l for l, _ in self.gates]
        self.source_layers = sorted(set([self.layers[len(self.layers)//4],
            self.layers[len(self.layers)//2], self.layers[3*len(self.layers)//4], self.layers[-1]]))
        self.E = self.gates[0][1].weight.shape[0]
        self.k = net.config.num_experts_per_tok
        self.H = net.config.hidden_size
        self.hidden, self.routes = {}, {}
        self.take = None
        for l in self.source_layers:
            net.model.layers[l].post_attention_layernorm.register_forward_pre_hook(self.hook_hidden(l))
        for j, (_, gate) in enumerate(self.gates):
            gate.register_forward_hook(self.hook_route(j))

    def hook_hidden(self, l):
        def hook(mod, args):
            if self.take is not None and len(self.take):
                x = args[0].reshape(-1, self.H)
                self.hidden[l] = x[self.take.to(x.device)].detach().half().cpu()
        return hook

    def hook_route(self, j):
        def hook(mod, args, output):
            if isinstance(output, tuple):
                x = output[0].reshape(-1, self.k)
            else:
                x = output.reshape(-1, self.E).float().softmax(-1).topk(self.k, dim=-1).indices
            self.routes[j] = x.detach().to(torch.uint8).cpu()
        return hook

    def extract(self, ids, endpoints, tag):
        C = self.args.context
        windows = np.maximum(0, np.asarray(endpoints)[:, None]+np.arange(1-C, 1))
        needed = np.unique(windows)
        blocks, route, next_ids, next_prob = [], [], [], []
        cache = step_cache()
        emb = self.net.model.embed_tokens.weight
        with torch.inference_mode():
            for start in range(0, len(ids), self.args.chunk):
                end = min(start+self.args.chunk, len(ids))
                select = needed[(needed >= start)&(needed < end)]-start
                self.take = torch.as_tensor(select, dtype=torch.long)
                self.hidden.clear();self.routes.clear()
                result = self.net.model(input_ids=torch.tensor([ids[start:end]], device=emb.device),
                    attention_mask=torch.ones((1, end), dtype=torch.long, device=emb.device),
                    past_key_values=cache, use_cache=True)
                cache = result.past_key_values
                route.append(torch.stack([self.routes[j] for j in range(len(self.layers))], 1))
                if len(select):
                    hidden = result.last_hidden_state[0, self.take.to(result.last_hidden_state.device)]
                    logits = self.net.lm_head(hidden.to(self.net.lm_head.weight.device)).float()
                    top = logits.softmax(-1).topk(50, dim=-1)
                    next_ids.append(top.indices.cpu());next_prob.append(top.values.cpu())
                    # Preserve the original top-50 mass, without renormalizing.
                    expected = (emb[top.indices.to(emb.device)].float()*
                                top.values.to(emb.device)[..., None]).sum(1).half().cpu()
                    final_hidden=hidden.detach().half().cpu()
                    blocks.append(torch.cat([self.hidden[l] for l in self.source_layers]+[final_hidden,expected], -1))
                del result
        self.take = None
        # Explicit copy escapes inference tensors before predictor autograd.
        feats = torch.cat(blocks).clone()
        features = feats[torch.as_tensor(np.searchsorted(needed, windows))].contiguous()
        at=torch.as_tensor(np.searchsorted(needed,np.asarray(endpoints)))
        self.next_ids=torch.cat(next_ids)[at].clone()
        self.next_prob=torch.cat(next_prob)[at].clone()
        routes = torch.cat(route).numpy()
        del cache, blocks, feats
        return features, routes


def targets(routes, positions, E):
    n = len(routes)
    index = np.asarray(positions)[:, None]+np.asarray(NS)
    valid = index < n
    ids = routes[np.minimum(index, n-1)]
    y = np.zeros((*ids.shape[:-1], E), np.float32)
    np.put_along_axis(y, ids.astype(int), 1, -1)
    return torch.from_numpy(y), torch.from_numpy(valid)


def make_models(stream, args, device):
    models = {a: Predictor(stream.H, len(stream.source_layers)+2, len(stream.layers),
        stream.E, stream.k, a, args.width, args.context).to(device) for a in ARCHES}
    opts = {a: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=.01) for a, m in models.items()}
    return models, opts


def update(models, opts, x, y, valid, device, batch=64):
    losses = {a: [] for a in ARCHES}
    order = torch.randperm(len(x))
    for part in order.split(batch):
        xx, yy, vv = x[part].to(device), y[part].to(device), valid[part].to(device)
        for a in ARCHES:
            models[a].train();opts[a].zero_grad(set_to_none=True)
            logits = models[a](xx)
            per = F.binary_cross_entropy_with_logits(logits, yy, reduction='none').mean((-1, -2))
            loss = (per*vv).sum()/vv.sum().clamp_min(1)
            loss.backward();nn.utils.clip_grad_norm_(models[a].parameters(), 1.)
            opts[a].step();losses[a].append(float(loss.detach()))
    return {a: float(np.mean(v)) for a, v in losses.items()}


def train_phase(stream, rows, args, phase, out, device):
    stage = out/phase;stage.mkdir(exist_ok=True)
    models, opts = make_models(stream, args, device)
    state_path = stage/'checkpoint.pt'
    done = -1;epoch_done = -1
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        assert state['input_sha256'] == sha(args.inputs)
        for a in ARCHES:
            models[a].load_state_dict(state['models'][a]);opts[a].load_state_dict(state['opts'][a])
        done, epoch_done = state['sequence'], state['epoch']
        torch.set_rng_state(state['rng'].cpu())
        torch.cuda.set_rng_state(state['gpu_rng'].cpu(), device)
    def save(sequence, epoch):
        checkpoint(state_path, dict(models={a:m.state_dict() for a,m in models.items()},
            opts={a:o.state_dict() for a,o in opts.items()}, sequence=sequence, epoch=epoch,
            rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(device), input_sha256=sha(args.inputs)))
        atomic(stage/'checkpoint.json',dict(sequence=sequence,epoch=epoch))
    if (stage/'trained.json').exists():
        return models
    memory = []
    for number, r in enumerate(rows):
        seed = int(hashlib.sha256(f"nl/{SEED}/{r['id']}/{r['sample']}".encode()).hexdigest()[:16], 16)
        n = len(r['gen_ids']);p = len(r['prompt_ids'])
        positions = np.sort(np.random.default_rng(seed).choice(n-1, min(args.positions, n-1), replace=False))
        x, routes = stream.extract(r['prompt_ids']+r['gen_ids'], p+positions, f'{phase}/train/{number}')
        y, v = targets(routes[p:], positions, stream.E)
        # No serialization of x, any full h, or RAM replay buffers.
        memory.append((x, y, v))
        if number > done and epoch_done < 0:
            loss = update(models, opts, x, y, v, device)
            if (number+1)%8==0 or number+1==len(rows):save(number, -1)
        else:
            loss = None
        atomic(stage/'progress.json', dict(stage='capture+online', completed=number+1,total=len(rows),
            replay_epoch=epoch_done, ram_bytes=sum(a.numel()*a.element_size() for row in memory for a in row),
            loss=loss, updated=time.time()))
        print(phase, 'sequence', number+1, '/', len(rows), loss, flush=True)
    # Additional shuffled passes read only RAM; teacher remains frozen.
    for epoch in range(epoch_done+1, args.epochs):
        losses = []
        order = np.random.default_rng(SEED+epoch).permutation(len(memory))
        for step, index in enumerate(order):
            losses.append(update(models, opts, *memory[index], device))
        save(len(rows)-1, epoch)
        atomic(stage/'progress.json', dict(stage='replay',completed=len(rows),total=len(rows),epoch=epoch+1,
            loss={a:float(np.mean([l[a] for l in losses])) for a in ARCHES},updated=time.time()))
        print(phase, 'epoch', epoch+1, losses[-1], flush=True)
    atomic(stage/'trained.json', dict(sequences=len(rows),epochs=args.epochs+1,
        source_layers=stream.source_layers,final_hidden_included=True,hidden_states_saved=False,params={a:sum(p.numel() for p in m.parameters()) for a,m in models.items()},
        full_train_ids_sha256=hashlib.sha256(json.dumps([(r['id'],r['sample']) for r in rows]).encode()).hexdigest()))
    return models


def predict(models, x, device):
    result = {}
    with torch.inference_mode():
        for a, model in models.items():
            model.eval()
            result[a] = np.concatenate([model(b.to(device)).sigmoid().cpu().numpy() for b in x.split(64)])
    return result


def evaluate_forks(stream, models, args, phase, out, device):
    dest = out/phase/'fork';dest.mkdir(exist_ok=True)
    ix = np.load(args.fork/'index.npz')
    lookup = {(str(ix['prompts'][p]),int(t)):i for i,(p,t) in enumerate(zip(ix['pid'],ix['t']))}
    fixtures = None
    for number, r in enumerate(json.loads(s) for s in args.fork_inputs.read_text().splitlines()):
        if not r['forks'] or not any(not ix['train'][lookup[r['id'],t]] for t in r['forks']):
            continue
        path = dest/(r['id']+'.npz')
        if path.exists():
            continue
        ts = sorted(r['forks']);indices = np.array([lookup[r['id'],t] for t in ts])
        assert not ix['train'][indices].any()
        plen = len(r['prompt_ids'])
        x, routes = stream.extract(r['prompt_ids']+r['trunk_ids'][:max(ts)],
            plen+np.asarray(ts)-1, f'{phase}/fork/{number}')
        if fixtures is None:fixtures = (x.clone(),stream.next_ids.clone(),stream.next_prob.clone())
        preds = predict(models, x, device)
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,index=indices,**preds)
        temp.replace(path)
        print(phase,'fork',number,r['id'],flush=True)
    if fixtures is None:
        # Resumable benchmark: only re-forward an input prefix, no hidden dump.
        r = next(r for r in map(json.loads,args.fork_inputs.read_text().splitlines())
                 if r['forks'] and not ix['train'][lookup[r['id'],r['forks'][0]]])
        x,_ = stream.extract(r['prompt_ids']+r['trunk_ids'][:max(r['forks'])],
            len(r['prompt_ids'])+np.array(sorted(r['forks']))-1, phase+'/bench-input')
        fixtures=(x,stream.next_ids.clone(),stream.next_prob.clone())
    return fixtures


def evaluate_steps(stream, models, args, phase, out, device):
    dest=out/phase/'step';dest.mkdir(exist_ok=True)
    for r in map(json.loads,args.step_inputs.read_text().splitlines()):
        if r['split']!='test':continue
        name=f"{r['id']}_s{r['sample']}.npz";path=dest/name
        if path.exists():continue
        n=len(r['gen_ids']);plen=len(r['prompt_ids'])
        # Exactly experiment 11's frozen up-to-16 seeded positions.
        seed=int(hashlib.sha256(f"20261105/{r['id']}/{r['sample']}".encode()).hexdigest()[:16],16)
        t=np.sort(np.random.default_rng(seed).choice(n-1,min(16,n-1),replace=False))
        x,_=stream.extract(r['prompt_ids']+r['gen_ids'],plen+t,f'{phase}/step/{name}')
        with np.load(args.step_targets/name) as z:
            routes=z['topk_idx']
            np.testing.assert_array_equal(z['token_id'],r['gen_ids'])
        ix=t[:,None]+np.array(NS);valid=ix<n
        target=routes[np.minimum(ix,n-1)]
        preds=predict(models,x,device)
        temp=path.with_suffix('.tmp')
        with temp.open('wb') as f:np.savez_compressed(f,t=t,valid=valid,target=target,current=routes[t],**preds)
        temp.replace(path)
        print(phase,'step',name,flush=True)


def benchmark(models, fixture, stream, args, phase, out, device):
    dest = out/phase/'timing';dest.mkdir(exist_ok=True)
    features,next_ids,next_prob=fixture
    embedding=stream.net.model.embed_tokens.weight.detach().to(device)
    for a, model in models.items():
        model.eval()
        for B in BATCHES:
          slots=torch.arange(B)%len(features)
          x = features[slots].to(device)
          ids=next_ids[slots].to(device);prob=next_prob[slots].to(device)
          for ni,N in enumerate(NS):
            path = dest/f'{a}-b{B}-N{N}.json'
            if path.exists():continue
            with torch.inference_mode():
                def call():
                    expected=(embedding[ids].float()*prob[...,None]).sum(1).half()
                    x[:,-1,-stream.H:].copy_(expected)
                    p = model(x,horizon=ni).sigmoid()
                    # Shared-step selection + actual batch union at all budgets.
                    order = torch.argsort(p, dim=-1, descending=True, stable=True)
                    union=[]
                    for q in (1,2,4,8):
                        selected=torch.zeros_like(p,dtype=torch.int32).scatter_(-1,order[...,:min(q*stream.k,stream.E)],1)
                        union.append(selected.amax(0))
                    return union
                for _ in range(30):call()
                torch.cuda.synchronize(device)
                samples=[];wall=[]
                for _ in range(51):
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    t=time.perf_counter();start.record(torch.cuda.current_stream(device));call()
                    end.record(torch.cuda.current_stream(device));end.synchronize()
                    samples.append(start.elapsed_time(end));wall.append((time.perf_counter()-t)*1000)
            atomic(path,dict(arch=a,batch=B,N=N,median_ms=float(np.median(samples)),p90_ms=float(np.quantile(samples,.9)),
                wall_median_ms=float(np.median(wall)),samples_ms=samples,wall_samples_ms=wall,
                params=sum(p.numel() for p in model.parameters()),
                scope='whole batch, all layers at one N, includes actual raw-top50 checkpoint embedding lookup/weighted reduction/current-window update, full-width preprocessing, head, stable selection and all-budget unions; resident state windows; LM head/top50 selection/peer and host transfer excluded',
                device=torch.cuda.get_device_name(device),torch=torch.__version__,warmup=30))
            print(phase,'timing',a,B,N,np.median(samples),flush=True)


def main():
    global ARCHES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True, help='short model name, e.g. Qwen3-Instruct-2507')
    p.add_argument('--checkpoint', required=True, help='Hugging Face id or local folder of the frozen MoE model')
    p.add_argument('--inputs-dir', type=Path, required=True, help='<root>/step/nl-v1/inputs/<model> (nonlinear_inputs.py)')
    p.add_argument('--out', type=Path, required=True, help='e.g. <root>/step/nl-v1/<model>')
    p.add_argument('--arches', nargs='+', choices=ARCHES, default=list(ARCHES))
    p.add_argument('--context', type=int, default=32)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--positions', type=int, default=32)
    p.add_argument('--epochs', type=int, default=7)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--chunk', type=int, default=256)
    p.add_argument('--pilot', type=int, default=400)
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--skip-timing', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    resolve_inputs(a)
    # Heads are built in ARCHES order from one seed, so the MLP and TF1 initial
    # weights are the same whether or not TF2 is trained alongside them.
    ARCHES = tuple(a.arches)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rows = [json.loads(s) for s in a.inputs.read_text().splitlines()]
    train = [r for r in rows if r['split'] == 'train']
    test = [r for r in rows if r['split'] == 'test']
    assert not {r['id'] for r in train}.intersection(r['id'] for r in test)
    assert len(train) >= a.pilot
    device = torch.device('cuda', torch.cuda.device_count()-1)
    net = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16, device_map='auto',
        trust_remote_code=True, attn_implementation=attention_implementation(a.model)).eval()
    net.requires_grad_(False)
    stream = Stream(net, a, a.out)
    atomic(a.out/'method.json', dict(model=a.model, input_sha256=sha(a.inputs), train=len(train), test=len(test),
        source_layers=stream.source_layers, hidden_size=stream.H, L=len(stream.layers), E=stream.E, k=stream.k,
        layers=stream.layers, context=a.context, width=a.width, positions_per_sequence=a.positions,
        architectures=list(ARCHES), hidden_states_saved=False,
        features='four full pre-MLP hidden states + final hidden state + raw top-50 probability weighted input embedding; RMS kept',
        training='streaming frozen teacher + online BCE; RAM-only replay; all TRAIN prompts, no TEST-based selection'))
    phases = [('pilot400', train[:a.pilot]), ('full', train)]
    if a.smoke:
        phases = [('smoke', train[:a.smoke])]
    for phase, rr in phases:
        if (a.out/phase/'done.json').exists():
            continue
        models = train_phase(stream, rr, a, phase, a.out, device)
        if a.smoke:
            atomic(a.out/phase/'done.json', dict(complete=True, sequences=len(rr)))
            continue
        fixture = evaluate_forks(stream, models, a, phase, a.out, device)
        evaluate_steps(stream, models, a, phase, a.out, device)
        if not a.skip_timing:
            benchmark(models, fixture, stream, a, phase, a.out, device)
        atomic(a.out/phase/'done.json', dict(complete=True, updated=time.time()))
        del models, fixture
        torch.cuda.empty_cache()
    atomic(a.out/'done.json', dict(complete=True, model=a.model, updated=time.time(), smoke=bool(a.smoke)))


def resolve_inputs(a):
    """Standard file names inside the packed inputs folder (nonlinear_inputs.py)."""
    a.inputs = a.inputs_dir/'inputs.jsonl'
    a.fork = a.inputs_dir/'fork'
    a.fork_inputs = a.inputs_dir/'fork-inputs.jsonl'
    a.step_inputs = a.inputs_dir/'step-inputs.jsonl'
    a.step_targets = a.inputs_dir/'step-targets'


if __name__ == '__main__':
    main()
