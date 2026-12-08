#!/usr/bin/env python3
"""Prompt-held-out, four-stage architecture search for one model and horizon N (GPU).

Teacher states stay in RAM. TRAIN prompts are split into fit and validation by
sha256('arch-v1/validation/' + prompt id) mod 5 == 0. Candidates train for 4
passes; the top three are refined to 8 passes; the minimum validation Brier wins
(ties: fewer parameters, then shorter context, depth, width). Stages:
  1  depth (0 = MLP, 1, 2, 4) x width (256, 512, 1024)
  2  hidden-state source (last, four, nl3, every4, every8, all) x top-50 embedding on/off
  3  context window (8, 32, 128)
  4  router-logit and/or KV-cache memory read by per-layer queries
The selected architecture is refit on all 1,400 TRAIN sequences for 8 passes
(11,200 updates, seed 20261108) and scored on the TEST forks and the 600 TEST
step sequences together with the frozen nl3 TF1 baseline. The N=1 frozen head
of the blog is final/checkpoint.pt of the N=1 search.
"""
# from 代码/step_arch_v1.py
import argparse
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
from transformers import AutoModelForCausalLM

import stream_heads as nl
from common import attention_implementation, find_moe_layers, step_cache

SEED = 20261108
NS = (1, 2, 4, 16)
SOURCE = ('last', 'four', 'nl3', 'every4', 'every8', 'all')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validation_prompt(pid):
    return int(hashlib.sha256(('arch-v1/validation/'+pid).encode()).hexdigest()[:16], 16) % 5 == 0


def positions(row, count=32, test=False):
    text = f"20261105/{row['id']}/{row['sample']}" if test else f"nl/{nl.SEED}/{row['id']}/{row['sample']}"
    seed = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)
    n = len(row['gen_ids'])
    return np.sort(np.random.default_rng(seed).choice(n-1, min(count, n-1), replace=False))


def source_layers(layers, mode):
    if mode == 'last': return []
    if mode in ('four','nl3'):
        selected=set(layers[len(layers)*j//4] for j in (1, 2, 3))
        if mode=='nl3':selected.add(layers[-1])
        return sorted(selected)
    if mode == 'all': return list(layers)
    return list(layers[::int(mode[5:])])


def selected_layers(info,mode):
    # nl3 retains its immutable MoE-quartile source ordering. New input
    # ablations cover every decoder layer, including initial dense layers.
    domain=info['layers'] if mode=='nl3' else info.get('hidden_layers',info['layers'])
    return source_layers(domain,mode)


def config(depth=1, width=256, source='nl3', top50=True, context=32, memory='none'):
    return dict(depth=depth, width=width, source=source, top50=top50, context=context, memory=memory,
                heads=4, feedforward_multiplier=2, dropout=0., normalization='per-source RMS plus log RMS',
                final_hidden=True, kv_reduction='mean over attention heads; retain each head coordinate',
                target='single future token; all MoE layers', head_sharing='one head and body per horizon')


def candidates(stage, incumbent):
    if stage == 1:
        return [config(d, w) for w in (256, 512, 1024) for d in (0, 1, 2, 4)]
    if stage == 2:
        return [dict(incumbent, source=s, top50=e) for s in SOURCE for e in (False, True)]
    if stage == 3:
        return [dict(incumbent, context=c) for c in (8, 32, 128)]
    return [dict(incumbent, memory=m) for m in ('none', 'router', 'kv', 'router+kv')]


def candidate_key(row):
    s=row['spec']
    return (row['validation_brier'],row['parameters'],s['context'],s['depth'],s['width'],digest(s))


class Architecture(nn.Module):
    def __init__(self, spec, info):
        super().__init__()
        self.spec, self.info = spec, info
        self.scount = len(selected_layers(info,spec['source']))+1+int(spec['top50'])
        w = spec['width']; H = info['H']; L = info['L']; E = info['E']
        self.project = nn.Linear(self.scount*(H+1), w)
        self.position = nn.Parameter(torch.zeros(spec['context'], w)) if spec['depth'] else None
        self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, spec['heads'], w*2,
            dropout=0., activation='gelu', batch_first=True, norm_first=True),
            spec['depth'], enable_nested_tensor=False) if spec['depth'] else nn.Sequential(nn.GELU(),nn.Linear(w,w),nn.GELU())
        self.head = nn.Linear(w, L*E)
        nn.init.normal_(self.head.weight, std=.005)
        nn.init.constant_(self.head.bias, math.log((info['k']/E)/(1-info['k']/E)))
        self.memories = spec['memory'].split('+') if spec['memory'] != 'none' else []
        if self.memories:
            self.layer_query = nn.Parameter(torch.zeros(L, w)); nn.init.normal_(self.layer_query, std=.01)
            self.keys = nn.ModuleDict(); self.values = nn.ModuleDict(); self.norm = nn.LayerNorm(w)
            for name in self.memories:
                kd, vd = (E, E) if name == 'router' else (info['K'], info['V'])
                self.keys[name] = nn.Linear(kd, w); self.values[name] = nn.Linear(vd, w)
            self.memory_head = nn.Linear(w, E)
            nn.init.zeros_(self.memory_head.weight); nn.init.zeros_(self.memory_head.bias)

    def forward(self, x, memories=None):
        if self.spec['depth']==0:x=x[:,-1:]
        x = x.float().reshape(*x.shape[:-1], self.scount, self.info['H'])
        rms = x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        x = torch.cat((x/rms, rms.log()), -1).flatten(-2)
        if self.spec['depth']:
            z = self.project(x)+self.position[None, -x.shape[1]:]
            mask = torch.ones(z.shape[1], z.shape[1], device=z.device, dtype=torch.bool).triu(1)
            h = self.body(z, mask=mask)[:, -1]
        else:h=self.body(self.project(x[:,-1]))
        out = self.head(h).reshape(-1, self.info['L'], self.info['E'])
        if self.memories:
            query = h[:, None]+self.layer_query[None]
            accum = torch.zeros_like(query)
            for name in self.memories:
                key, value = memories[name]
                key, value = key.float(), value.float()
                if name == 'router':
                    key = key.softmax(-1); value = value.softmax(-1)
                kk, vv = self.keys[name](key), self.values[name](value)
                score = torch.einsum('blw,bclw->blc', query, kk)/math.sqrt(query.shape[-1])
                accum = accum+torch.einsum('blc,bclw->blw', score.softmax(-1), vv)
            out = out+self.memory_head(self.norm(query+accum))
        return out


def load_architecture(config_path, model, horizon, root='data', device='cpu', load_weights=False):
    """Rebuild a selected head from best_arch.json (report_arch.py); checkpoint paths are relative to root."""
    bundle=json.loads(Path(config_path).read_text())
    assert bundle['schema_version']==1 and bundle['status']=='complete'
    item=dict(bundle['horizons'][str(horizon)][model])
    item['checkpoint']=str(Path(root)/item['checkpoint'])
    net=Architecture(item['architecture'],item['model_dimensions']).to(device)
    if load_weights:
        assert nl.sha(item['checkpoint'])==item['checkpoint_sha256']
        state=torch.load(item['checkpoint'],map_location=device,weights_only=False)
        net.load_state_dict(state['model'])
    return net,item


class Capture:
    def __init__(self, net, out, chunk=256):
        self.net, self.out, self.chunk = net, out, chunk
        self.gates = find_moe_layers(net)
        self.layers = [l for l, _ in self.gates]
        self.H, self.E, self.k = net.config.hidden_size, self.gates[0][1].weight.shape[0], net.config.num_experts_per_tok
        self.hidden_layers=list(range(len(net.model.layers)))
        self.info = dict(H=self.H,E=self.E,k=self.k,L=len(self.layers),layers=self.layers,hidden_layers=self.hidden_layers)
        self.take = None; self.selected = []; self.hidden = {}; self.routes = {}; self.router = {}; self.want_memory=False
        for l in self.hidden_layers:
            net.model.layers[l].post_attention_layernorm.register_forward_pre_hook(self.hidden_hook(l))
        for j, (_, gate) in enumerate(self.gates): gate.register_forward_hook(self.route_hook(j))

    def hidden_hook(self, layer):
        def hook(mod, args):
            if self.take is not None and len(self.take) and layer in self.selected:
                x = args[0].reshape(-1, self.H)
                self.hidden[layer] = x[self.take.to(x.device)].detach().half().cpu()
        return hook

    def route_hook(self, layer):
        def hook(mod, args, output):
            if isinstance(output, tuple): ids = output[0].reshape(-1, self.k)
            else: ids = output.reshape(-1, self.E).float().softmax(-1).topk(self.k, dim=-1).indices
            self.routes[layer] = ids.detach().to(torch.uint8).cpu()
            if self.want_memory and self.take is not None and len(self.take):
                x = args[0].reshape(-1, self.H)[self.take.to(args[0].device)]
                bias=getattr(mod,'bias',None)
                if hasattr(mod,'e_score_correction_bias'):
                    # DeepSeek-family gates evaluate the linear logits in FP32.
                    raw=F.linear(x.float(),mod.weight.float(),None if bias is None else bias.float())
                else:raw=F.linear(x,mod.weight,bias)
                self.router[layer] = raw.detach().half().cpu()
        return hook

    @staticmethod
    def cache_pair(cache, layer):
        # Pinned Transformers DynamicCache and remote-code tuple variants.
        if hasattr(cache, 'layers'):
            obj = cache.layers[layer]
            return obj.keys, obj.values
        if hasattr(cache, 'key_cache'): return cache.key_cache[layer], cache.value_cache[layer]
        return cache[layer][0], cache[layer][1]

    def extract(self, ids, endpoints, selected, context, memory=False, tag='capture'):
        self.selected = selected; self.want_memory = memory
        windows = np.maximum(0, np.asarray(endpoints)[:, None]+np.arange(1-context, 1))
        needed = np.unique(windows); compact = []; rr = []; router = []
        next_ids = []; next_prob = []; keys = []; values = []
        cache = step_cache(); emb = self.net.model.embed_tokens.weight
        with torch.inference_mode():
            for start in range(0, len(ids), self.chunk):
                end = min(start+self.chunk, len(ids)); select = needed[(needed>=start)&(needed<end)]-start
                self.take = torch.as_tensor(select, dtype=torch.long)
                self.hidden.clear(); self.routes.clear(); self.router.clear()
                res = self.net.model(input_ids=torch.tensor([ids[start:end]], device=emb.device),
                    attention_mask=torch.ones((1, end), dtype=torch.long, device=emb.device), past_key_values=cache, use_cache=True)
                cache = res.past_key_values
                rr.append(torch.stack([self.routes[j] for j in range(len(self.layers))], 1))
                if len(select):
                    h = res.last_hidden_state[0, self.take.to(res.last_hidden_state.device)]
                    top = self.net.lm_head(h.to(self.net.lm_head.weight.device)).float().softmax(-1).topk(50, dim=-1)
                    expected = (emb[top.indices.to(emb.device)].float()*top.values.to(emb.device)[..., None]).sum(1).half().cpu()
                    compact.append(torch.stack([self.hidden[l] for l in selected]+[h.detach().half().cpu(), expected], 1))
                    next_ids.append(top.indices.cpu().to(torch.int32)); next_prob.append(top.values.cpu())
                    if memory:
                        router.append(torch.stack([self.router[j] for j in range(len(self.layers))], 1))
                        kl, vl = [], []
                        for layer in self.layers:
                            k, v = self.cache_pair(cache, layer)
                            # Select only known tokens <= each endpoint; later cache entries cannot enter a window.
                            index = torch.as_tensor(start+select, device=k.device)
                            kl.append(k[0, :, index, :].float().mean(0).half().cpu())
                            vl.append(v[0, :, index.to(v.device), :].float().mean(0).half().cpu())
                        keys.append(torch.stack(kl, 1)); values.append(torch.stack(vl, 1))
                del res
        self.take = None
        at = torch.as_tensor(np.searchsorted(needed, endpoints))
        result = dict(x=torch.cat(compact).clone(), window=torch.as_tensor(np.searchsorted(needed, windows)),
            selected=selected, context=context, next_ids=torch.cat(next_ids)[at].clone(), next_prob=torch.cat(next_prob)[at].clone())
        if memory:
            result.update(router=torch.cat(router).clone(), K=torch.cat(keys).clone(), V=torch.cat(values).clone())
            self.info.update(K=result['K'].shape[-1], V=result['V'].shape[-1])
        del cache
        return result, torch.cat(rr).numpy()


def batch(record, spec, info, indices, device):
    layers = selected_layers(info,spec['source'])
    cols = [record['selected'].index(l) for l in layers]+[len(record['selected'])]
    if spec['top50']: cols.append(len(record['selected'])+1)
    wi = record['window'][indices, -spec['context']:]
    xwi=wi[:,-1:] if spec['depth']==0 else wi
    # Gather only requested layers; expanding all decoder layers first copies
    # several times as much CPU RAM on every optimizer microbatch.
    x = record['x'][xwi[..., None], cols].flatten(-2).to(device)
    memory = {}
    if 'router' in spec['memory']:
        a = record['router'][wi].to(device); memory['router']=(a, a)
    if 'kv' in spec['memory']:
        memory['kv']=(record['K'][wi].to(device), record['V'][wi].to(device))
    return x, memory


def fit_update(model, opt, record, spec, info, ni, device, microbatch=8):
    model.train(); opt.zero_grad(set_to_none=True)
    valid = record['valid'][:, ni]; order = torch.randperm(len(valid))
    denom = valid.sum().clamp_min(1); total = 0.
    for indices in order.split(microbatch):
        x, mem = batch(record, spec, info, indices, device)
        y = record['y'][indices, ni].to(device); v = valid[indices].to(device)
        loss = (F.binary_cross_entropy_with_logits(model(x, mem), y, reduction='none').mean((-1,-2))*v).sum()/denom.to(device)
        loss.backward(); total += float(loss.detach())
    nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
    return total


@torch.inference_mode()
def predictions(model, record, spec, info, device):
    model.eval(); out=[]
    for indices in torch.arange(len(record['window'])).split(8):
        x, mem = batch(record, spec, info, indices, device)
        out.append(model(x, mem).sigmoid().cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def validate(model, records, spec, info, ni, device):
    total = 0.; count = 0
    for r in records:
        p = predictions(model, r, spec, info, device); valid=r['valid'][:, ni].numpy()
        y = r['y'][:, ni].numpy()
        total += np.square(p[valid].astype(np.float64)-y[valid]).sum()
        count += int(valid.sum())*info['L']*info['E']
    assert count
    return total/count


def train_candidate(spec, info, memory, train_idx, val_idx, ni, epochs, dest, device, args):
    dest.mkdir(parents=True, exist_ok=True)
    fp = digest(dict(spec=spec, train_idx=train_idx, inputs=args.input_sha, N=args.N))
    done=dest/f'score-{epochs}.json'
    if done.exists() and json.loads(done.read_text())['epochs'] >= epochs:
        row=json.loads(done.read_text()); assert row['fingerprint']==fp; return row
    torch.manual_seed(SEED); np.random.seed(SEED)
    model=Architecture(spec, info).to(device); opt=torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=.01)
    path=dest/'checkpoint.pt'; completed=0; microbatch=args.microbatch
    if path.exists():
        ck=torch.load(path, map_location=device, weights_only=False); assert ck['fingerprint']==fp
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); completed=ck['completed'];microbatch=min(ck.get('microbatch',args.microbatch),args.microbatch)
        torch.set_rng_state(ck['rng'].cpu()); torch.cuda.set_rng_state(ck['gpu_rng'].cpu(), 0)
        del ck
    if completed==0 and str(device)!='cpu':
        free,_=torch.cuda.mem_get_info(0)
        parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
        per_row=spec['context']*(model.scount*info['H']*4*6+spec['width']*spec['depth']*64)
        budget=max(1,free-3*parameter_bytes-512*1024**2)
        microbatch=min(microbatch,max(1,int(budget/per_row)))
    order=[]
    for epoch in range(epochs):
        order.extend(np.asarray(train_idx)[np.random.default_rng(SEED+epoch).permutation(len(train_idx))].tolist())
    for step in range(completed, len(order)):
        loss=fit_update(model,opt,memory[order[step]],spec,info,ni,device,microbatch)
        if (step+1)%32==0 or step+1==len(order):
            nl.checkpoint(path, dict(model=model.state_dict(), optimizer=opt.state_dict(), completed=step+1,
                rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(0),fingerprint=fp,spec=spec,info=info,microbatch=microbatch))
            nl.atomic(dest/'progress.json', dict(completed=step+1,total=len(order),loss=loss,updated=time.time()))
            print('fit',dest.name,step+1,'/',len(order),loss,flush=True)
    score=validate(model,[memory[i] for i in val_idx],spec,info,ni,device) if val_idx else None
    row=dict(spec=spec, fingerprint=fp, microbatch=microbatch, epochs=epochs, updates=len(order), validation_brier=score,
        parameters=sum(p.numel() for p in model.parameters()), checkpoint=str(path), updated=time.time())
    nl.atomic(done,row); nl.atomic(dest/'score.json',row); del model,opt; gc.collect(); torch.cuda.empty_cache()
    return row


def capture_rows(stream, rows, specs, out, tag, ni, N):
    context=max(s['context'] for s in specs)
    selected=sorted(set(l for s in specs for l in selected_layers(stream.info,s['source'])))
    want=any(s['memory']!='none' for s in specs)
    memory=[]
    for i,r in enumerate(rows):
        t=positions(r); plen=len(r['prompt_ids'])
        rec,routes=stream.extract(r['prompt_ids']+r['gen_ids'],plen+t,selected,context,want,f'{tag}/{i}')
        rec['y'],rec['valid']=nl.targets(routes[plen:],t,stream.E)
        memory.append(rec)
        nl.atomic(out/'capture-progress.json',dict(stage=tag,completed=i+1,total=len(rows),
            ram_bytes=sum(sum(v.numel()*v.element_size() for v in m.values() if isinstance(v,torch.Tensor)) for m in memory),updated=time.time()))
        print('capture',tag,i+1,'/',len(rows),flush=True)
    return memory


def save_npz(path, **values):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(path)


@torch.inference_mode()
def benchmark(model, baseline, rec, spec, stream, ni, out, device):
    embedding=stream.net.model.embed_tokens.weight.detach().to(device)
    for name,net,conf in [('arch',model,spec),('nl3_tf1',baseline,config())]:
        for B in nl.BATCHES:
            path=out/'timing'/f'{name}-b{B}.json'
            if path.exists():continue
            indices=torch.arange(B)%len(rec['window']);x,mem=batch(rec,conf,stream.info,indices,device)
            ids=rec['next_ids'][indices].to(device).long();prob=rec['next_prob'][indices].to(device).float()
            def call():
                if conf['top50']:
                    expected=(embedding[ids].float()*prob[...,None]).sum(1).half()
                    x[:,-1,-stream.H:].copy_(expected)
                p=(net(x,horizon=ni) if name=='nl3_tf1' else net(x,mem)).sigmoid()
                order=torch.argsort(p,dim=-1,descending=True,stable=True)
                return [torch.zeros_like(p,dtype=torch.int32).scatter_(-1,order[...,:min(q*stream.k,stream.E)],1).amax(0) for q in (1,2,4,8)]
            net.eval()
            for _ in range(30):call()
            samples=[];wall=[];torch.cuda.synchronize()
            for _ in range(51):
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                start=time.perf_counter();a.record();call();b.record();b.synchronize()
                samples.append(a.elapsed_time(b));wall.append((time.perf_counter()-start)*1000)
            path.parent.mkdir(exist_ok=True)
            nl.atomic(path,dict(arch=name,N=NS[ni],batch=B,median_ms=float(np.median(samples)),p90_ms=float(np.quantile(samples,.9)),
                wall_median_ms=float(np.median(wall)),wall_p90_ms=float(np.quantile(wall,.9)),samples_ms=samples,wall_samples_ms=wall,
                parameters=sum(p.numel() for p in net.parameters()),device_name=torch.cuda.get_device_name(0),embedding_cache_bytes=embedding.numel()*embedding.element_size(),scope='one N, full target layers, raw top50 embedding lookup if enabled, RMS preprocessing, predictor, stable four-budget sort/union; resident history; excludes teacher KV/router production, LM head/top50 and transfers',
                history_bytes=sum(a.numel()*a.element_size() for pair in mem.values() for a in pair)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--checkpoint',required=True,help='frozen MoE model')
    p.add_argument('--inputs-dir',type=Path,required=True,help='<root>/step/nl-v1/inputs/<model>')
    p.add_argument('--baseline',type=Path,required=True,help='frozen nl3 heads: <root>/step/nl-v1/<model>/full/checkpoint.pt')
    p.add_argument('--out',type=Path,required=True,help='e.g. <root>/step/arch-v1/jobs/<model>-N<N>')
    p.add_argument('--N',type=int,choices=NS,required=True);p.add_argument('--chunk',type=int,default=256)
    p.add_argument('--microbatch',type=int,default=8)
    p.add_argument('--skip-timing',action='store_true')
    args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    nl.resolve_inputs(args);torch.set_num_threads(4)
    rows=[json.loads(s) for s in args.inputs.read_text().splitlines()]
    train=[r for r in rows if r['split']=='train'];tests=[r for r in rows if r['split']=='test']
    assert len(train)==1400 and len(tests)==600
    assert not {r['id'] for r in train}&{r['id'] for r in tests}
    fit=[i for i,r in enumerate(train) if not validation_prompt(r['id'])]
    val=[i for i,r in enumerate(train) if validation_prompt(r['id'])]
    assert fit and val and not {train[i]['id'] for i in fit}&{train[i]['id'] for i in val}
    args.input_sha=nl.sha(args.inputs);ni=NS.index(args.N)
    nl.atomic(out/'method.json',dict(model=args.model,N=args.N,seed=SEED,input_sha256=args.input_sha,
        train_sequences=1400,test_sequences=600,fit_sequences=len(fit),validation_sequences=len(val),
        validation_prompts=sorted({train[i]['id'] for i in val}),fit_prompts=sorted({train[i]['id'] for i in fit}),
        selection='minimum held-out-prompt single-token Brier; at fixed labels this maximizes expected kappa; no test selection',
        coarse_passes=4,refine_passes=8,refine_top=3,final_passes=8,hidden_states_saved=False,capture_policy='one RAM-only all-layer/window128/router+KV TRAIN master; each candidate selects its own causal subset; reconstruct after restart',
        history='only indices <= current t; first token repeated for short history, as nl3',
        baseline_sha256=nl.sha(args.baseline)))
    net=AutoModelForCausalLM.from_pretrained(args.checkpoint,torch_dtype=torch.bfloat16,device_map={'':0},
        trust_remote_code=True,attn_implementation=attention_implementation(args.model)).eval()
    net.requires_grad_(False);stream=Capture(net,out,args.chunk);device=torch.device('cuda',0)
    incumbent=config();ledger=[];train_memory=None
    def all_train_memory():
        nonlocal train_memory
        if train_memory is None:
            # A common causal master corpus avoids re-forwarding the frozen
            # teacher for every search stage and the final full-TRAIN refit.
            master=[config(source='all',context=128,memory='router+kv')]
            train_memory=capture_rows(stream,train,master,out,'train-RAM',ni,args.N)
        return train_memory
    for stage in range(1,5):
        selected=out/f'stage{stage}-selected.json'
        if selected.exists():
            result=json.loads(selected.read_text());incumbent=result['winner']['spec'];ledger.append(result);continue
        specs=candidates(stage,incumbent)
        memory=all_train_memory()
        coarse=[]
        for spec in specs:
            dest=out/f'stage{stage}'/digest(spec)[:12]
            coarse.append(train_candidate(spec,stream.info,memory,fit,val,ni,4,dest,device,args))
            keep={r['checkpoint'] for r in sorted(coarse,key=candidate_key)[:3]}
            for r in coarse:
                if r['checkpoint'] not in keep:Path(r['checkpoint']).unlink(missing_ok=True)
        finalists=sorted(coarse,key=candidate_key)[:3]
        refined=[train_candidate(r['spec'],stream.info,memory,fit,val,ni,8,Path(r['checkpoint']).parent,device,args) for r in finalists]
        winner=min(refined,key=candidate_key)
        result=dict(stage=stage,winner=winner,coarse=coarse,refined=refined,selection_split='validation only')
        nl.atomic(selected,result);ledger.append(result);incumbent=winner['spec']
        # All next-stage candidates restart from the fixed seed; retain the
        # selection ledger but release completed optimizer checkpoints.
        for path in (out/f'stage{stage}').glob('*/checkpoint.pt'):path.unlink(missing_ok=True)
        del memory;gc.collect();torch.cuda.empty_cache()
    # Freeze the architecture before refitting all original TRAIN sequences.
    nl.atomic(out/'selected.json',dict(N=args.N,model=args.model,spec=incumbent,stages=ledger,
        selection_complete_before_test=True,input_sha256=args.input_sha))
    finaldir=out/'final';finaldir.mkdir(exist_ok=True)
    # Infer KV dimensions even when restarting directly at final evaluation.
    if incumbent['memory']!='none' and 'K' not in stream.info:
        r=train[0];probe,_=stream.extract(r['prompt_ids']+r['gen_ids'][:2],[len(r['prompt_ids'])],[],1,True,'infer-KV-dimensions');del probe
    if not (finaldir/'score.json').exists():
        memory=all_train_memory()
        train_candidate(incumbent,stream.info,memory,list(range(1400)),[],ni,8,finaldir,device,args)
        del memory
    train_memory=None;gc.collect();torch.cuda.empty_cache()
    ck=torch.load(finaldir/'checkpoint.pt',map_location=device,weights_only=False)
    assert ck['completed']==11200
    model=Architecture(incumbent,stream.info).to(device);model.load_state_dict(ck['model'])
    if 'optimizer' in ck:
        ck.pop('optimizer');nl.checkpoint(finaldir/'checkpoint.pt',ck)
    del ck
    baseline=nl.Predictor(stream.H,len(source_layers(stream.layers,'nl3'))+2,len(stream.layers),stream.E,stream.k,'tf1',256,32).to(device)
    state=torch.load(args.baseline,map_location='cpu',weights_only=False);baseline.load_state_dict(state['models']['tf1']);del state
    baseline.eval();model.eval()
    specs=[incumbent,config()];context=max(s['context'] for s in specs)
    layers=sorted(set(l for s in specs for l in selected_layers(stream.info,s['source'])))
    want=incumbent['memory']!='none'
    def predict_pair(rec):
        pred=predictions(model,rec,incumbent,stream.info,device)
        old=[]
        for indices in torch.arange(len(rec['window'])).split(8):
            x,_=batch(rec,config(),stream.info,indices,device)
            with torch.inference_mode():old.append(baseline(x,horizon=ni).sigmoid().cpu().numpy())
        return dict(arch=pred,nl3_tf1=np.concatenate(old))
    ix=np.load(args.fork/'index.npz');lookup={(str(ix['prompts'][p]),int(t)):i for i,(p,t) in enumerate(zip(ix['pid'],ix['t']))}
    fixture=None;first_fork=None
    for row in map(json.loads,args.fork_inputs.read_text().splitlines()):
        ts=sorted(t for t in row['forks'] if not ix['train'][lookup[row['id'],t]])
        if not ts:continue
        if first_fork is None:first_fork=(row,ts)
        path=out/'fork'/(row['id']+'.npz')
        if path.exists():continue
        index=np.array([lookup[row['id'],t] for t in ts]);assert not ix['train'][index].any()
        rec,_=stream.extract(row['prompt_ids']+row['trunk_ids'][:max(ts)],len(row['prompt_ids'])+np.array(ts)-1,layers,context,want,'test-fork/'+row['id'])
        save_npz(path,index=index,**predict_pair(rec))
        if fixture is None:fixture=rec
        print('test-fork',row['id'],flush=True)
    for row in tests:
        path=out/'step'/f"{row['id']}_s{row['sample']}.npz"
        if path.exists():continue
        t=positions(row,16,True);plen=len(row['prompt_ids']);n=len(row['gen_ids'])
        rec,routes=stream.extract(row['prompt_ids']+row['gen_ids'],plen+t,layers,context,want,'test-step/'+path.name)
        routes=routes[plen:]
        archived=args.step_targets/path.name
        if archived.exists():
            with np.load(archived) as z:
                np.testing.assert_array_equal(z['token_id'],row['gen_ids']);routes=z['topk_idx']
        at=t+args.N;valid=at<n
        save_npz(path,t=t,valid=valid,target=routes[np.minimum(at,n-1)],current=routes[t],**predict_pair(rec))
        print('test-step',path.name,flush=True)
    if not args.skip_timing and len(list((out/'timing').glob('*.json')))!=10:
        if fixture is None:
            row,ts=first_fork
            fixture,_=stream.extract(row['prompt_ids']+row['trunk_ids'][:max(ts)],len(row['prompt_ids'])+np.array(ts)-1,layers,context,want,'timing-fixture')
        # Largest all-layer/window128/B128 probes need the teacher's GPU RAM.
        # Move frozen weights to host, keep only the checkpoint embedding on GPU.
        # Both selected architecture and nl3 baseline use this same timing setup.
        net.cpu();gc.collect();torch.cuda.empty_cache()
        benchmark(model,baseline,fixture,incumbent,stream,ni,out,device)
    nl.atomic(out/'info.json',stream.info)
    nl.atomic(out/'done.json',dict(complete=True,model=args.model,N=args.N,step_files=len(list((out/'step').glob('*.npz'))),
        fork_files=len(list((out/'fork').glob('*.npz'))),selected=incumbent,final_updates=11200,finished=time.time()))


if __name__=='__main__':main()
