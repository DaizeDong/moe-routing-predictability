#!/usr/bin/env python3
"""Chunked, causal teacher-forced compact step features (GPU). Hidden states are never saved.

For every generated token t of every cohort sequence this records:
  row        raw pre-RMSNorm h at each MoE layer projected on the top-32 right
             singular vectors of W*gamma (router row space), plus its RMS
  lens       RMSNorm_target(h_source) @ W_target.T for layer pairs l -> l+1, l+4
             and l -> last three MoE layers (router lens; raw logits, no bias)
  attention_route   head-mean causal attention of the last query at three
             sampled layers times the binary routes of every earlier token
  next_embed_score  top-50 next-token probabilities times input embeddings,
             then target RMSNorm and router (raw logits)
  top50_id / top50_prob, topk_idx (actual route), router_logits, token_id

Row t holds gen_ids[t] and its actual route; the next-token logits predict gen_ids[t+1].
Output: <out>/<id>_s<sample>.npz, bases.npz and manifest.json.
"""
# from 代码/step_features_v1.py
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from common import find_moe_layers, step_cache


class Features:
    def __init__(self, model):
        self.model = model
        self.gates = find_moe_layers(model)
        self.layers = [l for l, _ in self.gates]
        self.k = model.config.num_experts_per_tok
        self.E = self.gates[0][1].weight.shape[0]
        self.sampled = sorted(set([0, len(self.layers)//2, len(self.layers)-1]))
        self.pairs = [(j, J) for j, l in enumerate(self.layers)
                      for J, L in enumerate(self.layers)
                      if L in {l+1, l+4, *self.layers[-3:]} and L > l]
        self.spec = []
        self.bases = {}
        for j, (l, gate) in enumerate(self.gates):
            norm = model.model.layers[l].post_attention_layernorm
            w = gate.weight.detach().float()
            gamma = norm.weight.detach().float().to(w.device)
            wt = w*gamma[None]
            _, singular, vh = torch.linalg.svd(wt, full_matrices=False)
            # Fix the sign of each singular vector by its largest-magnitude coordinate.
            vh *= torch.where(vh.gather(1, vh.abs().argmax(1, keepdim=True)) < 0, -1., 1.)
            basis = vh[:32].T.contiguous()
            self.spec.append(dict(wt=wt, basis=basis, eps=norm.variance_epsilon))
            self.bases[f'layer_{l}'] = basis.half().cpu().numpy()
            self.bases[f'singular_{l}'] = singular.cpu().numpy()
        self.lenses = {}
        for j, J in self.pairs:
            self.lenses[j, J] = self.spec[J]['wt'].to(self.spec[j]['wt'].device)
        for j, (l, gate) in enumerate(self.gates):
            model.model.layers[l].post_attention_layernorm.register_forward_pre_hook(self.norm_hook(j))
            gate.register_forward_hook(self.gate_hook(j))
        for j in self.sampled:
            model.model.layers[self.layers[j]].self_attn.register_forward_hook(self.attention_hook(j))

    def attention_hook(self, j):
        def capture(mod, args, output):
            if self.keep:
                self.attention[j] = output[1][0, :, -self.keep:].float().mean(0)
        return capture

    def norm_hook(self, j):
        def capture(mod, args):
            if self.keep == 0:
                return
            x = args[0].reshape(-1, args[0].shape[-1])[-self.keep:].float()
            s = self.spec[j]
            self.row[j] = (x @ s['basis']).half().cpu()
            self.rms[j] = x.square().mean(-1).sqrt().half().cpu()
            for src, J in self.pairs:
                if src != j:
                    continue
                z = x*torch.rsqrt(x.square().mean(-1, keepdim=True)+self.spec[J]['eps'])
                self.lens[j, J] = F.linear(z, self.lenses[j, J]).half().cpu()
        return capture

    def gate_hook(self, j):
        def capture(mod, args, output):
            if hasattr(mod, 'e_score_correction_bias'):
                idx = output[0].reshape(-1, self.k)
                if self.keep:
                    x = args[0].reshape(-1, args[0].shape[-1])[-self.keep:]
                    self.logits[j] = F.linear(x.float(), mod.weight.float()).half().cpu()
            else:
                idx = output.reshape(-1, self.E).float().softmax(-1).topk(self.k, dim=-1).indices
                if self.keep:
                    self.logits[j] = output.reshape(-1, self.E)[-self.keep:].half().cpu()
            self.top[j] = idx.to(torch.uint8).cpu()
        return capture

    def reset(self, keep):
        self.keep = keep
        self.row, self.rms, self.lens, self.top = {}, {}, {}, {}
        self.attention = {}
        self.logits = {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Hugging Face id or local folder of the MoE model')
    p.add_argument('--data', type=Path, required=True, help='cohort JSONL from cohort_select.py')
    p.add_argument('--out', type=Path, required=True, help='e.g. data/step/feat/<model>')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--chunk', type=int, default=64)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(4)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.json').exists():
        print(f'complete: {out}', flush=True)
        return
    model = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16,
        device_map='auto', trust_remote_code=True, attn_implementation='eager').eval()
    rec = Features(model)
    np.savez_compressed(out/'bases.npz', **rec.bases)
    rows = [json.loads(s) for s in open(a.data)]
    si, sn = map(int, a.shard.split('/'))
    rows = rows[si::sn]
    if a.limit:
        rows = rows[:a.limit]
    metas = []
    emb = model.model.embed_tokens.weight
    for number, r in enumerate(rows):
        start_time = time.time()
        ids = r['prompt_ids']+r['gen_ids']
        plen = len(r['prompt_ids'])
        # Routes stay in RAM only for the causal attention weighting, including prefill.
        history = np.zeros((len(ids), len(rec.sampled), rec.E), np.float32)
        chunks = {name: [] for name in ('row', 'rms', 'lens', 'attention_route', 'next_embed_score',
                                        'top50_id', 'top50_prob', 'topk_idx', 'router_logits')}
        cache = step_cache()
        with torch.inference_mode():
            for begin in range(0, len(ids), a.chunk):
                end = min(begin+a.chunk, len(ids))
                keep = max(0, end-max(begin, plen))
                rec.reset(keep)
                result = model(input_ids=torch.tensor([ids[begin:end]], device=emb.device),
                               attention_mask=torch.ones((1, end), dtype=torch.long, device=emb.device),
                               past_key_values=cache, use_cache=True, output_attentions=bool(keep))
                cache = result.past_key_values
                top = torch.stack([rec.top[j] for j in range(len(rec.layers))], dim=1).numpy()
                for s, j in enumerate(rec.sampled):
                    for h in range(rec.k):
                        history[np.arange(begin, end), s, top[:, j, h]] = 1
                if keep:
                    chunks['row'].append(torch.stack([rec.row[j] for j in range(len(rec.layers))], dim=1).numpy())
                    chunks['rms'].append(torch.stack([rec.rms[j] for j in range(len(rec.layers))], dim=1).numpy())
                    chunks['lens'].append(torch.stack([rec.lens[pair] for pair in rec.pairs], dim=1).numpy())
                    chunks['topk_idx'].append(top[-keep:])
                    chunks['router_logits'].append(torch.stack([rec.logits[j] for j in range(len(rec.layers))], dim=1).numpy())
                    ar = []
                    for s, j in enumerate(rec.sampled):
                        attn = rec.attention[j][:, :end]
                        route = torch.from_numpy(history[:end, s]).to(attn.device)
                        ar.append((attn @ route).half().cpu().numpy())
                    chunks['attention_route'].append(np.stack(ar, axis=1))
                    logits = result.logits[0, -keep:].float()
                    probs = logits.softmax(-1).topk(50, dim=-1)
                    prob = probs.values.to(emb.device)
                    ti = probs.indices.to(emb.device)
                    expected = (emb[ti].float()*prob[..., None]).sum(1)
                    es = []
                    for s in rec.spec:
                        x = expected.to(s['wt'].device)
                        x = x*torch.rsqrt(x.square().mean(-1, keepdim=True)+s['eps'])
                        es.append(F.linear(x, s['wt']).half().cpu().numpy())
                    chunks['next_embed_score'].append(np.stack(es, axis=1))
                    chunks['top50_id'].append(ti.to(torch.int32).cpu().numpy())
                    chunks['top50_prob'].append(prob.half().cpu().numpy())
                del result
        data = {name: np.concatenate(parts) for name, parts in chunks.items()}
        data['token_id'] = np.asarray(r['gen_ids'], np.int32)
        assert all(len(v) == len(r['gen_ids']) for v in data.values())
        name = f"{r['id']}_s{r['sample']}.npz"
        np.savez_compressed(out/name, **data)
        meta = dict(id=r['id'], sample=r['sample'], split=r['split'], domain=r['domain'],
                    generated_length=len(r['gen_ids']), prompt_length=plen, file=name,
                    seconds=time.time()-start_time)
        metas.append(meta)
        print(json.dumps(dict(sequence=number, **meta)), flush=True)
        del cache, history, chunks, data
    manifest = dict(model=a.checkpoint, input_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(), shard=a.shard,
        E=rec.E, k=rec.k, moe_layers=rec.layers, rank=32,
        lens_pairs=[[rec.layers[j], rec.layers[J]] for j, J in rec.pairs],
        attention_layers=[rec.layers[j] for j in rec.sampled], sequences=metas,
        full_router_logits=True, chunk=a.chunk, hidden_states_saved=False)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
