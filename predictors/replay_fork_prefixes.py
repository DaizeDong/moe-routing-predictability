#!/usr/bin/env python3
"""Replay only the real experiment-10 fork prefixes and record their actual routes (GPU).

Never loads branch tokens: each prompt is replayed through prompt + trunk up to
its last fork point. Saves <out>/<id>.npz (tokens, routes), the router and
RMSNorm weights (weights.npz), the BF16 input embedding (embedding.bf16 +
embedding.json) and done.json. Default output: <root>/step/fork11/prefix/<model>.
"""
# from 代码/step_fork_prefix_v1.py
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from common import DEFAULT_ROOT, MODELS, attention_implementation, find_moe_layers, step_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--chunk', type=int, default=256)
    p.add_argument('--batch', type=int, default=4)
    a = p.parse_args()
    inputs = a.root/'step/fork11'/f'{a.model}-inputs.jsonl'
    out = a.root/'step/fork11/prefix'/a.model
    out.mkdir(parents=True, exist_ok=True)
    if (out/'done.json').exists():
        return
    torch.set_num_threads(4)
    net = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16, device_map='auto',
        trust_remote_code=True, attn_implementation=attention_implementation(a.model)).eval()
    gates = find_moe_layers(net)
    k = net.config.num_experts_per_tok
    weights, gammas, biases = [], [], []
    state = {}

    def hook(j):
        def take(mod, args, output):
            if isinstance(output, tuple):
                route = output[0].reshape(-1, k)
            else:
                route = output.reshape(-1, mod.weight.shape[0]).float().softmax(-1).topk(k, dim=-1).indices
            state[j] = route.to(torch.uint8)
        return take
    for j, (layer, gate) in enumerate(gates):
        weights.append(gate.weight.detach().float().cpu().numpy())
        gammas.append(net.model.layers[layer].post_attention_layernorm.weight.detach().float().cpu().numpy())
        biases.append(gate.e_score_correction_bias.detach().float().cpu().numpy() if hasattr(gate, 'e_score_correction_bias')
                      else np.zeros(gate.weight.shape[0], np.float32))
        gate.register_forward_hook(hook(j))
    np.savez(out/'weights.npz', W=np.stack(weights), gamma=np.stack(gammas), bias=np.stack(biases))
    emb = net.model.embed_tokens.weight.detach().cpu().contiguous()
    emb.view(torch.int16).numpy().tofile(out/'embedding.bf16')
    (out/'embedding.json').write_text(json.dumps(dict(shape=list(emb.shape), dtype='BF16',
        sha256=hashlib.sha256((out/'embedding.bf16').read_bytes()).hexdigest())))
    del emb
    rows = [json.loads(s) for s in inputs.read_text().splitlines()]
    start = time.monotonic()
    pending = [r for r in rows if not (out/(r['id']+'.npz')).exists()]

    def ids(r):
        return r['prompt_ids']+r['trunk_ids'][:max(r['forks'])] if r['forks'] else r['prompt_ids']
    pending.sort(key=lambda r: len(ids(r)))
    for begin in range(0, len(pending), a.batch):
        batch = pending[begin:begin+a.batch]
        tokens = [ids(r) for r in batch]
        width = max(map(len, tokens))
        size = len(batch)
        device = net.model.embed_tokens.weight.device
        inputs_t = torch.zeros((size, width), dtype=torch.long, device=device)
        mask = torch.zeros_like(inputs_t)
        for b, seq in enumerate(tokens):
            inputs_t[b, -len(seq):] = torch.tensor(seq, device=device)
            mask[b, -len(seq):] = 1
        positions = (mask.cumsum(-1)-1).clamp_min(0)
        cache = step_cache()
        chunks = []
        for offset in range(0, width, a.chunk):
            end = min(width, offset+a.chunk)
            state.clear()
            with torch.inference_mode():
                result = net.model(input_ids=inputs_t[:, offset:end], attention_mask=mask[:, :end],
                                   position_ids=positions[:, offset:end], past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            block = torch.stack([state[j] for j in range(len(gates))], dim=1)
            chunks.append(block.reshape(size, end-offset, len(gates), k).cpu().numpy())
            del result
        routes = np.concatenate(chunks, axis=1)
        for b, (r, seq) in enumerate(zip(batch, tokens)):
            path = out/(r['id']+'.npz')
            tmp = path.with_suffix('.tmp.npz')
            route = routes[b, -len(seq):]
            assert route.shape == (len(seq), len(gates), k)
            np.savez_compressed(tmp, tokens=np.asarray(seq, np.int32), routes=route)
            tmp.replace(path)
        del cache
        print(a.model, begin+len(batch), len(pending), 'seconds', round(time.monotonic()-start, 1), flush=True)
    records = [dict(id=r['id'], file=r['id']+'.npz', sha256=hashlib.sha256((out/(r['id']+'.npz')).read_bytes()).hexdigest()) for r in rows]
    (out/'done.json').write_text(json.dumps(dict(model=a.model, files=records,
        input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(), chunk=a.chunk, batch=a.batch,
        layers=[j for j, g in gates], scope='prompt plus real trunk to last fork only; no branch tokens loaded'), indent=2))


if __name__ == '__main__':
    main()
