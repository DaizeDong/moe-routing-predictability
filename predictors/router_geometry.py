#!/usr/bin/env python3
"""Read the pinned router and RMSNorm weights only (CPU, no full model load).

Writes <root>/step/hidden/<model>/geometry.npz with
  Wt   [L, E, H]  router weight times the RMSNorm gamma of each MoE layer
  V    [L, H, 32] row-space basis saved by capture_step_features.py
  B    [L, E, 32] Wt @ V, the router seen through the 32-dim projection
  bias [L, E]     e_score_correction_bias (zeros for softmax routers)
and geometry.json (E, k, layers, norm eps, group-limited routing settings).
"""
# from 代码/step_hidden_geometry_v1.py
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from common import DEFAULT_ROOT, MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--checkpoint', type=Path, required=True, help='local folder with config.json and safetensors shards')
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    a = p.parse_args()
    model, hf = a.model, a.checkpoint
    folder = a.root/'step/feat'/model
    m = json.loads((folder/'manifest.json').read_text())
    config = json.loads((hf/'config.json').read_text())
    wm = json.loads((hf/'model.safetensors.index.json').read_text())['weight_map']

    def get(key):
        with safe_open(hf/wm[key], framework='pt', device='cpu') as f:
            return f.get_tensor(key).to(torch.bfloat16).float().numpy()
    weights, bias, V = [], [], []
    bases = np.load(folder/'bases.npz')
    for layer in m['moe_layers']:
        stem = f'model.layers.{layer}.'
        W = get(stem+'mlp.gate.weight')
        gamma = get(stem+'post_attention_layernorm.weight')
        weights.append(W*gamma[None])
        V.append(bases[f'layer_{layer}'].astype(np.float32))
        bias.append(np.zeros(m['E'], np.float32) if model.startswith('Qwen') else get(stem+'mlp.gate.e_score_correction_bias'))
    weights = np.stack(weights)
    V = np.stack(V)
    out = a.root/'step/hidden'/model
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out/'geometry.npz', Wt=weights, V=V, B=np.einsum('leh,lhr->ler', weights, V), bias=np.stack(bias))
    (out/'geometry.json').write_text(json.dumps(dict(model=model, E=m['E'], k=m['k'], layers=m['moe_layers'],
        norm_eps=config['rms_norm_eps'], n_group=config.get('n_group', 1), topk_group=config.get('topk_group', 1),
        dtype='model loading BF16, matrix arithmetic FP32', full_hidden_saved=False), indent=2))
    print(model, 'geometry saved', flush=True)


if __name__ == '__main__':
    main()
