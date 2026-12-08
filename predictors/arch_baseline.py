#!/usr/bin/env python3
"""Frozen nl3 TF1 predictions on all 600 TEST step sequences, four horizons in one pass (GPU).

The architecture search scores its selected head against the frozen nl3 TF1
head on the same 600 TEST sequences. 120 of them already exist from
stream_heads.py (full/step); the remaining 480 are computed here with the
original Stream capture (context 32), independent of the selected architecture.
Output: <out>/step/<id>_s<k>.npz with t and tf1 [positions, 4 horizons, L, E].
"""
# from 代码/step_arch_baseline_v1.py
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import stream_heads as nl
from arch_search import positions, save_npz
from common import attention_implementation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--checkpoint', required=True, help='frozen MoE model')
    p.add_argument('--inputs', type=Path, required=True, help='<root>/step/nl-v1/inputs/<model>/inputs.jsonl')
    p.add_argument('--heads', type=Path, required=True, help='<root>/step/nl-v1/<model>/full (checkpoint.pt and step/)')
    p.add_argument('--out', type=Path, required=True, help='e.g. <root>/step/arch-v1/baseline/<model>')
    p.add_argument('--chunk', type=int, default=256)
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = [json.loads(line) for line in a.inputs.read_text().splitlines()]
    tests = [r for r in rows if r['split'] == 'test']
    device = torch.device('cuda', 0)
    net = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16, device_map={'': 0},
        trust_remote_code=True, attn_implementation=attention_implementation(a.model)).eval()
    net.requires_grad_(False)
    stream = nl.Stream(net, SimpleNamespace(context=32, chunk=a.chunk), out)
    model = nl.Predictor(stream.H, len(stream.source_layers)+2, len(stream.layers), stream.E, stream.k, 'tf1', 256, 32).to(device)
    state = torch.load(a.heads/'checkpoint.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['models']['tf1'])
    del state
    model.eval()
    for row in tests:
        path = out/'step'/f"{row['id']}_s{row['sample']}.npz"
        if path.exists():
            continue
        t = positions(row, 16, True)
        source = a.heads/'step'/path.name
        if source.exists():
            with np.load(source) as z:
                np.testing.assert_array_equal(t, z['t'])
                save_npz(path, t=t, tf1=z['tf1'])
            tag = 'archived'
        else:
            x, _ = stream.extract(row['prompt_ids']+row['gen_ids'], len(row['prompt_ids'])+t, 'baseline-step/'+path.name)
            pred = nl.predict({'tf1': model}, x, device)['tf1']
            assert np.isfinite(pred).all()
            save_npz(path, t=t, tf1=pred)
            tag = 'new'
        print('baseline-step', path.name, tag, flush=True)
    nl.atomic(out/'method.json', dict(model=a.model, input_sha256=nl.sha(a.inputs), checkpoint_sha256=nl.sha(a.heads/'checkpoint.pt'),
        context=32, chunk=a.chunk, horizons=list(nl.NS), test_sequences=len(tests), position_seed=20261105))
    nl.atomic(out/'done.json', dict(complete=True, test_sequences=len(tests)))


if __name__ == '__main__':
    main()
