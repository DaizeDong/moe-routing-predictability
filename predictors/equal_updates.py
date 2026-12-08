#!/usr/bin/env python3
"""Continue the 400-sequence pilot to the full cohort's Adam step count (GPU).

Separates "more updates" from "more data": the pilot400 heads (400 sequences,
8 passes = 3,200 updates) are resumed and replayed from RAM until they reach the
full run's 11,200 updates (28 passes over the same 400 sequences). Only the
predictor, optimizer and RNG are serialized; frozen-teacher activations are
rebuilt in RAM on every restart. Writes <out>/equal_steps/{checkpoint.pt,fork,step}.
Reported by report_updates.py as the 'small_equal' group.
"""
# from 代码/step_nl3_v1.py
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import stream_heads as original
from common import attention_implementation


def adam_steps(state):
    values = {int(v['step']) for v in state['state'].values() if 'step' in v}
    assert len(values) == 1, values
    return values.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--checkpoint', required=True, help='frozen MoE model')
    p.add_argument('--inputs-dir', type=Path, required=True)
    p.add_argument('--heads', type=Path, required=True, help='stream_heads.py output folder (pilot400/ and full/)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=32)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--positions', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--chunk', type=int, default=256)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    original.resolve_inputs(a)
    original.ARCHES = ('mlp', 'tf1')
    torch.set_num_threads(4)
    torch.manual_seed(original.SEED)
    np.random.seed(original.SEED)
    rows = [json.loads(s) for s in a.inputs.read_text().splitlines()]
    train = [r for r in rows if r['split'] == 'train']
    pilot_path = a.heads/'pilot400/checkpoint.pt'
    pilot = torch.load(pilot_path, map_location='cpu', weights_only=False)
    full = torch.load(a.heads/'full/checkpoint.pt', map_location='cpu', weights_only=False)
    assert pilot['input_sha256'] == full['input_sha256'] == original.sha(a.inputs)
    target_steps = {adam_steps(full['opts'][arch]) for arch in original.ARCHES}
    start_steps = {adam_steps(pilot['opts'][arch]) for arch in original.ARCHES}
    assert len(target_steps) == len(start_steps) == 1
    target_steps = target_steps.pop()
    start_steps = start_steps.pop()
    assert target_steps % 400 == 0
    # train_phase counts one online pass plus args.epochs RAM replay passes.
    a.epochs = target_steps//400-1
    stage = a.out/'equal_steps'
    stage.mkdir(exist_ok=True)
    if not (stage/'checkpoint.pt').exists():
        shutil.copy2(pilot_path, stage/'checkpoint.pt')
    original.atomic(a.out/'provenance.json', dict(model=a.model, input_sha256=original.sha(a.inputs),
        pilot_checkpoint_sha256=original.sha(pilot_path), full_checkpoint_sha256=original.sha(a.heads/'full/checkpoint.pt'),
        train_sequences=400, full_train_sequences=len(train), starting_adam_steps=start_steps,
        target_adam_steps=target_steps, total_passes=target_steps//400, continuation_of='pilot400',
        architectures=list(original.ARCHES), horizons=list(original.NS), hidden_states_saved=False))
    del pilot, full
    device = torch.device('cuda', 0)
    net = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16, device_map={'': 0},
        trust_remote_code=True, attn_implementation=attention_implementation(a.model)).eval()
    net.requires_grad_(False)
    stream = original.Stream(net, a, a.out)
    models = original.train_phase(stream, train[:400], a, 'equal_steps', a.out, device)
    state = torch.load(stage/'checkpoint.pt', map_location='cpu', weights_only=False)
    for arch in original.ARCHES:
        assert adam_steps(state['opts'][arch]) == target_steps
    del state
    original.atomic(a.out/'update_validation.json', dict(adam_steps=target_steps, sequences=400,
        passes=target_steps//400, full_sequences=len(train), all_architectures_match=True))
    original.evaluate_forks(stream, models, a, 'equal_steps', a.out, device)
    original.evaluate_steps(stream, models, a, 'equal_steps', a.out, device)
    original.atomic(a.out/'done.json', dict(complete=True, model=a.model, adam_steps=target_steps))


if __name__ == '__main__':
    main()
