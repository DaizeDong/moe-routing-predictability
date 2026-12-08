#!/usr/bin/env python3
"""One model x data-size job of the data curve: native and update-matched heads (GPU).

Trains MLP and TF1 streaming heads (stream_heads.py architecture and
hyperparameters, seed 20261107) on one cohort from data_curve_inputs.py:
one online pass gives the 'native' checkpoint (updates = sequences), then
deterministic shuffled RAM replay continues to --target-updates (the number of
sequences in the largest cohort of this model) for the 'equal' checkpoint.
Both are scored on the TEST forks and on all 600 TEST step sequences, using the
archived TEST targets. Output: <out>/{native,equal}/{checkpoint.pt,fork,step}.
"""
# from 代码/step_nl4_v1.py
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import stream_heads as original
from common import attention_implementation


def adam_steps(opts):
    counts = [{int(v['step']) for v in o.state_dict()['state'].values() if 'step' in v} for o in opts.values()]
    assert all(len(v) == 1 for v in counts) and len(set(next(iter(v)) for v in counts)) == 1, counts
    return next(iter(counts[0]))


def order_for(n, target):
    """First pass in cohort order, then seeded permutations until target updates."""
    order = list(range(n))
    epoch = 0
    while len(order) < target:
        order.extend(np.random.default_rng(original.SEED+epoch).permutation(n).tolist())
        epoch += 1
    return order[:target]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--checkpoint', required=True, help='frozen MoE model')
    p.add_argument('--inputs', type=Path, required=True, help='cohort JSONL, e.g. <root>/step/nl4-v1/inputs/<model>/14k.jsonl')
    p.add_argument('--test-inputs', type=Path, required=True, help='<root>/step/nl4-v1/inputs/<model>/test.jsonl')
    p.add_argument('--nl-inputs-dir', type=Path, required=True, help='<root>/step/nl-v1/inputs/<model> (fork cohort)')
    p.add_argument('--out', type=Path, required=True, help='e.g. <root>/step/nl4-v1/jobs/<model>-14k')
    p.add_argument('--target-updates', required=True, type=int)
    p.add_argument('--context', type=int, default=32)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--positions', type=int, default=32)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--chunk', type=int, default=256)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.fork = a.nl_inputs_dir/'fork'
    a.fork_inputs = a.nl_inputs_dir/'fork-inputs.jsonl'
    original.ARCHES = ('mlp', 'tf1')
    torch.set_num_threads(4)
    torch.manual_seed(original.SEED)
    np.random.seed(original.SEED)
    rows = [json.loads(s) for s in a.inputs.read_text().splitlines()]
    tests = [json.loads(s) for s in a.test_inputs.read_text().splitlines()]
    assert all(r['split'] == 'test' for r in tests)
    assert all(r['split'] == 'train' for r in rows) and len(rows) <= a.target_updates
    assert not {r['id'] for r in rows} & {r['id'] for r in tests}
    original.atomic(a.out/'provenance.json', dict(model=a.model, train_sequences=len(rows), test_sequences=len(tests),
        target_updates=a.target_updates, native_updates=len(rows), input_sha256=original.sha(a.inputs),
        test_sha256=original.sha(a.test_inputs), initialization_seed=original.SEED, architectures=original.ARCHES,
        horizons=original.NS, positions=a.positions, width=a.width, context=a.context, lr=a.lr, weight_decay=.01,
        replay='one online pass, then deterministic shuffled RAM replay up to the exact target updates', hidden_states_saved=False))
    device = torch.device('cuda', 0)
    net = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16, device_map={'': 0},
        trust_remote_code=True, attn_implementation=attention_implementation(a.model)).eval()
    net.requires_grad_(False)
    stream = original.Stream(net, a, a.out)
    models, opts = original.make_models(stream, a, device)
    statepath = a.out/'checkpoint.pt'
    completed = 0
    state = None
    if statepath.exists():
        state = torch.load(statepath, map_location='cpu', weights_only=False)
        assert state['input_sha256'] == original.sha(a.inputs) and state['target_updates'] == a.target_updates
        for arch in original.ARCHES:
            models[arch].load_state_dict(state['models'][arch])
            opts[arch].load_state_dict(state['opts'][arch])
        completed = state['completed']
        assert adam_steps(opts) == completed

    def save(path, done):
        original.checkpoint(path, dict(models={k: v.state_dict() for k, v in models.items()},
            opts={k: v.state_dict() for k, v in opts.items()}, completed=done,
            rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(0),
            input_sha256=original.sha(a.inputs), target_updates=a.target_updates))

    def restore_rng():
        if state is not None:
            torch.set_rng_state(state['rng'])
            torch.cuda.set_rng_state(state['gpu_rng'], 0)
    memory = []
    order = order_for(len(rows), a.target_updates)
    if completed == len(rows) and not (a.out/'native/checkpoint.pt').exists():
        (a.out/'native').mkdir(exist_ok=True)
        restore_rng()
        save(a.out/'native/checkpoint.pt', completed)
    if completed < a.target_updates:
        # Rebuild the RAM features after a restart. Model inference does not touch
        # the head RNG; restore it once, just before the first resumed head update.
        restored = False
        for number, r in enumerate(rows):
            n = len(r['gen_ids'])
            plen = len(r['prompt_ids'])
            seed = int(hashlib.sha256(f"nl/{original.SEED}/{r['id']}/{r['sample']}".encode()).hexdigest()[:16], 16)
            positions = np.sort(np.random.default_rng(seed).choice(n-1, min(a.positions, n-1), replace=False))
            x, routes = stream.extract(r['prompt_ids']+r['gen_ids'], plen+positions, f'train/{number}')
            y, v = original.targets(routes[plen:], positions, stream.E)
            memory.append((x, y, v))
            loss = None
            if number >= completed:
                if not restored:
                    restore_rng()
                    restored = True
                loss = original.update(models, opts, x, y, v, device)
                assert adam_steps(opts) == number+1
                if (number+1) % 8 == 0 or number+1 == len(rows):
                    save(statepath, number+1)
            print('train', number+1, '/', len(rows), loss, flush=True)
        if not (a.out/'native/checkpoint.pt').exists():
            assert adam_steps(opts) == len(rows), 'Native checkpoint must precede replay'
            (a.out/'native').mkdir(exist_ok=True)
            save(a.out/'native/checkpoint.pt', len(rows))
        if not restored:
            restore_rng()
        for step in range(max(completed, len(rows)), a.target_updates):
            loss = original.update(models, opts, *memory[order[step]], device)
            assert adam_steps(opts) == step+1
            if (step+1) % 8 == 0 or step+1 == a.target_updates:
                save(statepath, step+1)
            if (step+1) % 20 == 0:
                print('replay', step+1, '/', a.target_updates, loss, flush=True)
        del memory
    assert adam_steps(opts) == a.target_updates
    (a.out/'equal').mkdir(exist_ok=True)
    if not (a.out/'equal/checkpoint.pt').exists():
        save(a.out/'equal/checkpoint.pt', a.target_updates)

    def evaluate_steps(phase):
        # All groups use the immutable archived TEST targets at the frozen seeded positions.
        dest = a.out/phase/'step'
        dest.mkdir(exist_ok=True)
        for r in tests:
            path = dest/f"{r['id']}_s{r['sample']}.npz"
            if path.exists():
                continue
            n = len(r['gen_ids'])
            plen = len(r['prompt_ids'])
            seed = int(hashlib.sha256(f"20261105/{r['id']}/{r['sample']}".encode()).hexdigest()[:16], 16)
            t = np.sort(np.random.default_rng(seed).choice(n-1, min(16, n-1), replace=False))
            x, _ = stream.extract(r['prompt_ids']+r['gen_ids'], plen+t, f'{phase}/step/{path.name}')
            index = t[:, None]+np.array(original.NS)
            valid = index < n
            with np.load(a.test_inputs.parent/'test-targets'/path.name) as z:
                np.testing.assert_array_equal(z['token_id'], r['gen_ids'])
                routes = z['topk_idx']
            target = routes[np.minimum(index, n-1)]
            preds = original.predict(models, x, device)
            tmp = path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f, t=t, valid=valid, target=target, current=routes[t], **preds)
            tmp.replace(path)
            print(phase, 'step', path.name, flush=True)
    for phase in ('native', 'equal'):
        stage = a.out/phase
        if (stage/'done.json').exists():
            continue
        ck = torch.load(stage/'checkpoint.pt', map_location='cpu', weights_only=False)
        for arch in original.ARCHES:
            models[arch].load_state_dict(ck['models'][arch])
        original.atomic(stage/'trained.json', dict(updates=ck['completed'], sequences=len(rows),
                                                   passes=ck['completed']/len(rows), hidden_states_saved=False))
        del ck
        original.evaluate_forks(stream, models, a, phase, a.out, device)
        evaluate_steps(phase)
        original.atomic(stage/'done.json', dict(complete=True, updated=time.time()))
    original.atomic(a.out/'done.json', dict(complete=True, model=a.model, updates=a.target_updates,
                                            train_sequences=len(rows), test_sequences=len(tests)))


if __name__ == '__main__':
    main()
