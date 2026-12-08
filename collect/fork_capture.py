#!/usr/bin/env python3
"""Teacher-force fork_generate.py output and save branch routes and fork states.

  python fork_capture.py --model Qwen3-30B-A3B-Instruct-2507 \
      --data data/fork/<model>/shard-00.gen.jsonl [--out data/fork/<model>/shard-00] [--validate]

For every fork t and branch b the model reads prompt_ids + trunk_ids[:t] +
branch tokens in one Hugging Face forward pass (no KV cache). Forward hooks on
each MoE router recompute the router exactly as the model does and record:

  b<t>_<b>_tokens   [n]           int32    branch token IDs
  b<t>_<b>_topk     [n, L, k]     uint8    selected experts per branch token and MoE layer
  b<t>_<b>_indices  [n, L, k+4]   uint8    the k+4 best candidates by router score
  b<t>_<b>_scores   [n, L, k+4]   float16  their router scores, descending
  fork_<t>_hidden   [L, d]        float16  router input at the fork state (t-th trunk token)
  fork_<t>_logits   [L, E]        float32  raw router logits at the fork state
  fork_<t>_residual [L, d]        float16  pre-FFN residual stream at the fork state
  prompt_ids, trunk_ids                    int32

Branch route index 0 is the first token after the fork. Scores are the router
selection scores: softmax for softmax routers (Qwen3, OLMoE, DeepSeek-V2), group
masked sigmoid plus correction bias for DeepSeek-V3-style routers (Moonlight,
Instella, Ling, Kimi-Linear), sigmoid plus bias for Inkling, and the softmax of
the affine router logits for gpt-oss.

Dispatch consistency check: the recomputed top-k is compared with what the
model actually used, taken from the router output (selected expert IDs, or raw
logits) and, when the experts module receives the selected IDs, from the expert
dispatch call. Softmax routers that return raw logits also have their logits
compared bit for bit, and DeepSeek-V3-style routers their routing weights.
Counts go to manifest.json; --validate stops at the first mismatch.

The run is resumable: finished prompts are verified and skipped, and each
prompt keeps a .partial.npz checkpoint after every branch.
"""
import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from integrity import BRANCHES, MAX_BRANCH_TOKENS, atomic_json, check_capture
from models import resolve

# DeepSeek-V2's gate computes its logits in float32; Qwen3 and OLMoE use the weight dtype.
FP32_SOFTMAX = {'deepseek_v2'}
# Sigmoid routers whose native group mask fills with -inf instead of 0 (from 代码/e14_hooks.py).
MASK_NEG_INF = {'bailing_moe', 'bailing_moe_v2', 'kimi_linear', 'glm4_moe'}


def config_value(config, *names, default=None):
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


# from 代码/capture.py find_moe_layers, extended with the router locations of 代码/e14_hooks.py
def find_moe_layers(model):
    """Return [(layer index, block, moe module, router module)] for every MoE layer."""
    experts = config_value(model.config, 'num_experts', 'n_routed_experts', 'num_local_experts')
    found = []
    for i, block in enumerate(model.model.layers):
        moe = getattr(block, 'block_sparse_moe', None) or getattr(block, 'mlp', None)
        gate = getattr(moe, 'gate', None)
        if gate is None or getattr(gate, 'weight', None) is None:
            gate = getattr(moe, 'router', None)
        weight = getattr(gate, 'weight', None)
        if weight is None or weight.ndim != 2:
            continue
        # The source matched routers by expert count; dense MLPs have no gate or router.
        expected = (experts,) if experts else (64, 128, 256)
        if weight.shape[0] not in expected:
            continue
        found.append((i, block, moe, gate))
    if not found:
        raise NotImplementedError(f'no MoE router found for model_type {model.config.model_type}')
    return found


def tensors_in(value):
    if torch.is_tensor(value):
        return [value]
    if isinstance(value, (tuple, list)):
        return [t for v in value for t in tensors_in(v)]
    if isinstance(value, dict):
        return [t for v in value.values() for t in tensors_in(v)]
    return []


def integer_ids(values, k):
    """First integer tensor whose last dimension is k (selected expert IDs), else None."""
    for t in values:
        if not t.is_floating_point() and t.ndim >= 1 and t.shape[-1] == k:
            return t.reshape(-1, k)
    return None


# from 代码/fork_capture.py Recorder, generalized to the router kinds of 代码/e14_hooks.py
class Recorder:
    def __init__(self, model):
        config = model.config
        self.model_type = config.model_type
        self.layers = find_moe_layers(model)
        self.k = config_value(config, 'num_experts_per_tok', 'num_experts_per_token', 'moe_topk')
        self.e = self.layers[0][3].weight.shape[0]
        gate = self.layers[0][3]
        self.kind = 'gpt_oss' if self.model_type == 'gpt_oss' else 'sigmoid' if (
            self.bias_of(gate) is not None
            or config_value(config, 'scoring_func', 'score_function', 'moe_router_activation_func') == 'sigmoid'
        ) else 'softmax'
        self.config = config
        self.handles, self.patched = [], []
        self.visits = None
        for _, block, moe, gate in self.layers:
            self.handles.append(gate.register_forward_hook(self.gate_hook))
            norm = getattr(block, 'post_attention_layernorm', None)
            if norm is not None:
                self.handles.append(norm.register_forward_pre_hook(self.norm_hook))
            experts = getattr(moe, 'experts', None)
            if isinstance(experts, torch.nn.ModuleList):
                # Remote-code MoE blocks dispatch through a method that receives the selected IDs.
                for name in ('moe_infer', 'moe'):
                    if callable(getattr(moe, name, None)):
                        self.patch(moe, name)
                        break
            elif isinstance(experts, torch.nn.Module):
                self.handles.append(experts.register_forward_pre_hook(self.dispatch_hook, with_kwargs=True))
        # A prompt may terminate before the first fork. In particular, the
        # first row of a shard must not depend on a previous branch reset.
        self.reset(0, 0)

    @staticmethod
    def bias_of(gate):
        for name in ('e_score_correction_bias', 'expert_bias'):
            if getattr(gate, name, None) is not None:
                return getattr(gate, name)
        return None

    def patch(self, module, name):
        original = getattr(module, name)

        def dispatch(*args, **kwargs):
            self.observe_dispatch(tensors_in(args) + tensors_in(kwargs))
            return original(*args, **kwargs)
        setattr(module, name, dispatch)
        self.patched.append((module, name))

    def reset(self, pos, branch_start):
        self.pos, self.branch_start = pos, branch_start
        self.calls, self.residual = [], None
        self.mismatches = self.checked = self.logits_mismatches = self.weight_mismatches = 0
        self.unobserved = 0

    def rows(self, x):
        """The fork position followed by every branch position."""
        return torch.cat((x[self.pos:self.pos + 1], x[self.branch_start:]), dim=0)

    def norm_hook(self, module, args):
        x = args[0].reshape(-1, args[0].shape[-1])
        self.residual = x[self.pos].half().cpu()

    def group_mask(self, gate, scores):
        groups = config_value(gate, 'n_group', 'num_expert_group') or \
            config_value(self.config, 'n_group', 'num_expert_group', default=1)
        if groups <= 1:
            return scores
        top_groups = config_value(gate, 'topk_group') or config_value(self.config, 'topk_group', default=groups)
        grouped = scores.view(-1, groups, self.e // groups)
        group_scores = grouped.topk(2, dim=-1).values.sum(-1)
        group_ids = group_scores.topk(top_groups, dim=-1, sorted=False).indices
        mask = torch.zeros_like(group_scores).scatter_(1, group_ids, 1).bool()
        fill = float('-inf') if self.model_type in MASK_NEG_INF else 0.
        return scores.masked_fill(~mask.unsqueeze(-1).expand_as(grouped).reshape(-1, self.e), fill)

    def gate_hook(self, gate, args, output):
        x = args[0].reshape(-1, args[0].shape[-1])
        outputs = tensors_in(output)
        observed = integer_ids(outputs, self.k)
        observed_rows = None
        if self.kind == 'gpt_oss':
            native = F.linear(x, gate.weight, gate.bias)
            logits = self.rows(native).float()
            scores = logits.softmax(-1)
            top = self.rows(native).topk(self.k, dim=-1).indices
        elif self.kind == 'sigmoid':
            logits = self.rows(F.linear(x.float(), gate.weight.float()))
            bias = self.bias_of(gate)
            scores = logits.sigmoid() + (bias.float() if bias is not None else 0.)
            scores = self.group_mask(gate, scores)
            top = scores.topk(self.k, dim=-1, sorted=False).indices
            weights = next((t for t in outputs if t.is_floating_point() and t.shape[-1] == self.k), None)
            if observed is not None and weights is not None and hasattr(gate, 'routed_scaling_factor'):
                chosen = self.rows(observed)
                expected = logits.sigmoid().gather(1, chosen)
                if getattr(gate, 'norm_topk_prob', False):
                    expected = expected / (expected.sum(-1, keepdim=True) + 1e-20)
                expected = expected * gate.routed_scaling_factor
                actual = self.rows(weights.reshape(-1, self.k)).float()
                self.weight_mismatches += int((~torch.isclose(expected, actual, rtol=1e-5, atol=1e-6)).any(-1).sum().item())
        else:
            native = F.linear(x.float(), gate.weight.float()) if self.model_type in FP32_SOFTMAX else F.linear(x, gate.weight)
            logits = self.rows(native).float()
            scores = logits.softmax(-1)
            top = scores.topk(self.k, dim=-1).indices
            raw = next((t for t in outputs if t.is_floating_point() and t.shape[-1] == self.e), None)
            if raw is not None:
                raw = self.rows(raw.reshape(-1, self.e).float())
                self.logits_mismatches += int((logits != raw).any(-1).sum().item())
                if observed is None:
                    # Routers that return only logits: the model selects top-k of their softmax.
                    observed = raw.softmax(-1).topk(self.k, dim=-1).indices
                    observed_rows = observed
        if observed is not None and observed_rows is None:
            observed_rows = self.rows(observed)
        best = scores.topk(self.k + 4, dim=-1)
        self.calls.append(dict(
            top=top, observed=observed_rows, dispatch=None, rows=x.shape[0],
            record=(self.rows(x)[0].half().cpu(), logits[0].cpu(), top[1:].to(torch.uint8).cpu(),
                    best.indices[1:].to(torch.uint8).cpu(), best.values[1:].half().cpu(), self.residual)))
        self.residual = None

    def dispatch_hook(self, module, args, kwargs):
        self.observe_dispatch(tensors_in(args) + tensors_in(kwargs))

    def observe_dispatch(self, values):
        ids = integer_ids(values, self.k)
        if ids is not None and self.calls and self.calls[-1]['dispatch'] is None and ids.shape[0] == self.calls[-1]['rows']:
            self.calls[-1]['dispatch'] = self.rows(ids)

    def finish(self):
        """Check every recorded layer against the model's own selection; return per-layer records."""
        if self.visits is None:
            self.visits = len(self.calls)
        assert len(self.calls) == self.visits, (len(self.calls), self.visits)
        for call in self.calls:
            top = call['top']
            self.checked += top.shape[0]
            bad = torch.zeros(top.shape[0], dtype=torch.bool, device=top.device)
            for observed in (call['observed'], call['dispatch']):
                if observed is not None:
                    bad |= (top.sort(-1).values != observed.to(top.device).sort(-1).values).any(-1)
            self.mismatches += int(bad.sum().item())
            if call['observed'] is None and call['dispatch'] is None:
                self.unobserved += top.shape[0]
        return [call['record'] for call in self.calls]

    def close(self):
        for handle in self.handles:
            handle.remove()
        for module, name in self.patched:
            delattr(module, name)


# from 代码/fork_capture.py main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='models.yaml key, Hugging Face repo id, or local directory')
    p.add_argument('--revision', help='Hugging Face revision (default: the pinned one from models.yaml)')
    p.add_argument('--data', required=True, help='a .gen.jsonl file written by fork_generate.py')
    p.add_argument('--out', help='default: the --data path without .gen.jsonl')
    p.add_argument('--validate', action='store_true', help='stop on any router or dispatch mismatch')
    p.add_argument('--attn', help='attention implementation (default: eager for Moonlight, sdpa otherwise)')
    a = p.parse_args()
    model_id, revision, _ = resolve(a.model, a.revision)
    out = Path(a.out or str(a.data).removesuffix('.gen.jsonl'))
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(a.data).open(encoding='utf-8')]
    if not rows:
        return

    def entry(row):
        return {'id': row['id'], 'file': row['id'] + '.npz', 'skipped': row['skipped'],
                'branch_lengths': {t: [len(b['token_ids']) for b in bs] for t, bs in row['branches'].items()}}

    previous = json.loads((out / 'manifest.json').read_text(encoding='utf-8')) if (out / 'manifest.json').exists() else None
    completed = set()
    if previous:
        for row in rows:
            try:
                check_capture(out / (row['id'] + '.npz'), entry(row), len(previous['layers']), previous['experts'],
                              previous['top_k'], row)
                completed.add(row['id'])
            except (OSError, ValueError, KeyError, AssertionError, zipfile.BadZipFile, EOFError):
                pass
        if len(completed) == len(rows):
            previous['files'] = [entry(row) for row in rows]
            previous['prompt_count'] = len(rows)
            atomic_json(out / 'manifest.json', previous)
            print(json.dumps({'complete': len(rows), 'skipped_existing': len(completed)}), flush=True)
            return
    attn = a.attn or ('eager' if 'moonlight' in model_id.lower() else 'sdpa')
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=torch.bfloat16,
                                                 device_map='auto', trust_remote_code=True,
                                                 attn_implementation=attn).eval()
    rec = Recorder(model)
    dev = model.get_input_embeddings().weight.device
    # One short forward pass counts router calls per token (looped models visit some layers twice).
    rec.reset(0, 1)
    with torch.inference_mode():
        model(input_ids=torch.tensor([rows[0]['prompt_ids'][:4]], device=dev), use_cache=False)
    rec.finish()
    d = rec.layers[0][3].weight.shape[1]
    L, E, k = rec.visits, rec.e, rec.k
    layer_ids = [i for i, *_ in rec.layers] if L == len(rec.layers) else list(range(L))
    estimated = len(rows) * (3 * L * (4 * d + 4 * E) + 3 * BRANCHES * MAX_BRANCH_TOKENS * L * (k + 3 * (k + 4)))
    manifest = {'model': model_id, 'revision': revision, 'model_type': rec.model_type, 'router': rec.kind,
                'prompt_count': len(rows), 'estimated_bytes_upper_bound': estimated,
                'estimate_assumptions': 'all three forks and eight 64-token branches; uint8 indices, fp16 scores, '
                                        'fp16 hidden and residual, fp32 logits; excludes metadata',
                'layers': layer_ids, 'experts': E, 'top_k': k,
                'fork_step_convention': 'state at t-th generated trunk token; branch index 0 is t+1',
                'sampling': {'temperature': 0.8, 'top_p': 0.95, 'branches': BRANCHES,
                             'max_branch_tokens': MAX_BRANCH_TOKENS},
                'files': [], 'validation': {'checked': 0, 'mismatches': 0, 'logits_mismatches': 0,
                                            'weight_mismatches': 0, 'unobserved': 0,
                                            'logits_check': 'softmax router output versus recomputed linear; other '
                                                            'routers expose selected experts, not logits'}}
    if previous:
        manifest['validation'] = previous['validation']
    manifest['files'] = [entry(row) for row in rows if row['id'] in completed]
    atomic_json(out / 'manifest.json', manifest)
    for row in rows:
        if row['id'] in completed:
            print(json.dumps({'id': row['id'], 'skipped_existing': True}), flush=True)
            continue
        arrays = {'prompt_ids': np.asarray(row['prompt_ids'], dtype=np.int32),
                  'trunk_ids': np.asarray(row['trunk_ids'], dtype=np.int32)}
        checkpoint = out / (row['id'] + '.partial.npz')
        if checkpoint.exists():
            try:
                with np.load(checkpoint, allow_pickle=False) as z:
                    saved = {key: z[key] for key in z.files}
                assert all(np.isfinite(value).all() for value in saved.values())
                if np.array_equal(saved['prompt_ids'], arrays['prompt_ids']) and np.array_equal(saved['trunk_ids'], arrays['trunk_ids']):
                    arrays = saved
            except (OSError, ValueError, KeyError, AssertionError, zipfile.BadZipFile, EOFError):
                pass
        for tstr, branches in row['branches'].items():
            t = int(tstr)
            prefix = row['prompt_ids'] + row['trunk_ids'][:t]
            for b, branch in enumerate(branches):
                key = f'b{t}_{b}'
                n = len(branch['token_ids'])
                shapes = {'tokens': (n,), 'topk': (n, L, k), 'indices': (n, L, k + 4), 'scores': (n, L, k + 4)}
                if all(key + '_' + s in arrays and arrays[key + '_' + s].shape == shape for s, shape in shapes.items())                         and np.array_equal(arrays[key + '_tokens'], branch['token_ids'])                         and all(f'fork_{t}_{s}' in arrays for s in ('hidden', 'logits')):
                    continue
                ids = prefix + branch['token_ids']
                rec.reset(len(prefix) - 1, len(prefix))
                with torch.inference_mode():
                    model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
                records = rec.finish()
                for name in ('checked', 'mismatches', 'logits_mismatches', 'weight_mismatches', 'unobserved'):
                    manifest['validation'][name] = manifest['validation'].get(name, 0) + getattr(rec, name)
                if a.validate and (rec.mismatches or rec.logits_mismatches or rec.weight_mismatches or rec.unobserved):
                    raise RuntimeError(f'router mismatch: top-k {rec.mismatches}, logits {rec.logits_mismatches}, '
                                       f'weights {rec.weight_mismatches}, unobserved {rec.unobserved}, '
                                       f'checked {rec.checked}')
                if b == 0 or f'fork_{t}_hidden' not in arrays:
                    arrays[f'fork_{t}_hidden'] = torch.stack([r[0] for r in records]).numpy()
                    arrays[f'fork_{t}_logits'] = torch.stack([r[1] for r in records]).numpy()
                    if all(r[5] is not None for r in records):
                        arrays[f'fork_{t}_residual'] = torch.stack([r[5] for r in records]).numpy()
                arrays[key + '_tokens'] = np.asarray(branch['token_ids'], dtype=np.int32)
                for index, suffix in ((2, 'topk'), (3, 'indices'), (4, 'scores')):
                    arrays[key + '_' + suffix] = torch.stack([r[index] for r in records], dim=1).numpy()
                np.savez(str(checkpoint) + '.tmp.npz', **arrays)
                os.replace(str(checkpoint) + '.tmp.npz', checkpoint)
                print(json.dumps({'id': row['id'], 'fork': t, 'branch': b, 'checkpoint': True}), flush=True)
        name = row['id'] + '.npz'
        np.savez(out / (name + '.tmp.npz'), **arrays)
        os.replace(out / (name + '.tmp.npz'), out / name)
        with np.load(out / name, allow_pickle=False) as saved:
            for key, value in arrays.items():
                assert np.array_equal(saved[key], value)
        check_capture(out / name, entry(row), L, E, k, row)
        checkpoint.unlink(missing_ok=True)
        manifest['files'].append(entry(row))
        atomic_json(out / 'manifest.json', manifest)
        print(json.dumps({'id': row['id'], 'mismatches': manifest['validation']['mismatches']}), flush=True)
    rec.close()


if __name__ == '__main__':
    main()
