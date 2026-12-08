#!/usr/bin/env python3
"""Sample one trunk per prompt and eight branches at each fork with vLLM.

  python fork_generate.py --model Qwen3-30B-A3B-Instruct-2507 \
      [--inputs data/inputs/inputs.jsonl] [--ids data/fork/prompt_ids.json] \
      [--out data/fork/<model>/shard-00.gen.jsonl] [--shard 0/1] [--tp 1]

--model is a key of models.yaml (repo and pinned revision come from the table),
a Hugging Face repo id, or a local snapshot directory.

Each prompt is the user turn rendered with the model's chat template. The trunk
is sampled with temperature 0.8 and top-p 0.95 for up to 256 tokens. At
t in {16, 64, 256} eight branches of up to 64 tokens start after exactly t trunk
tokens (the first branch token is t+1). EOS ends sampling. A fork is skipped
when the trunk is shorter than t, or has exactly t tokens and ended with EOS.

Output: one JSON line per prompt with id, prompt_ids, trunk_ids, trunk_finish,
branches {t: [{token_ids, finish}] * 8} and skipped [t, ...].

Seeds: by default every prompt gets a stable seed sha256("<seed>|<id>")[:8]
(hex), and the branches at fork t use (seed + t) mod 2**32. Results then do not
depend on sharding or batching, and an interrupted run resumes where it stopped.
--engine-seed instead seeds only the engine once, as in the first pass of the
original collection (draws then depend on the batch composition).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from models import resolve

FORKS = (16, 64, 256)
BRANCHES = 8
TRUNK_TOKENS = 256
BRANCH_TOKENS = 64
TEMPERATURE = 0.8
TOP_P = 0.95


# from 代码/gen_vllm.py _is_instella (reads the config instead of a local file)
def is_instella(model, revision=None):
    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=True)
        return 'InstellaMoEForCausalLM' in (config.architectures or [])
    except Exception:
        return False


def encode_prompt(tok, text):
    """Chat-template token IDs for a single user turn (Transformers 4 and 5 return types)."""
    result = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=True, add_generation_prompt=True)
    if isinstance(result, dict) or hasattr(result, 'input_ids'):
        result = result['input_ids']
    return list(result)


def stable_seed(seed, ident):
    return int(hashlib.sha256(f'{seed}|{ident}'.encode()).hexdigest()[:8], 16)


def skipped(seq, finish, t):
    return len(seq) < t or (len(seq) == t and finish == 'stop')


def load_done(out):
    """Keep the complete prefix of an existing output file and rewrite it atomically."""
    saved = []
    for line in out.read_text(encoding='utf-8').splitlines():
        try:
            entry = json.loads(line)
            assert all(len(bs) == BRANCHES for bs in entry['branches'].values())
            assert set(map(int, entry['branches'])) | set(entry['skipped']) == set(FORKS)
            saved.append(entry)
        except (ValueError, KeyError, AssertionError):
            break
    temp = out.with_suffix(out.suffix + '.tmp')
    temp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in saved), encoding='utf-8')
    os.replace(temp, out)
    return {r['id'] for r in saved}


# from 代码/fork_generate.py main (the --resume path, now the default)
def generate_stable(llm, SamplingParams, rows, prompts, out, seed, batch_size):
    with out.open('a', encoding='utf-8') as f:
        for start in range(0, len(rows), batch_size):
            batch, prefixes = rows[start:start + batch_size], prompts[start:start + batch_size]
            seeds = [stable_seed(seed, row['id']) for row in batch]
            trunks = llm.generate([{'prompt_token_ids': prefix} for prefix in prefixes],
                                  [SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=TRUNK_TOKENS, seed=s)
                                   for s in seeds])
            entries, requests, params, mapping = [], [], [], []
            for row, prompt, s, output in zip(batch, prefixes, seeds, trunks):
                trunk = output.outputs[0]
                seq = list(trunk.token_ids)
                entry = dict(id=row['id'], prompt_ids=prompt, trunk_ids=seq, trunk_finish=trunk.finish_reason,
                             branches={}, skipped=[], seed=s, batch=batch_size)
                entries.append(entry)
                for t in FORKS:
                    if skipped(seq, trunk.finish_reason, t):
                        entry['skipped'].append(t)
                    else:
                        requests.append({'prompt_token_ids': prompt + seq[:t]})
                        params.append(SamplingParams(n=BRANCHES, temperature=TEMPERATURE, top_p=TOP_P,
                                                     max_tokens=BRANCH_TOKENS, seed=(s + t) % 2**32))
                        mapping.append((entry, t))
            outputs = llm.generate(requests, params) if requests else []
            for (entry, t), output in zip(mapping, outputs):
                entry['branches'][str(t)] = [dict(token_ids=list(o.token_ids), finish=o.finish_reason)
                                             for o in output.outputs]
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
                print(json.dumps({'generated': entry['id'], 'forks': list(entry['branches'])}), flush=True)


# from 代码/fork_generate.py main (the default path of the first collection pass)
def generate_engine_seed(llm, SamplingParams, rows, prompts, out):
    sp = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=TRUNK_TOKENS)
    trunks = llm.generate([{'prompt_token_ids': x} for x in prompts], sp)
    result, requests, mapping = [], [], []
    for row, prompt, trunk in zip(rows, prompts, trunks):
        seq = list(trunk.outputs[0].token_ids)
        entry = {'id': row['id'], 'prompt_ids': prompt, 'trunk_ids': seq,
                 'trunk_finish': trunk.outputs[0].finish_reason, 'branches': {}, 'skipped': []}
        result.append(entry)
        for t in FORKS:
            if skipped(seq, trunk.outputs[0].finish_reason, t):
                entry['skipped'].append(t)
            else:
                requests.append({'prompt_token_ids': prompt + seq[:t]})
                mapping.append((entry, t))
    branches = llm.generate(requests, SamplingParams(n=BRANCHES, temperature=TEMPERATURE, top_p=TOP_P,
                                                     max_tokens=BRANCH_TOKENS)) if requests else []
    for (entry, t), output in zip(mapping, branches):
        entry['branches'][str(t)] = [{'token_ids': list(o.token_ids), 'finish': o.finish_reason} for o in output.outputs]
    temp = out.with_suffix(out.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        for row in result:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(temp, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='models.yaml key, Hugging Face repo id, or local directory')
    p.add_argument('--revision', help='Hugging Face revision (default: the pinned one from models.yaml)')
    p.add_argument('--inputs', default='data/inputs/inputs.jsonl')
    p.add_argument('--ids', default='data/fork/prompt_ids.json')
    p.add_argument('--out', help='default: data/fork/<model>/shard-<i>.gen.jsonl')
    p.add_argument('--shard', default='0/1', help='i/n: keep prompts whose rank (see --shard-mode) is i mod n')
    p.add_argument('--shard-mode', choices=('hash', 'ordinal'), default='hash')
    p.add_argument('--tp', type=int, default=1, help='vLLM tensor parallel size')
    p.add_argument('--gpu-util', type=float, default=0.88)
    p.add_argument('--limit', type=int, default=0, help='only the first N prompts of this shard (smoke test)')
    p.add_argument('--seed', type=int, default=20261105)
    p.add_argument('--batch', type=int, default=8, help='prompts per generate call with stable seeds')
    p.add_argument('--engine-seed', action='store_true', help='seed the engine once instead of per prompt')
    p.add_argument('--eager', action='store_true', help='disable CUDA graphs')
    a = p.parse_args()
    model, revision, name = resolve(a.model, a.revision)
    i, n = map(int, a.shard.split('/'))
    out = Path(a.out or f'data/fork/{name}/shard-{i:02}.gen.jsonl')
    instella = is_instella(model, revision)
    eager = a.eager or instella or 'moonlight' in model.lower()
    # Keep the engine in this process so the model registration below is visible to it.
    if a.tp == 1 or instella:
        os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    if instella:
        os.environ['VLLM_MLA_DISABLE'] = '1'
    from transformers import AutoTokenizer
    from vllm import LLM, ModelRegistry, SamplingParams
    ModelRegistry.register_model('InstellaMoEForCausalLM', 'instella_vllm:InstellaMoEForCausalLM')

    chosen = set(json.loads(Path(a.ids).read_text(encoding='utf-8')))
    rows = [json.loads(line) for line in Path(a.inputs).open(encoding='utf-8')]
    rows = sorted((r for r in rows if r['id'] in chosen), key=lambda r: r['id'])
    rank = (lambda index, r: index) if a.shard_mode == 'ordinal' else \
        (lambda index, r: int(hashlib.sha256(r['id'].encode()).hexdigest(), 16))
    rows = [r for index, r in enumerate(rows) if rank(index, r) % n == i]
    if a.limit:
        rows = rows[:a.limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.engine_seed and out.exists():
        done = load_done(out)
        rows = [r for r in rows if r['id'] not in done]
    if not rows:
        return
    tok = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=True)
    prompts = [encode_prompt(tok, r['text']) for r in rows]
    llm = LLM(model, revision=revision, tokenizer_revision=revision, tensor_parallel_size=a.tp, dtype='bfloat16',
              trust_remote_code=True, seed=a.seed,
              max_model_len=max(map(len, prompts)) + TRUNK_TOKENS + BRANCH_TOKENS + 8,
              gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False, max_num_seqs=16,
              max_num_batched_tokens=4096, enforce_eager=eager)
    if a.engine_seed:
        generate_engine_seed(llm, SamplingParams, rows, prompts, out)
    else:
        generate_stable(llm, SamplingParams, rows, prompts, out, a.seed, a.batch)


if __name__ == '__main__':
    main()
