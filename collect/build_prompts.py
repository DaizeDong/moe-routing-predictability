#!/usr/bin/env python3
"""Build the prompt pool from public datasets and draw the fork prompt sample.

Two steps, both CPU only:

  python build_prompts.py pool   [--out data/inputs]
      Downloads public Hugging Face datasets and the FLORES-200 release, keeps
      the same domain mix, length rules and seed (20261104) as the original
      study, and writes data/inputs/inputs.jsonl plus summary.json.

  python build_prompts.py select [--inputs data/inputs/inputs.jsonl]
                                 [--eligible IDS.json] [--out data/fork/prompt_ids.json]
                                 [--count 1000] [--seed 20261105]
      Draws a domain and language stratified sample with proportional quotas.

Dataset revisions are not pinned by the sources, so a fresh pool can differ
from the original one. For exact reproduction use the published
inputs.jsonl and prompt_ids.json instead of rebuilding them.
"""
import argparse
import collections
import hashlib
import json
import random
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

SEED = 20261104
TOKENIZER = 'Qwen/Qwen3-30B-A3B-Base'
FLORES_URL = 'https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'


# from 代码/build_inputs.py main
def build_pool(out, tokenizer=TOKENIZER):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    rng = random.Random(SEED)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(tokenizer)
    rows, seen, counters = [], set(), collections.Counter()

    def add(text, domain, lang, task, fmt, source, group=None, **extra):
        text = text.strip()
        ids = tok(text, add_special_tokens=False)['input_ids']
        if len(ids) < 32:
            return False
        if len(ids) > 8000:
            text = tok.decode(ids[:8000], skip_special_tokens=False)
            ids = tok(text, add_special_tokens=False)['input_ids'][:8000]
            text = tok.decode(ids, skip_special_tokens=False)
        h = hashlib.sha256(text.encode()).hexdigest()
        if h in seen:
            return False
        seen.add(h)
        n = len(ids)
        bucket = '32-128' if n < 128 else '128-512' if n < 512 else '512-2k' if n < 2048 else '2k-8k'
        row = dict(id=f'input-{len(rows):05d}', text=text, domain=domain, lang=lang, task=task, format=fmt,
                   length_bucket=bucket, source=source, parallel_group=group, is_control=False,
                   control_type=None, qwen_tokens=n)
        row.update(extra)
        rows.append(row)
        counters[domain] += 1
        return True

    def dataset(name, config=None, split='train'):
        print('loading', name, flush=True)
        return load_dataset(name, config, split=split)

    # The dataset-server parquet viewer avoids retired executable dataset scripts.
    def viewer(name, config, split='train', count=200):
        for offset in range(0, count, 100):
            query = urllib.parse.urlencode(dict(dataset=name, config=config, split=split, offset=offset,
                                                length=min(100, count - offset)))
            with urllib.request.urlopen('https://datasets-server.huggingface.co/rows?' + query, timeout=120) as response:
                page = json.load(response)
            for item in page['rows']:
                yield item['row_idx'], item['row']

    gsm = dataset('openai/gsm8k', 'main', 'train')
    for i in rng.sample(range(len(gsm)), min(400, len(gsm))):
        r = gsm[i]
        add(r['question'] + '\n' + r['answer'], 'math', 'en', 'reasoning', 'qa', f'openai/gsm8k:train:{i}')
        if counters['math'] >= 300:
            break
    mb = dataset('google-research-datasets/mbpp', 'full', 'train')
    for i in rng.sample(range(len(mb)), len(mb)):
        r = mb[i]
        add(r['text'] + '\n' + r['code'], 'code', 'en', 'code', 'python', f'google-research-datasets/mbpp:train:{i}')
        if counters['code'] >= 120:
            break
    for language in ('java', 'javascript', 'go', 'python'):
        for i, r in viewer('code-search-net/code_search_net', language, count=150):
            if sum(x['format'] == language for x in rows) >= 75:
                break
            add(r['whole_func_string'], 'code', 'en', 'code', language, f'code-search-net/code_search_net:{language}:train:{i}')
    wt = dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', 'train')
    texts = [(i, r['text'].strip()) for i, r in enumerate(wt)
             if len(r['text'].strip()) > 500 and not r['text'].strip().startswith('=')]
    rng.shuffle(texts)
    for j, (i, t) in enumerate(texts[:1000]):
        target = [110, 400, 1400, 3500][j % 4]
        parts, pos = [], j
        while len(tok('\n'.join(parts), add_special_tokens=False)['input_ids']) < target and pos < len(texts):
            parts.append(texts[pos][1])
            pos += 1
        add('\n'.join(parts), 'reference', 'en', 'long_document', 'document',
            f'Salesforce/wikitext:train:paragraphs:{",".join(str(x[0]) for x in texts[j:pos])}')
        if counters['reference'] >= 300:
            break
    uc = dataset('HuggingFaceH4/ultrachat_200k', None, 'test_sft')
    for i in rng.sample(range(len(uc)), min(len(uc), 700)):
        r = uc[i]
        text = '\n'.join(m['role'] + ': ' + m['content'] for m in r['messages'][:4])
        add(text, 'conversation', 'en', 'dialogue', 'conversation', f'HuggingFaceH4/ultrachat_200k:test_sft:{i}')
        if counters['conversation'] >= 300:
            break
    zh = dataset('shibing624/alpaca-zh')
    for i in rng.sample(range(len(zh)), min(len(zh), 1000)):
        r = zh[i]
        add('\n'.join(str(r.get(k, '')) for k in ('instruction', 'input', 'output')), 'instruction', 'zh',
            'instruction', 'instruction', f'shibing624/alpaca-zh:train:{i}')
        if counters['instruction'] >= 300:
            break
    # Public-domain and published corpora, preserving dataset row references.
    for name, config, domain, field, task, fmt in [
            ('ccdv/arxiv-summarization', 'document', 'science', 'article', 'long_document', 'paper'),
            ('abisee/cnn_dailymail', '3.0.0', 'news', 'article', 'summarization', 'article'),
            ('coastalcph/lex_glue', 'ecthr_a', 'legal', 'text', 'long_document', 'legal_document'),
            ('qiaojin/PubMedQA', 'pqa_labeled', 'medical', 'long_answer', 'qa', 'medical_text')]:
        for i, r in viewer(name, config, count=250):
            value = r[field]
            text = '\n'.join(value) if isinstance(value, list) else str(value)
            if domain == 'medical':
                text = r['question'] + '\n' + text
            add(text, domain, 'en', task, fmt, f'{name}:{config}:train:{i}')
            if counters[domain] >= 150:
                break
    # Structured formats and tool calls are deterministic transformations of source records.
    for j, src in enumerate([r for r in rows if r['domain'] == 'math'][:200]):
        payload = {'record_id': src['id'], 'question': src['text']}
        kind = j % 4
        if kind == 0:
            text = json.dumps(payload, ensure_ascii=False)
            task, fmt = 'structured_data', 'json'
        elif kind == 1:
            text = 'record_id\tquestion\n' + src['id'] + '\t' + json.dumps(src['text'])
            task, fmt = 'structured_data', 'table'
        elif kind == 2:
            text = 'INFO source=dataset record_id=' + src['id'] + ' message=' + json.dumps(src['text'])
            task, fmt = 'structured_data', 'log'
        else:
            text = json.dumps({'name': 'solve_math', 'arguments': payload}, ensure_ascii=False)
            task, fmt = 'agent_tool_call', 'json_function_call'
        add(text, 'structured', 'en', task, fmt, 'derived:' + src['source'])
    # A single parallel sentence per group, all 13 languages at least 32 Qwen tokens.
    archive = out / 'flores200_dataset.tar.gz'
    if not archive.exists():
        urllib.request.urlretrieve(FLORES_URL, archive)
    langs = {'eng_Latn': 'en', 'zho_Hans': 'zh', 'spa_Latn': 'es', 'fra_Latn': 'fr', 'deu_Latn': 'de',
             'rus_Cyrl': 'ru', 'arb_Arab': 'ar', 'hin_Deva': 'hi', 'jpn_Jpan': 'ja', 'kor_Hang': 'ko',
             'por_Latn': 'pt', 'swh_Latn': 'sw', 'ind_Latn': 'id'}
    with tarfile.open(archive) as tf:
        corp = {}
        for l in langs:
            member = next(m for m in tf.getmembers() if m.name.endswith('/devtest/' + l + '.devtest'))
            corp[l] = tf.extractfile(member).read().decode().splitlines()
        valid = [i for i in range(len(corp['eng_Latn']))
                 if all(len(tok(corp[l][i], add_special_tokens=False)['input_ids']) >= 32 for l in langs)]
        if len(valid) < 50:
            raise RuntimeError('FLORES has fewer than 50 suitable aligned sentences')
        for i in valid[:50]:
            for l, lang in langs.items():
                add(corp[l][i], 'parallel', lang, 'translation', 'parallel_text', f'FLORES-200:devtest:{i}', f'flores-{i:04}')
    # Historical fiction: aligned contiguous excerpts with exact book row and character offsets.
    for i, r in viewer('emozilla/pg19', 'default', 'validation', count=5):
        text = r['text']
        for start in range(0, min(len(text), 900000), 5000):
            add(text[start:start + 5000], 'fiction', 'en', 'long_document', 'novel',
                f'emozilla/pg19:validation:{i}:chars:{start}-{start + 5000}')
            if counters['fiction'] >= 150:
                break
        if counters['fiction'] >= 150:
            break
    # Controls are defined in each model vocabulary from a seed, with shuffled controls paired to source text.
    originals = list(rows)
    rng.shuffle(originals)
    for kind in ('random', 'repeat', 'shuffle'):
        for j in range(100):
            src = originals[j]
            n = [96, 300, 900, 2500][j % 4]
            text = src['text'] if kind == 'shuffle' else ''
            bucket = src['length_bucket'] if kind == 'shuffle' else (
                '32-128' if n < 128 else '128-512' if n < 512 else '512-2k' if n < 2048 else '2k-8k')
            rows.append(dict(id=f'control-{kind}-{j:03}', text=text, domain='control',
                             lang=src['lang'] if kind == 'shuffle' else 'none', task='control', format='token_ids',
                             length_bucket=bucket, source=src['id'] if kind == 'shuffle' else 'synthetic:seed',
                             parallel_group=None, is_control=True, control_type=kind, control_seed=SEED + j,
                             control_length=n, paired_id=src['id'] if kind == 'shuffle' else None))
    rng.shuffle(rows)
    with (out / 'inputs.jsonl').open('w', encoding='utf-8', newline='\n') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    summary = {'inputs_sha256': hashlib.sha256((out / 'inputs.jsonl').read_bytes()).hexdigest(), 'seed': SEED,
               'count': len(rows), 'parallel_corpus': 'FLORES-200 public release; no substitution',
               'counts': {k: dict(collections.Counter(str(r.get(k)) for r in rows))
                          for k in ('domain', 'lang', 'task', 'format', 'length_bucket', 'control_type')},
               'source_versions': 'Unpinned dataset revisions; retain inputs.jsonl for exact reproduction.'}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


# from 代码/fork_select.py
def select(inputs, allowed, output, count=1000, seed=20261105):
    """Proportional (domain, lang) stratified sample of `count` IDs from `allowed`."""
    groups = collections.defaultdict(list)
    for line in Path(inputs).open(encoding='utf-8'):
        row = json.loads(line)
        if row['id'] in allowed:
            groups[(row['domain'], row['lang'])].append(row['id'])
    total = sum(map(len, groups.values()))
    count = min(count, total)
    quotas = {key: count * len(ids) // total for key, ids in groups.items()}
    order = sorted(groups, key=lambda key: (-(count * len(groups[key]) % total), key))
    for key in order[:count - sum(quotas.values())]:
        quotas[key] += 1
    rng = random.Random(seed)
    selected = []
    for key in sorted(groups):
        selected.extend(rng.sample(sorted(groups[key]), quotas[key]))
    rng.shuffle(selected)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'seed': seed, 'count': len(selected), 'strata': {str(k): quotas[k] for k in sorted(quotas)}},
                     ensure_ascii=False))
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='step', required=True)
    pool = sub.add_parser('pool', help='build inputs.jsonl from public datasets')
    pool.add_argument('--out', default='data/inputs')
    pool.add_argument('--tokenizer', default=TOKENIZER, help='tokenizer used for the length rules')
    sel = sub.add_parser('select', help='draw the stratified fork prompt sample')
    sel.add_argument('--inputs', default='data/inputs/inputs.jsonl')
    sel.add_argument('--eligible', help='JSON list of candidate IDs; default: every non-control row')
    sel.add_argument('--out', default='data/fork/prompt_ids.json')
    sel.add_argument('--count', type=int, default=1000)
    sel.add_argument('--seed', type=int, default=20261105)
    a = p.parse_args()
    if a.step == 'pool':
        build_pool(a.out, a.tokenizer)
        return
    if a.eligible:
        allowed = set(json.loads(Path(a.eligible).read_text(encoding='utf-8')))
    else:
        allowed = {r['id'] for r in map(json.loads, Path(a.inputs).open(encoding='utf-8')) if not r['is_control']}
    select(a.inputs, allowed, a.out, a.count, a.seed)


if __name__ == '__main__':
    main()
