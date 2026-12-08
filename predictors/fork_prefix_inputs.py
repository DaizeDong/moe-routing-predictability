#!/usr/bin/env python3
"""Build the fork-prefix replay list from the experiment-10 fork capture (CPU).

One JSON line per prompt: {id, prompt_ids, trunk_ids, forks}, where forks are
the fork points t (tokens of trunk already generated) that have archived
branches. Written to <root>/step/fork11/<model>-inputs.jsonl and consumed by
replay_fork_prefixes.py and every head's fork evaluation.

The research tree built this file ad hoc; this builder reads the same fields
from the fork manifest (shards -> capture -> files with id, file and
branch_lengths keyed by fork point) and the per-prompt capture NPZ files
(prompt_ids, trunk_ids).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import DEFAULT_ROOT, FORK_DIRS, MODELS, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    a = p.parse_args()
    base = a.root/'fork'/FORK_DIRS[a.model]
    manifest = json.loads((base/'manifest.json').read_text())
    rows = []
    for shard in manifest['shards']:
        for entry in shard['capture']['files']:
            with np.load(base/shard['shard']/entry['file']) as z:
                rows.append(dict(id=entry['id'], prompt_ids=z['prompt_ids'].astype(int).tolist(),
                                 trunk_ids=z['trunk_ids'].astype(int).tolist(),
                                 forks=sorted(int(t) for t in entry['branch_lengths'])))
    write_jsonl(a.root/'step/fork11'/f'{a.model}-inputs.jsonl', rows)
    print(a.model, len(rows), 'prompts', flush=True)


if __name__ == '__main__':
    main()
