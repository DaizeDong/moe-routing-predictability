#!/usr/bin/env python3
"""Upload an export folder of trained routing heads to a Hugging Face model repo.

The export folder holds one subfolder per head (<model>/<head>-N<N>/ with
config.json and model.safetensors, written by moerp.predict.save_pretrained).
release/hf/MODEL_CARD.md is copied in as README.md unless the folder has one.

By default this is a dry run: it lists the heads and files and uploads nothing.
An upload needs --yes. The repo is created private; --public makes a new repo
public and is ignored for a repo that already exists (change visibility on the Hub).

    python release/hf/upload_hf.py export/                       # dry run
    python release/hf/upload_hf.py export/ --yes                 # private upload
    python release/hf/upload_hf.py export/ --repo DaizeDong/moe-routing-predictors --yes

Authentication uses the usual huggingface_hub login (huggingface-cli login or HF_TOKEN).
"""
import argparse
import json
import shutil
from pathlib import Path

CARD = Path(__file__).with_name('MODEL_CARD.md')


def heads(folder):
    for cfg in sorted(folder.rglob('config.json')):
        yield cfg.parent, json.loads(cfg.read_text(encoding='utf-8'))


def describe(folder):
    total, rows = 0, []
    for path in sorted(p for p in folder.rglob('*') if p.is_file()):
        total += path.stat().st_size
    for d, cfg in heads(folder):
        weights = d/'model.safetensors'
        ev = cfg.get('evaluation') or {}
        rows.append((d.relative_to(folder).as_posix(), cfg.get('head_type'), cfg.get('horizon'),
                     (cfg.get('source_model') or {}).get('repo'), (cfg.get('source_model') or {}).get('revision'),
                     ev.get('captured_share'), weights.stat().st_size if weights.exists() else None))
    return rows, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', type=Path, help='local export folder')
    ap.add_argument('--repo', default='DaizeDong/moe-routing-predictors', help='Hugging Face model repo id')
    ap.add_argument('--public', action='store_true', help='create the repo public (default: private)')
    ap.add_argument('--message', default='Upload routing predictors', help='commit message on the Hub')
    ap.add_argument('--yes', action='store_true', help='actually upload; without it this is a dry run')
    a = ap.parse_args()

    folder = a.folder.resolve()
    if not folder.is_dir():
        raise SystemExit(f'{folder} is not a folder')
    rows, total = describe(folder)
    if not rows:
        raise SystemExit(f'no head folders (config.json) under {folder}')
    missing = [r[0] for r in rows if r[6] is None]
    if missing:
        raise SystemExit('head folders without model.safetensors: '+', '.join(missing))

    print(f'repo:       {a.repo} ({"public" if a.public else "private"} if created)')
    print(f'folder:     {folder}')
    print(f'heads:      {len(rows)}, {total/2**20:.1f} MiB in all')
    print(f'model card: {"README.md in folder" if (folder/"README.md").exists() else "copied from "+CARD.name}')
    for path, kind, n, repo, rev, share, size in rows:
        print(f'  {path:40s} {kind:12s} N={n!s:3s} {repo} @ {rev}  captured_share={share}  {size/2**20:.1f} MiB')
    if not a.yes:
        print('\ndry run: nothing uploaded (add --yes to upload)')
        return

    from huggingface_hub import HfApi
    if not (folder/'README.md').exists():
        shutil.copyfile(CARD, folder/'README.md')
    api = HfApi()
    api.create_repo(a.repo, repo_type='model', private=not a.public, exist_ok=True)
    info = api.upload_folder(repo_id=a.repo, repo_type='model', folder_path=str(folder), commit_message=a.message)
    print('uploaded:', info)


if __name__ == '__main__':
    main()
