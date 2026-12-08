"""Resolve a model argument against models.yaml.

A model argument is either a key of models.yaml (then the repo id and pinned
revision come from the table), a Hugging Face repo id, or a local directory.
"""
from pathlib import Path

import yaml  # PyYAML ships as a dependency of transformers

TABLE = Path(__file__).with_name('models.yaml')


def resolve(model, revision=None):
    """Return (repo_or_path, revision, name) for a model argument."""
    table = yaml.safe_load(TABLE.read_text(encoding='utf-8'))['models']
    if model in table:
        spec = table[model]
        return spec['repo'], revision or spec.get('revision'), model
    for name, spec in table.items():
        if spec['repo'] == model:
            return model, revision or spec.get('revision'), name
    return model, revision, Path(model.rstrip('/')).name
