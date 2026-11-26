"""Configuration, manifest validation and reproducible file identifiers."""
import csv
import hashlib
import json
from pathlib import Path

TYPES = {'clothing': 0, 'hair': 1, 'accessory': 2}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes data directory: {relative}')
    return path

def feature_name(relative):
    return hashlib.sha256(relative.encode()).hexdigest() + '.npz'

def read_manifest(data):
    path = Path(data) / 'manifest.csv'
    with path.open(newline='') as f:
        reader = csv.DictReader(f)
        required = {'pair_id', 'video_id', 'split', 'frame_a', 'frame_b', 'label', 'error_type', 'mask_path'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Manifest missing fields: {required - set(reader.fieldnames or [])}')
        rows = list(reader)
    seen, videos, images, families = set(), {}, {}, {}
    for row in rows:
        row['label'] = int(row['label'])
        if row['label'] not in (0, 1) or row['split'] not in ('train', 'val', 'test'):
            raise ValueError(f'Invalid label/split: {row["pair_id"]}')
        if row['pair_id'] in seen:
            raise ValueError(f'Duplicate pair_id: {row["pair_id"]}')
        seen.add(row['pair_id'])
        if row['label'] and row['error_type'] not in TYPES:
            raise ValueError(f'Unknown error type: {row["error_type"]}')
        if not row['label'] and row['error_type'] != 'none':
            raise ValueError('Consistent samples must have error_type=none')
        for owners, key in ((videos, row['video_id']), (families, (row['video_id'], row['frame_a'], row['mask_path']))):
            if key in owners and owners[key] != row['split']:
                raise ValueError(f'Cross-split leakage: {key}')
            owners[key] = row['split']
        for field in ('frame_a', 'frame_b', 'mask_path'):
            if not inside(data, row[field]).is_file():
                raise FileNotFoundError(row[field])
        for field in ('frame_a', 'frame_b'):
            key = row[field]
            if key in images and images[key] != row['split']:
                raise ValueError(f'Image reused across splits: {key}')
            images[key] = row['split']
    if not rows:
        raise ValueError('Empty manifest')
    return rows

def config(path):
    return json.loads(Path(path).read_text())

def device_for(name='auto'):
    import torch
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
