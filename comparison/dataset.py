"""Mask-free model inputs; annotation masks are supervised targets only."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .common import TYPES, digest, feature_name, inside, read_manifest

class PairDataset(Dataset):
    def __init__(self, data, cache, split, features):
        self.data, self.cache = Path(data), Path(cache)
        rows = read_manifest(data)
        meta = json.loads((self.cache / 'metadata.json').read_text())
        if {k: meta.get(k) for k in ('schema', 'features', 'manifest_sha256')} != {'schema': 1, 'features': features, 'manifest_sha256': digest(self.data / 'manifest.csv')} or not meta.get('encoder_commit'):
            raise ValueError('Features/manifest mismatch; extract to a new cache')
        self.rows = [r for r in rows if r['split'] == split]
        if not self.rows:
            raise ValueError(f'No samples in {split}')
        # Verify image hashes once, rather than silently training on stale features.
        for relative in sorted({r[k] for r in self.rows for k in ('frame_a', 'frame_b')}):
            with np.load(self.cache / feature_name(relative), allow_pickle=False) as z:
                if str(z['source_hash']) != digest(inside(data, relative)):
                    raise ValueError(f'Stale image features: {relative}')

    def __len__(self):
        return len(self.rows)

    def _features(self, relative):
        # In-memory cache: decompressing .npz every epoch made training I/O bound (~9% GPU use).
        if not hasattr(self, '_mem'):
            self._mem = {}
        if relative not in self._mem:
            self._mem[relative] = self._load(relative)
        semantic, color, grid = self._mem[relative]
        return torch.from_numpy(semantic.astype(np.float32)), torch.from_numpy(color), grid

    def _load(self, relative):
        with np.load(self.cache / feature_name(relative), allow_pickle=False) as z:
            semantic, color, grid = z['semantic'].copy(), z['color'].copy(), tuple(z['grid'].tolist())
        if semantic.shape[0] != grid[0] * grid[1] or color.shape != (semantic.shape[0], 6):
            raise ValueError(f'Invalid cache shapes: {relative}')
        return semantic, color, grid

    def __getitem__(self, i):
        row = self.rows[i]
        a, ca, ga = self._features(row['frame_a'])
        b, cb, gb = self._features(row['frame_b'])
        with Image.open(inside(self.data, row['frame_b'])) as image:
            source_size = image.size
        with Image.open(inside(self.data, row['mask_path'])) as mask:
            if mask.size != source_size:
                raise ValueError(f'Mask/image size mismatch: {row["pair_id"]}')
            raw = np.asarray(mask.convert('L'), np.float32)
            if row['label'] and not (raw > 127).any():
                raise ValueError('Positive example has empty edit mask')
            coverage = np.asarray(mask.convert('L').resize((gb[1], gb[0]), Image.Resampling.BOX), np.float32).copy().reshape(-1) / 255
        target = coverage if row['label'] else np.zeros_like(coverage)
        # ROI remains available only to the training loss, including consistent examples.
        return dict(a=a, b=b, ca=ca, cb=cb, grid_a=ga, grid_b=gb,
                    label=float(row['label']), category=TYPES.get(row['error_type'], -1),
                    target=torch.from_numpy(target), roi=torch.from_numpy(coverage), row=row)

def collate(items):
    def pad(key):
        return torch.nn.utils.rnn.pad_sequence([x[key] for x in items], batch_first=True)
    na, nb = [len(x['a']) for x in items], [len(x['b']) for x in items]
    return dict(a=pad('a'), b=pad('b'), ca=pad('ca'), cb=pad('cb'),
                valid_a=torch.arange(max(na))[None] < torch.tensor(na)[:, None],
                valid_b=torch.arange(max(nb))[None] < torch.tensor(nb)[:, None],
                target=pad('target'), roi=pad('roi'),
                label=torch.tensor([x['label'] for x in items]),
                category=torch.tensor([x['category'] for x in items]),
                rows=[x['row'] for x in items], grids=[x['grid_b'] for x in items],
                grid_a=torch.tensor([x['grid_a'] for x in items]), grid_b=torch.tensor([x['grid_b'] for x in items]))

INPUT_KEYS = ('a', 'b', 'ca', 'cb', 'valid_a', 'valid_b', 'grid_a', 'grid_b')

def forward_inputs(batch, device):
    return {k: batch[k].to(device) for k in INPUT_KEYS}
