"""Held-out evaluation; detection and map thresholds come from validation only."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from .common import config, device_for, digest
from .dataset import PairDataset, collate, forward_inputs
from .metrics import choose_threshold, classification_metrics
from .model import ComparisonModel

@torch.inference_mode()
def collect(model, loader, device):
    model.eval()
    records = []
    for batch in loader:
        output = model(**forward_inputs(batch, device))
        scores = output['error'].sigmoid().cpu().numpy()
        types = output['category'].argmax(-1).cpu().numpy()
        maps = output['heatmap'].sigmoid().cpu().numpy()
        for i, row in enumerate(batch['rows']):
            n = int(batch['valid_b'][i].sum())
            records.append({'pair_id': row['pair_id'], 'video_id': row['video_id'],
                            'label': int(batch['label'][i]), 'score': float(scores[i]),
                            'true_type': int(batch['category'][i]), 'predicted_type': int(types[i]),
                            'grid': batch['grids'][i], 'map': maps[i, :n],
                            'target': batch['target'][i, :n].numpy()})
    return records

def map_iou(record, threshold):
    # Grid-resolution metric. Any target coverage counts, preserving small regions.
    target, pred = record['target'] > 0, record['map'] >= threshold
    union = np.logical_or(target, pred).sum()
    return float(np.logical_and(target, pred).sum() / union) if union else 1.0

def calibrate(records):
    threshold = choose_threshold([r['label'] for r in records], [r['score'] for r in records])
    positives = [r for r in records if r['label']]
    heatmap_threshold = max((0.2, 0.35, 0.5, 0.65, 0.8),
                            key=lambda t: np.mean([map_iou(r, t) for r in positives])) if positives else 0.5
    return threshold, heatmap_threshold

def summarize(records, threshold, heatmap_threshold):
    result = classification_metrics([r['label'] for r in records], [r['score'] for r in records], threshold)
    pos, neg = [r for r in records if r['label']], [r for r in records if not r['label']]
    result['videos'] = len({r['video_id'] for r in records})
    result['heatmap_threshold'] = float(heatmap_threshold)
    result['positive_grid_IoU'] = float(np.mean([map_iou(r, heatmap_threshold) for r in pos])) if pos else None
    result['end_to_end_positive_grid_IoU'] = float(np.mean([
        map_iou(r, heatmap_threshold) if r['score'] >= threshold else 0 for r in pos])) if pos else None
    result['type_macro_F1_on_true_errors'] = float(f1_score(
        [r['true_type'] for r in pos], [r['predicted_type'] for r in pos],
        labels=[0, 1, 2], average='macro', zero_division=0)) if pos else None
    result['joint_detection_type_recall'] = float(np.mean([
        r['score'] >= threshold and r['true_type'] == r['predicted_type'] for r in pos])) if pos else None
    result['normal_flagged_patch_fraction'] = float(np.mean([
        (r['map'] >= heatmap_threshold).mean() for r in neg])) if neg else None
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=4)
    args = p.parse_args()
    # Checkpoints contain tensors and primitive metadata only. No arbitrary pickle code.
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    if digest(Path(args.data) / 'manifest.csv') != ckpt['manifest_sha256']:
        raise ValueError('Checkpoint was calibrated on another manifest; recalibrate explicitly before using a new dataset')
    if digest(Path(args.cache) / 'metadata.json') != ckpt['feature_metadata_sha256']:
        raise ValueError('Feature cache differs from the cache used in training')
    device = device_for(args.device)
    model = ComparisonModel(**cfg['model']).to(device)
    model.load_state_dict(ckpt['model'])
    dataset = PairDataset(args.data, args.cache, args.split, cfg['features'])
    records = collect(model, DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate), device)
    metrics = summarize(records, ckpt['threshold'], ckpt['heatmap_threshold'])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    maps = out / 'heatmaps'
    maps.mkdir()
    predictions = []
    for i, r in enumerate(records):
        name = f'{i:06d}.npz'
        np.savez_compressed(maps / name, probability=r['map'].reshape(r['grid']), target=r['target'].reshape(r['grid']))
        predictions.append({k: v for k, v in r.items() if k not in ('map', 'target')})
        predictions[-1]['heatmap_file'] = f'heatmaps/{name}'
        predictions[-1]['predicted_error'] = r['score'] >= ckpt['threshold']
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    (out / 'predictions.json').write_text(json.dumps(predictions, indent=2))
    (out / 'provenance.json').write_text(json.dumps({'split': args.split, 'checkpoint_sha256': digest(args.checkpoint),
                                                  'manifest_sha256': ckpt['manifest_sha256'], 'config': cfg}, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == '__main__':
    main()
