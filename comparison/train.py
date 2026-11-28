"""Train only the comparison network on cached features, never on test data."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .common import config, device_for, digest
from .dataset import PairDataset, collate, forward_inputs
from .evaluate import collect, calibrate, summarize
from .losses import losses
from .model import ComparisonModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True, help='New directory; existing experiments are never overwritten')
    p.add_argument('--config', default='configs/comparison_pilot.json')
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    cfg = config(args.config)
    settings = cfg['training']
    seed = settings['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = device_for(args.device)
    train = PairDataset(args.data, args.cache, 'train', cfg['features'])
    val = PairDataset(args.data, args.cache, 'val', cfg['features'])
    loader = DataLoader(train, batch_size=settings['batch_size'], shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    validation = DataLoader(val, batch_size=settings['batch_size'], collate_fn=collate, num_workers=0)
    model = ComparisonModel(**cfg['model']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    best, stale = (-1.0, -1.0), 0
    manifest_hash = digest(Path(args.data) / 'manifest.csv')
    for epoch in range(settings['epochs']):
        model.train()
        running, count = {}, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(**forward_inputs(batch, device))
            loss, terms = losses(output, batch, cfg['loss'], device)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; stopping instead of saving invalid results')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = len(batch['label'])
            count += n
            for key, value in {'total': loss, **terms}.items():
                running[key] = running.get(key, 0.0) + float(value.detach().cpu()) * n
        records = collect(model, validation, device)
        threshold, heatmap_threshold = calibrate(records)
        metrics = summarize(records, threshold, heatmap_threshold)
        entry = {'epoch': epoch + 1, 'train_losses': {k: v / count for k, v in running.items()}, 'validation': metrics}
        with (out / 'history.jsonl').open('a') as f:
            f.write(json.dumps(entry) + '\n')
        print(json.dumps(entry), flush=True)
        checkpoint = {'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      'config': cfg, 'epoch': epoch + 1, 'threshold': threshold,
                      'heatmap_threshold': heatmap_threshold, 'validation': metrics,
                      'manifest_sha256': manifest_hash, 'feature_metadata_sha256': digest(Path(args.cache) / 'metadata.json')}
        torch.save(checkpoint, out / 'last.pt')
        auc = metrics['AUROC'] if metrics['AUROC'] is not None else -1
        # 'f1' (default) or 'auroc': with few val videos, F1 at a tuned threshold is a noisy selector
        score = (auc, metrics['F1']) if settings.get('select', 'f1') == 'auroc' else (metrics['F1'], auc)
        if score > best:
            best, stale = score, 0
            torch.save(checkpoint, out / 'best.pt')
        else:
            stale += 1
        if stale >= settings['patience']:
            break

if __name__ == '__main__':
    main()
