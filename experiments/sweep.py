"""Multi-seed runs and ablations of the comparison model, resumable (Colab may disconnect).

    python -m experiments.sweep --data DATA --cache PATCH_CACHE --root RUNS_DIR [--only main,no_color] [--seeds 42,43,44]

For each (variant, seed): write a config, train (train/val only), evaluate on val and test,
then aggregate everything in RUNS_DIR/summary.{json,md}. Runs with a finished test
evaluation are skipped, so re-running the same command continues where it stopped.
"""
import argparse, copy, json, subprocess, sys, time
from pathlib import Path
import numpy as np

VARIANTS = {  # priority order
    'main': {},                                             # cross-attn + color, contrast 0
    'no_color': {'model': {'use_color': False}},            # semantic features only
    'global_match': {'model': {'matching': 'global'}},      # no correspondence: A averaged
    'contrast0.1': {'loss': {'contrast': 0.1}},
    'detect_only': {'loss': {'type': 0.0, 'mask': 0.0}},    # no heatmap/type supervision
    'same_position': {'model': {'matching': 'same_position'}},
    'main_auc': {'training': {'select': 'auroc'}},           # checkpoint chosen by val AUROC
}
METRICS = ['F1', 'precision', 'recall', 'AUROC', 'positive_grid_IoU', 'type_macro_F1_on_true_errors']


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def run(cmd, log):
    with open(log, 'a') as f:
        f.write(f'\n$ {" ".join(cmd)}\n')
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f'failed ({r.returncode}): see {log}')


def aggregate(root):
    rows = []
    for m in sorted(Path(root).glob('*/seed*/eval_test/metrics.json')):
        variant, seed = m.parts[-4], m.parts[-3]
        hist = [json.loads(l) for l in (m.parents[1] / 'train' / 'history.jsonl').read_text().splitlines()]
        # The epoch actually evaluated is the one saved in best.pt (train.py picks it by val F1 or val
        # AUROC, depending on training.select); read it from there instead of re-deriving it here.
        import torch
        ckpt = torch.load(m.parents[1] / 'train' / 'best.pt', map_location='cpu', weights_only=False)
        rows.append({'variant': variant, 'seed': seed, 'best_epoch': ckpt['epoch'], 'epochs_run': len(hist),
                     'select': ckpt['config']['training'].get('select', 'f1'),
                     'test': json.loads(m.read_text()),
                     'val': json.loads((m.parents[1] / 'eval_val' / 'metrics.json').read_text())})
    summary = {}
    for v in dict.fromkeys(r['variant'] for r in rows):
        rs = [r for r in rows if r['variant'] == v]
        summary[v] = {'n_seeds': len(rs), 'seeds': [r['seed'] for r in rs], 'best_epochs': [r['best_epoch'] for r in rs]}
        for split in ('val', 'test'):
            for k in METRICS:
                vals = [r[split][k] for r in rs if r[split].get(k) is not None]
                if vals:
                    summary[v][f'{split}_{k}'] = [float(np.mean(vals)), float(np.std(vals))]
    (Path(root) / 'summary.json').write_text(json.dumps({'runs': rows, 'summary': summary}, indent=2))
    lines = ['| Variant | seeds | test F1 | Precision | Recall | AUROC | pos. grid IoU | type macro-F1 | val F1 |',
             '|---|---|---|---|---|---|---|---|---|']
    f = lambda s, k: (f"{s[k][0]:.3f} ± {s[k][1]:.3f}" if k in s else '–')
    for v, s in summary.items():
        lines.append(f"| {v} | {s['n_seeds']} | " + ' | '.join(f(s, f'test_{k}') for k in METRICS) + f" | {f(s, 'val_F1')} |")
    (Path(root) / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--config', default='configs/comparison_pilot.json')
    p.add_argument('--only', default=','.join(VARIANTS))
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--device', default='auto')
    p.add_argument('--epochs', type=int, default=None)
    args = p.parse_args()
    base = json.loads(Path(args.config).read_text())
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for seed in [int(s) for s in args.seeds.split(',')]:
        for v in args.only.split(','):
            d = root / v / f'seed{seed}'
            if (d / 'eval_test' / 'metrics.json').exists():
                continue
            if d.exists():  # unfinished run from a disconnect: keep it aside, start clean
                d.rename(d.with_name(f'{d.name}.incomplete_{int(time.time())}'))
            d.mkdir(parents=True)
            cfg = merge(base, VARIANTS[v])
            cfg['training']['seed'] = seed
            if args.epochs:
                cfg['training']['epochs'] = args.epochs
            (d / 'config.json').write_text(json.dumps(cfg, indent=2))
            log, t0 = d / 'run.log', time.time()
            print(f'== {v} seed {seed}', flush=True)
            py = [sys.executable, '-m']
            run(py + ['comparison.train', '--data', args.data, '--cache', args.cache, '--out', str(d / 'train'),
                      '--config', str(d / 'config.json'), '--device', args.device], log)
            for split in ('val', 'test'):
                run(py + ['comparison.evaluate', '--data', args.data, '--cache', args.cache, '--checkpoint',
                          str(d / 'train' / 'best.pt'), '--out', str(d / f'eval_{split}'), '--split', split,
                          '--device', args.device], log)
            print(f'   done in {time.time() - t0:.0f}s', flush=True)
            aggregate(root)
    aggregate(root)


if __name__ == '__main__':
    main()
