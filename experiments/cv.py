"""Run the model and all baselines on every video-level fold and summarize mean ± std.

    python -m experiments.cv --folds FOLDS_DIR --baseline-feats results/feats.npz [--variants main,no_color] [--seeds 42]

Expects FOLDS_DIR from experiments.make_folds. Per fold: experiments.sweep (model variants),
experiments.cache_baselines (B3, B3c, B4) and baselines/run_baselines.py (B0-B2, R1, R2,
reusing the cached DINOv2 CLS features). Writes FOLDS_DIR/cv_summary.{json,md}. Resumable.
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np


def sh(cmd, log):
    with open(log, 'a') as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f'failed: {" ".join(cmd)} (see {log})')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folds', required=True)
    p.add_argument('--baseline-feats', default=None, help='cached DINOv2 feats.npz for B0-B2/R1/R2; omit to skip them')
    p.add_argument('--variants', default='main')
    p.add_argument('--seeds', default='42')
    p.add_argument('--device', default='auto')
    p.add_argument('--config', default='configs/comparison_pilot.json')
    args = p.parse_args()
    root = Path(args.folds)
    folds = sorted(d for d in root.glob('fold*') if d.is_dir())
    table = {}
    for fd in folds:
        data, cache, log = fd / 'data', fd / 'cache', fd / 'cv.log'
        print(f'== {fd.name}', flush=True)
        if not (fd / 'cache_baselines' / 'cache_baselines.json').exists():
            sh([sys.executable, '-m', 'experiments.cache_baselines', '--data', str(data), '--cache', str(cache),
                '--out', str(fd / 'cache_baselines')], log)
        if args.baseline_feats and not (fd / 'baselines' / 'results.json').exists():
            (fd / 'baselines').mkdir(exist_ok=True)
            shutil.copy(args.baseline_feats, fd / 'baselines' / 'feats.npz')
            sh([sys.executable, 'baselines/run_baselines.py', '--data', str(data), '--out', str(fd / 'baselines')], log)
        sh([sys.executable, '-m', 'experiments.sweep', '--data', str(data), '--cache', str(cache), '--root', str(fd / 'runs'),
            '--only', args.variants, '--seeds', args.seeds, '--device', args.device, '--config', args.config], log)
        rows = {}
        for name, m in json.loads((fd / 'cache_baselines' / 'cache_baselines.json').read_text()).items():
            rows[name.split(' (')[0]] = {'F1': m['test']['F1'], 'AUROC': m['test']['AUROC']}
        if (fd / 'baselines' / 'results.json').exists():
            for name, m in json.loads((fd / 'baselines' / 'results.json').read_text()).items():
                rows[name.split(' (')[0]] = {'F1': m['test_F1'], 'AUROC': m['AUROC']}
        for run in json.loads((fd / 'runs' / 'summary.json').read_text())['runs']:
            rows.setdefault(f"Ours: {run['variant']}", {'F1': [], 'AUROC': []})
            rows[f"Ours: {run['variant']}"]['F1'].append(run['test']['F1'])
            rows[f"Ours: {run['variant']}"]['AUROC'].append(run['test']['AUROC'])
        for name, m in rows.items():  # seeds averaged within a fold
            table.setdefault(name, {'F1': [], 'AUROC': []})
            for k in ('F1', 'AUROC'):
                table[name][k].append(float(np.mean(m[k])) if m[k] is not None else float('nan'))
    summary = {n: {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in m.items()} | {'per_fold': m}
               for n, m in table.items()}
    (root / 'cv_summary.json').write_text(json.dumps(summary, indent=2))
    lines = [f'| Method | test F1 (mean ± std over {len(folds)} folds) | test AUROC |', '|---|---|---|']
    for n, s in sorted(summary.items(), key=lambda x: -x[1]['AUROC'][0]):
        lines.append(f"| {n} | {s['F1'][0]:.3f} ± {s['F1'][1]:.3f} | {s['AUROC'][0]:.3f} ± {s['AUROC'][1]:.3f} |")
    (root / 'cv_summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
