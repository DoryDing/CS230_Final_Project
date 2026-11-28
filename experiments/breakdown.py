"""Test AUROC by edit type (recolor / swap / inpaint) and region size, per fold, model vs baselines.

    python -m experiments.breakdown --folds FOLDS_DIR [--variant main --seed 42]

Each error example is compared against the consistent examples made with the same edit process
(same null edit), so e.g. inpaint AUROC = errors vs VAE-round-trip consistent frames.
Writes FOLDS_DIR/breakdown.{json,md}.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

SIZES = {'small (<2%)': (0, 0.02), 'medium (2-8%)': (0.02, 0.08), 'large (>8%)': (0.08, 1.01)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folds', required=True)
    p.add_argument('--variant', default='main')
    p.add_argument('--seed', default='42')
    args = p.parse_args()
    root = Path(args.folds)
    table = {}
    for fd in sorted(d for d in root.glob('fold*') if d.is_dir()):
        man = {r['pair_id']: r for r in csv.DictReader((fd / 'data' / 'manifest.csv').open())}
        methods = {}
        with (fd / 'cache_baselines' / 'scores.csv').open() as f:
            for r in csv.DictReader(f):
                if r['split'] == 'test':
                    for k, v in r.items():
                        if k not in ('pair_id', 'split'):
                            methods.setdefault(k, {})[r['pair_id']] = float(v)
        pred = json.loads((fd / 'runs' / args.variant / f'seed{args.seed}' / 'eval_test' / 'predictions.json').read_text())
        methods['Ours'] = {r['pair_id']: r['score'] for r in pred}
        groups = {'all': lambda r: True}
        for e in sorted({r.get('edit', 'recolor') for r in man.values()}):
            groups[f'edit={e}'] = lambda r, e=e: r.get('edit', 'recolor') == e
        for name, (lo, hi) in SIZES.items():
            groups[f'area {name}'] = lambda r, lo=lo, hi=hi: lo <= float(r.get('area') or 0) < hi
        for g, keep in groups.items():
            for m, sc in methods.items():
                ids = [i for i in sc if keep(man[i])]
                y = [int(man[i]['label']) for i in ids]
                if len(set(y)) == 2:
                    table.setdefault(g, {}).setdefault(m, []).append(roc_auc_score(y, [sc[i] for i in ids]))
    out = {g: {m: [float(np.mean(v)), float(np.std(v)), len(v)] for m, v in ms.items()} for g, ms in table.items()}
    (root / 'breakdown.json').write_text(json.dumps(out, indent=2))
    ms = list(next(iter(out.values())))
    lines = ['| Subset | ' + ' | '.join(ms) + ' |', '|---' * (len(ms) + 1) + '|']
    for g, row in out.items():
        lines.append(f'| {g} | ' + ' | '.join(f'{row[m][0]:.3f} ± {row[m][1]:.3f}' if m in row else '–' for m in ms) + ' |')
    (root / 'breakdown.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
