"""Extra baselines computed from the comparison-model patch cache (no re-extraction, no GPU).

    python -m experiments.cache_baselines --data DATA --cache PATCH_CACHE --out OUT

Same splits and protocol as baselines/run_baselines.py: fit on TRAIN, choose C and the
decision threshold on VAL, report on TEST.

  B3  global DINO + color, logistic regression: whole-frame mean DINOv2 patch token and
      whole-frame Lab mean/std, pair features [|a-b|, a*b]. Answers: "is it enough to just
      add color features to a whole-frame classifier?" (no matching, no localization)
  B3c global color only, logistic regression (same, without DINO).
  B4  training-free matched color difference: each patch of B is matched to its most
      similar patch of A by DINOv2 cosine; score = mean of the top-5% Lab-mean differences.
      A no-learning version of our model's idea (semantic matching + color comparison).
"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from comparison.common import feature_name, read_manifest
from comparison.metrics import choose_threshold, classification_metrics


def load(cache, relative):
    with np.load(Path(cache) / feature_name(relative), allow_pickle=False) as z:
        return z['semantic'].astype(np.float32), z['color'].astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--topk', type=float, default=0.05)
    args = p.parse_args()
    rows = read_manifest(args.data)
    frames = sorted({r[k] for r in rows for k in ('frame_a', 'frame_b')})
    feats = {f: load(args.cache, f) for f in frames}
    glob = {f: (s.mean(0), np.concatenate([c[:, :3].mean(0), c[:, :3].std(0), c[:, 3:].mean(0)]))
            for f, (s, c) in feats.items()}

    def matched_color(r):
        sa, ca = feats[r['frame_a']]
        sb, cb = feats[r['frame_b']]
        na = sa / (np.linalg.norm(sa, axis=1, keepdims=True) + 1e-8)
        nb = sb / (np.linalg.norm(sb, axis=1, keepdims=True) + 1e-8)
        idx = (nb @ na.T).argmax(1)
        d = np.linalg.norm(cb[:, :3] - ca[idx, :3], axis=1)
        k = max(1, int(round(args.topk * len(d))))
        return float(np.sort(d)[-k:].mean())

    y = np.array([r['label'] for r in rows])
    split = np.array([r['split'] for r in rows])
    tr, va, te = split == 'train', split == 'val', split == 'test'

    def logreg(make):
        X = np.stack([make(r) for r in rows])
        sc = StandardScaler().fit(X[tr])
        best = None
        for C in (0.001, 0.01, 0.1, 1.0, 10.0):
            clf = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
            a = roc_auc_score(y[va], clf.predict_proba(sc.transform(X[va]))[:, 1])
            if best is None or a > best[0]:
                best = (a, C, clf)
        return best[2].predict_proba(sc.transform(X))[:, 1], best[1]

    def pair(fa, fb):
        return np.concatenate([np.abs(fa - fb), fa * fb])

    s3, c3 = logreg(lambda r: pair(np.concatenate(glob[r['frame_a']]), np.concatenate(glob[r['frame_b']])))
    s3c, c3c = logreg(lambda r: pair(glob[r['frame_a']][1], glob[r['frame_b']][1]))
    s4 = np.array([matched_color(r) for r in rows])
    scores = {f'B3 global DINO+color logreg (C={c3})': s3,
              f'B3c global color logreg (C={c3c})': s3c,
              'B4 matched-patch color diff (no training)': s4}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, s in scores.items():
        t = choose_threshold(y[va], s[va])
        results[name] = {'val': classification_metrics(y[va], s[va], t), 'test': classification_metrics(y[te], s[te], t)}
        m = results[name]['test']
        print(f"{name:45s} test F1={m['F1']:.3f} P={m['precision']:.3f} R={m['recall']:.3f} AUROC={m['AUROC']:.3f}")
    print('videos per split:', {s: len({r['video_id'] for r in rows if r['split'] == s}) for s in ('train', 'val', 'test')})
    (out / 'cache_baselines.json').write_text(json.dumps(results, indent=2))
    with (out / 'scores.csv').open('w') as f:  # per-pair scores for breakdowns by edit type / region size
        f.write('pair_id,split,' + ','.join(n.split(' ')[0] for n in scores) + '\n')
        for i, r in enumerate(rows):
            f.write(f"{r['pair_id']},{r['split']}," + ','.join(f'{s[i]:.6f}' for s in scores.values()) + '\n')


if __name__ == '__main__':
    main()
