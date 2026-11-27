"""Video-level K-fold cross-validation folds that reuse the existing feature cache.

    python -m experiments.make_folds --data DATA --cache PATCH_CACHE --out FOLDS_DIR --k 5

The pilot has only 26 videos and the fixed split tests on 2 of them, so test scores swing a lot.
This writes FOLDS_DIR/fold{i}/{data,cache}: each fold's test split is a disjoint group of videos,
val is 3 other videos, the rest is train. frames/ masks/ and the per-frame feature files are
hard-linked (features do not depend on the split); only manifest.csv and the cache metadata's
manifest hash change, so comparison.train/evaluate run unchanged.
"""
import argparse, csv, json, os, random
from pathlib import Path
from comparison.common import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--val-videos', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    data, cache, out = Path(args.data), Path(args.cache), Path(args.out)
    with (data / 'manifest.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    videos = sorted({r['video_id'] for r in rows})
    random.Random(args.seed).shuffle(videos)
    groups = [videos[i::args.k] for i in range(args.k)]
    meta = json.loads((cache / 'metadata.json').read_text())
    for i, test in enumerate(groups):
        rest = [v for v in videos if v not in test]
        val = rest[:args.val_videos]
        split = {v: 'test' for v in test} | {v: 'val' for v in val}
        fd, fc = out / f'fold{i}' / 'data', out / f'fold{i}' / 'cache'
        fd.mkdir(parents=True, exist_ok=True)
        fc.mkdir(parents=True, exist_ok=True)
        for name in ('frames', 'masks'):  # hard links: comparison.common.inside() rejects symlinks out of the data dir
            for src in (data / name).rglob('*'):
                dst = fd / name / src.relative_to(data / name)
                if src.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                elif not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.link(src, dst)
        with (fd / 'manifest.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r | {'split': split.get(r['video_id'], 'train')})
        for npz in cache.glob('*.npz'):
            if not (fc / npz.name).exists():
                os.link(npz, fc / npz.name)
        (fc / 'metadata.json').write_text(json.dumps(meta | {'manifest_sha256': digest(fd / 'manifest.csv')}, indent=2))
        counts = {s: sum(split.get(r['video_id'], 'train') == s for r in rows) for s in ('train', 'val', 'test')}
        print(f'fold{i}: test videos {test} | pairs {counts}')
    (out / 'folds.json').write_text(json.dumps({'k': args.k, 'seed': args.seed, 'test_groups': groups}, indent=2))


if __name__ == '__main__':
    main()
