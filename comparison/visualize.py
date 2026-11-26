"""Make review panels from saved predictions; does not run an encoder or detector."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .common import inside

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--results', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=24)
    args = p.parse_args()
    with (Path(args.data) / 'manifest.csv').open(newline='') as f:
        rows = {r['pair_id']: r for r in csv.DictReader(f)}
    predictions = json.loads((Path(args.results) / 'predictions.json').read_text())
    # Put mistakes first; include both predictions and targets so this is not cherry-picked success only.
    predictions.sort(key=lambda r: (r['predicted_error'] == bool(r['label']), r['pair_id']))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    for i, pred in enumerate(predictions[:args.limit]):
        row = rows[pred['pair_id']]
        with Image.open(inside(args.data, row['frame_a'])) as src:
            a = src.convert('RGB')
        with Image.open(inside(args.data, row['frame_b'])) as src:
            b = src.convert('RGB')
        with Image.open(inside(args.data, row['mask_path'])) as src:
            target = src.convert('L') if pred['label'] else Image.new('L', src.size)
        with np.load(inside(args.results, pred['heatmap_file']), allow_pickle=False) as z:
            heat = Image.fromarray((z['probability'] * 255).astype(np.uint8)).resize(b.size, Image.Resampling.BILINEAR)
        overlay = Image.composite(Image.new('RGB', b.size, 'red'), b, heat.point(lambda v: int(v * 0.65)))
        gt = Image.composite(Image.new('RGB', b.size, 'red'), b, target.point(lambda v: int(v * 0.65)))
        canvas = Image.new('RGB', (960, 310), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, (img, title) in enumerate(zip((a, b, gt, overlay), ('Reference A', 'Frame B', 'True error region', 'Predicted heatmap'))):
            img.thumbnail((235, 245))
            canvas.paste(img, (j * 240, 25))
            draw.text((j * 240 + 4, 5), title, fill='black')
        draw.text((5, 278), f'{pred["pair_id"]} true={pred["label"]} error_score={pred["score"]:.3f} predicted={pred["predicted_error"]}', fill='black')
        canvas.save(out / f'{i:03d}.png')

if __name__ == '__main__':
    main()
