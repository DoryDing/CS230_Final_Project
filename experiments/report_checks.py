# Checks behind the report's error analysis (swap labels, global color shift, per-fold AUROC
# vs baselines, checkpoint epochs). Run in Colab after mounting Drive:
#   from google.colab import drive; drive.mount("/content/drive")
#   !python experiments/report_checks.py
# CPU runtime is enough (about 10 min, mostly reading 1,736 frames from Drive).
import os, subprocess
if not os.path.exists('/content/CS230_Final_Project'):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/DoryDing/CS230_Final_Project.git', '/content/CS230_Final_Project'], check=True)
import csv, json, glob, ast, re, numpy as np, torch
from pathlib import Path
from PIL import Image
from sklearn.metrics import f1_score
import cv2
SH = Path('/content/drive/MyDrive/230_final_project'); R = SH / 'comparison_runs/cv5_v2_20261127'; D = SH / 'data_v2'
src = open('/content/CS230_Final_Project/data_pipeline/make_pairs.py').read()
REGIONS = ast.literal_eval(re.search(r'REGIONS = (\{.*?\})\n', src, re.S).group(1))
rows = list(csv.DictReader(open(D / 'manifest.csv')))
err = [r for r in rows if r['label'] == '1']
# Q2a: cross-category swaps
sw = [r for r in err if r['edit'] == 'swap']
pairs = [r['edit_detail'].split('<->') for r in sw]
cross = [r for r, (a, b) in zip(sw, pairs) if REGIONS[a] != REGIONS[b]]
print('Q2 swaps', len(sw), 'cross-category', len(cross), 'of all errors', len(err))
from collections import Counter
print('Q2 swap category pairs', Counter(tuple(sorted((REGIONS[a], REGIONS[b]))) for a, b in pairs))
# Q2b: global color shift (frame-level Lab mean and 3D histogram distance) error frame vs its consistent twin
def stats(p):
    lab = cv2.cvtColor(np.asarray(Image.open(D / p).convert('RGB')), cv2.COLOR_RGB2LAB).astype(np.float32)
    h = cv2.calcHist([lab.astype(np.uint8)], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3).ravel(); h /= h.sum()
    return lab.reshape(-1, 3).mean(0), h
by = {}
for r in err:
    pid = r['pair_id'][:-2]
    m1, h1 = stats(r['frame_b']); m0, h0 = stats(f"frames/{pid}_b0.jpg")
    by.setdefault(r['edit'], []).append((np.linalg.norm(m1 - m0), 0.5 * np.abs(h1 - h0).sum(), float(r['area'])))
for e, v in by.items():
    v = np.array(v); print(f'Q2 global shift {e}: n={len(v)} meanLab dE median {np.median(v[:,0]):.2f} mean {v[:,0].mean():.2f}; hist TV median {np.median(v[:,1]):.3f}; area median {np.median(v[:,2]):.3f}')
# Q3: per fold / seed AUROC, wins vs B3c
tab = {}
for f in range(5):
    b = json.load(open(R / f'fold{f}/cache_baselines/cache_baselines.json'))
    for k, v in b.items(): tab.setdefault(k.split(' (')[0], {})[f] = v['test']['AUROC']
    for p in sorted(glob.glob(str(R / f'fold{f}/runs/*/seed*/eval_test/metrics.json'))):
        if 'incomplete' in p: continue
        v, s = p.split('/')[-4], p.split('/')[-3]
        tab.setdefault(f'{v}/{s}', {})[f] = json.load(open(p))['AUROC']
for k in sorted(tab): print('Q3', f'{k:32s}', ' '.join(f"{tab[k].get(f, float('nan')):.3f}" for f in range(5)))
b3c = tab['B3c global color logreg']
for k in sorted(tab):
    if '/' in k: print('Q3 wins vs B3c', k, sum(tab[k][f] > b3c[f] for f in tab[k]), '/', len(tab[k]))
for v in ('main_auc/seed42', 'main/seed42', 'global_match/seed42'):
    if v in tab: print('Q3 diff vs B3c', v, np.round([tab[v][f] - b3c[f] for f in range(5)], 3))
print('Q3 main_auc - global_match', np.round([tab['main_auc/seed42'][f] - tab['global_match/seed42'][f] for f in range(5)], 3))
# Q2c: type F1 with / without cross-category swaps (main_auc, seed 42)
crossids = {r['pair_id'] for r in cross}
TYPES = ['clothing', 'hair', 'accessory']
f_all, f_no, acc_cross, acc_either = [], [], [], []
second = {r['pair_id']: REGIONS[r['edit_detail'].split('<->')[1]] for r in cross}
for f in range(5):
    for s in (42,):
        pr = json.load(open(R / f'fold{f}/runs/main_auc/seed{s}/eval_test/predictions.json'))
        pos = [p for p in pr if p['label'] == 1]
        f_all.append(f1_score([p['true_type'] for p in pos], [p['predicted_type'] for p in pos], average='macro'))
        keep = [p for p in pos if p['pair_id'] not in crossids]
        f_no.append(f1_score([p['true_type'] for p in keep], [p['predicted_type'] for p in keep], average='macro'))
        cx = [p for p in pos if p['pair_id'] in crossids]
        acc_cross += [p['predicted_type'] == p['true_type'] for p in cx]
        acc_either += [p['predicted_type'] == p['true_type'] or TYPES[p['predicted_type']] == second[p['pair_id']] for p in cx]
print(f'Q2 type macro-F1 all {np.mean(f_all):.3f}  without cross-cat swaps {np.mean(f_no):.3f}; cross-cat swaps: n={len(acc_cross)} acc(first label) {np.mean(acc_cross):.2f} acc(either region) {np.mean(acc_either):.2f}')
# Q1: best epoch in summary vs checkpoint
mism = 0; tot = 0
for f in range(5):
    S = json.load(open(R / f'fold{f}/runs/summary.json'))
    for run in S['runs']:
        ck = torch.load(R / f"fold{f}/runs/{run['variant']}/{run['seed']}/train/best.pt", map_location='cpu', weights_only=False)
        tot += 1; mism += ck['epoch'] != run['best_epoch']
        if ck['epoch'] != run['best_epoch'] and tot < 40: print('Q1', f, run['variant'], run['seed'], 'summary', run['best_epoch'], 'ckpt', ck['epoch'], 'ckpt val AUROC', round(ck['validation']['AUROC'], 3))
print('Q1 mismatched best_epoch', mism, 'of', tot)
print('ANALYSIS_END')
