"""Merge make_pairs.py shard outputs into one dataset and assign video-level splits.

    python data_pipeline/merge_shards.py --shards OUT/shard0 OUT/shard1 ... --out DATA_V2 [--seed 0]

frames/ and masks/ files are copied (names are unique per video), manifests are concatenated, and
split is re-assigned 80/10/10 by video_id over all videos that produced at least one pair.
"""
import argparse, csv, json, os, random, shutil
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for d in ("frames", "masks"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    rows, fields = [], None
    for sd in args.shards:
        man = os.path.join(sd, "manifest.csv")
        if not os.path.exists(man):
            print("skip (no manifest):", sd)
            continue
        with open(man, newline="") as f:
            r = csv.DictReader(f)
            fields = fields or r.fieldnames
            part = list(r)
        for row in part:
            for k in ("frame_a", "frame_b", "mask_path"):
                dst = os.path.join(args.out, row[k])
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(sd, row[k]), dst)
        rows += part
        print(f"{sd}: {len(part)} rows, {len({r['video_id'] for r in part})} videos")
    vids = sorted({r["video_id"] for r in rows})
    random.Random(args.seed).shuffle(vids)
    n = len(vids); n_tr, n_va = round(0.8 * n), round(0.1 * n)
    split = {v: "train" if i < n_tr else "val" if i < n_tr + n_va else "test" for i, v in enumerate(vids)}
    for r in rows:
        r["split"] = split[r["video_id"]]
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    summary = {"videos": n, "examples": len(rows),
               "videos_per_split": dict(Counter(split.values())),
               "examples_per_split": dict(Counter(r["split"] for r in rows)),
               "errors_by_edit": dict(Counter(r.get("edit", "recolor") for r in rows if r["label"] == "1")),
               "errors_by_type": dict(Counter(r["error_type"] for r in rows if r["label"] == "1"))}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
