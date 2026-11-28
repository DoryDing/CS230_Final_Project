"""
Download free people videos from Pixabay.

    python data_pipeline/download_pixabay.py --out videos --n 200          # key from $PIXABAY_KEY
    python data_pipeline/download_pixabay.py --key YOUR_KEY --out videos --n 40

Get a free key: sign up at pixabay.com, then open https://pixabay.com/api/docs/ (key shown there).
Saves pxNNN.mp4 (continuing after the highest existing number) and appends to sources.csv
(file, pixabay_id, page URL, query, duration). Videos already listed in sources.csv are skipped,
so the command can be re-run to top up the folder.
"""
import argparse, csv, os, re, time, requests

QUERIES = ["woman talking", "man talking", "woman walking", "man walking street",
           "couple conversation", "business meeting", "woman portrait", "man portrait",
           "people office", "woman cafe", "man phone call", "friends talking",
           # added for data v2: more people, outfits, accessories and indoor drama-like scenes
           "woman smiling", "man smiling", "girl hat", "man glasses", "woman glasses",
           "woman dress", "man suit", "woman scarf", "woman handbag", "teenager talking",
           "elderly man", "elderly woman", "family home", "couple walking", "woman thinking",
           "man thinking", "woman reading", "man working laptop", "woman kitchen", "student",
           "doctor", "nurse", "chef", "woman jacket", "man jacket", "people interview",
           "woman phone", "man sitting", "woman sitting", "couple dinner", "women friends",
           "man street", "woman street", "people dancing", "woman long hair", "man beard"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default=os.environ.get("PIXABAY_KEY"))
    ap.add_argument("--out", default="videos")
    ap.add_argument("--n", type=int, default=40, help="number of NEW videos to download")
    ap.add_argument("--min_s", type=int, default=8, help="minimum clip length in seconds")
    ap.add_argument("--max_s", type=int, default=60, help="skip very long clips (slow to process)")
    ap.add_argument("--per_query", type=int, default=6)
    args = ap.parse_args()
    if not args.key:
        raise SystemExit("no API key: pass --key or set PIXABAY_KEY")
    os.makedirs(args.out, exist_ok=True)

    src = os.path.join(args.out, "sources.csv")
    old = list(csv.DictReader(open(src))) if os.path.exists(src) else []
    seen = {int(r["pixabay_id"]) for r in old}
    nums = [int(m.group(1)) for f in os.listdir(args.out) if (m := re.match(r"px(\d+)\.", f))]
    next_num = max(nums, default=0) + 1
    rows = []
    for q in QUERIES:
        if len(rows) >= args.n:
            break
        r = requests.get("https://pixabay.com/api/videos/", params={
            "key": args.key, "q": q, "video_type": "film", "per_page": 50, "safesearch": "true"})
        r.raise_for_status()
        taken = 0
        for hit in r.json().get("hits", []):
            if len(rows) >= args.n or taken >= args.per_query:
                break
            if hit["id"] in seen or not args.min_s <= hit["duration"] <= args.max_s:
                continue
            v = hit["videos"].get("medium") or hit["videos"].get("small")  # ~720p / 540p
            if not v or not v.get("url"):
                continue
            seen.add(hit["id"])
            name = f"px{next_num:03d}.mp4"
            next_num += 1
            with requests.get(v["url"], stream=True) as d, open(os.path.join(args.out, name), "wb") as f:
                for chunk in d.iter_content(1 << 20):
                    f.write(chunk)
            rows.append({"file": name, "pixabay_id": hit["id"], "page": hit["pageURL"],
                         "query": q, "duration_s": hit["duration"]})
            taken += 1
            print(f"{name}  {hit['duration']}s  {q}", flush=True)
            time.sleep(0.3)

    fields = ["file", "pixabay_id", "page", "query", "duration_s"]
    with open(src, "a" if old else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not old:
            w.writeheader()
        w.writerows(rows)
    print(f"done: {len(rows)} new videos in {args.out}/ ({len(old) + len(rows)} listed in sources.csv)")


if __name__ == "__main__":
    main()
