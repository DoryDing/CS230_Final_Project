"""
Spot the Goof - pilot data pipeline (milestone version).

videos/  ->  shot split  ->  frame pairs within a shot  ->  Grounding DINO + SAM masks
         ->  synthetic continuity errors (color edits inside the mask)
         ->  manifest.csv (split 80/10/10 by source video) + contact sheet for spot-checking

Colab setup (Runtime > Change runtime type > T4 GPU):
    !pip install -q scenedetect[opencv] transformers accelerate
    !python make_pairs.py --videos /content/drive/MyDrive/goof/videos --out /content/drive/MyDrive/goof/data

Every source pair yields TWO examples sharing frame_a:
    label 0 (consistent): frame_b passed through the same blend/re-encode with a zero edit
    label 1 (error):      frame_b with the masked region recolored
Both go through identical processing so the model cannot win by spotting re-encoding.

Data v2 (--edits): besides recoloring one region, an error can be
    swap     two garments/hair regions exchange their colors (the frame's overall palette is kept,
             so global color statistics cannot detect it)
    inpaint  Stable Diffusion inpainting replaces the region (new garment/hairstyle, or removes an
             accessory): shape/texture/presence changes, not just color.
For inpaint errors the consistent frame goes through the same crop -> VAE encode/decode -> paste,
so diffusion artifacts appear in both labels. Use --shard/--num_shards to run several processes.
"""
import argparse, csv, json, os, random
import numpy as np
import cv2
from PIL import Image, ImageDraw

# Grounding DINO text prompt -> error_type category
REGIONS = {
    "shirt": "clothing", "jacket": "clothing", "dress": "clothing", "sweater": "clothing",
    "coat": "clothing", "pants": "clothing", "skirt": "clothing",
    "hair": "hair",
    "hat": "accessory", "glasses": "accessory", "bag": "accessory", "scarf": "accessory",
    "necklace": "accessory", "tie": "clothing",
}


# ---------------------------------------------------------------- shots & frames
def detect_shots(path, fps):
    """Return [(start_frame, end_frame)] using PySceneDetect (CPU). Falls back to one shot."""
    try:
        from scenedetect import detect, ContentDetector
        scenes = detect(path, ContentDetector(threshold=27.0))
        shots = [(s.get_frames(), e.get_frames()) for s, e in scenes]
        if shots:
            return shots
    except Exception as e:  # scenedetect missing or failed
        print(f"  shot detection failed ({e}); treating video as one shot")
    n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
    return [(0, n)]


def read_frame(cap, idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def sample_pairs(path, n_pairs, gap_s, rng):
    """Sample (frame_a, frame_b) 2-5 s apart inside the same shot."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    shots = [s for s in detect_shots(path, fps) if (s[1] - s[0]) / fps >= gap_s[0] + 0.5]
    pairs = []
    for _ in range(n_pairs * 3):
        if not shots or len(pairs) >= n_pairs:
            break
        s, e = rng.choice(shots)
        gap = int(rng.uniform(*gap_s) * fps)
        if e - s <= gap + 1:
            gap = e - s - 2
        a = rng.randint(s, e - gap - 1)
        fa, fb = read_frame(cap, a), read_frame(cap, a + gap)
        if fa is not None and fb is not None:
            pairs.append((fa, fb))
    cap.release()
    return pairs


# ---------------------------------------------------------------- masks
class Segmenter:
    def __init__(self, device):
        import torch
        from transformers import (AutoProcessor, AutoModelForZeroShotObjectDetection,
                                  SamModel, SamProcessor)
        self.torch, self.device = torch, device
        gid = "IDEA-Research/grounding-dino-tiny"
        self.gproc = AutoProcessor.from_pretrained(gid)
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(gid).to(device).eval()
        sid = "facebook/sam-vit-base"
        self.sproc = SamProcessor.from_pretrained(sid)
        self.sam = SamModel.from_pretrained(sid).to(device).eval()
        self.prompt = ". ".join(REGIONS) + "."

    def __call__(self, img, box_thr=0.35, min_area=0.01, max_area=0.5):
        """Return list of (region_name, bool mask HxW) for confident, reasonably sized regions."""
        torch = self.torch
        pil = Image.fromarray(img)
        H, W = img.shape[:2]
        inp = self.gproc(images=pil, text=self.prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.gdino(**inp)
        res = self.gproc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=box_thr, text_threshold=0.25, target_sizes=[(H, W)])[0]
        labels = res.get("text_labels", res.get("labels"))
        boxes, names = [], []
        for box, lab in zip(res["boxes"].tolist(), labels):
            name = next((r for r in REGIONS if r in str(lab)), None)
            if name:
                boxes.append(box); names.append(name)
        if not boxes:
            return []
        sin = self.sproc(pil, input_boxes=[boxes], return_tensors="pt").to(self.device)
        with torch.no_grad():
            sout = self.sam(**sin, multimask_output=False)
        masks = self.sproc.image_processor.post_process_masks(
            sout.pred_masks.cpu(), sin["original_sizes"].cpu(), sin["reshaped_input_sizes"].cpu())[0]
        found = []
        for name, m in zip(names, masks[:, 0].numpy().astype(bool)):
            frac = m.mean()
            if min_area <= frac <= max_area:
                found.append((name, m))
        return found


# ---------------------------------------------------------------- edits
def recolor(img, mask, rng, min_delta_e=20.0):
    """Recolor the masked region. Returns (edited, delta_e) or (None, delta_e) if too subtle."""
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=2.0)[..., None]  # feathered edge
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1][mask].mean()
    new = hsv.copy()
    if sat < 40:  # black/white/gray garment: hue shift is invisible, so tint it instead
        new[..., 0] = rng.uniform(0, 180)
        new[..., 1] = np.clip(new[..., 1] + rng.uniform(90, 160), 0, 255)
        new[..., 2] = np.clip(new[..., 2] * rng.uniform(0.9, 1.3) + 25, 0, 255)
    else:
        new[..., 0] = (new[..., 0] + rng.uniform(40, 140)) % 180  # 80-280 deg hue rotation
    edited_full = cv2.cvtColor(new.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    out = (soft * edited_full + (1 - soft) * img.astype(np.float32)).astype(np.uint8)
    lab0 = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)[mask]
    lab1 = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)[mask]
    de = float(np.linalg.norm(lab0.mean(0) - lab1.mean(0)))
    return (out if de >= min_delta_e else None), de


def null_edit(img, mask):
    """Same blending path with zero change, so consistent and error frames share processing."""
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=2.0)[..., None]
    return (soft * img.astype(np.float32) + (1 - soft) * img.astype(np.float32)).astype(np.uint8)


def feather(mask, sigma=2.0):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=sigma)[..., None]


def mean_delta_e(a, b, mask):
    la = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)[mask]
    lb = cv2.cvtColor(b, cv2.COLOR_RGB2LAB).astype(np.float32)[mask]
    return float(np.linalg.norm(la.mean(0) - lb.mean(0))), float(np.linalg.norm(la - lb, axis=1).mean())


def swap_colors(img, m1, m2, min_delta_e=20.0):
    """Exchange the mean Lab colors of two regions (keeps texture/shading, keeps global palette)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    mu1, mu2 = lab[m1].mean(0), lab[m2].mean(0)
    new = lab.copy()
    new[m1] += (mu2 - mu1) * np.array([0.6, 1.0, 1.0], np.float32)  # keep some of the original lightness
    new[m2] += (mu1 - mu2) * np.array([0.6, 1.0, 1.0], np.float32)
    rgb = cv2.cvtColor(np.clip(new, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    soft = feather(m1 | m2)
    out = (soft * rgb + (1 - soft) * img.astype(np.float32)).astype(np.uint8)
    de = min(mean_delta_e(img, out, m1)[0], mean_delta_e(img, out, m2)[0])
    return (out if de >= min_delta_e else None), de


INPAINT_PROMPTS = {
    "clothing": ["a {c} {g}", "a {c} striped {g}", "a {c} plaid {g}", "a {c} {g} with a large print"],
    "hair": ["{c} short hair", "{c} curly hair", "{c} hair in a bun", "{c} long straight hair"],
    "accessory": [None],  # remove the accessory
}
COLORS = ["red", "blue", "green", "yellow", "white", "black", "pink", "orange", "purple", "brown", "gray"]
GARMENTS = {"shirt": "t-shirt", "jacket": "denim jacket", "dress": "dress", "sweater": "knit sweater",
            "coat": "trench coat", "pants": "jeans", "skirt": "skirt", "tie": "necktie"}
REMOVE_PROMPT = {"hat": "hair, no hat", "glasses": "face, eyes, no glasses", "bag": "clothes, no bag",
                 "scarf": "neck and clothes, no scarf", "necklace": "neck, skin, no necklace"}


class Inpainter:
    """Crop around the mask, inpaint at 512x512 with Stable Diffusion, paste back with a feathered mask."""
    MODELS = ["stable-diffusion-v1-5/stable-diffusion-inpainting", "runwayml/stable-diffusion-inpainting",
              "stabilityai/stable-diffusion-2-inpainting"]

    def __init__(self, device):
        import torch
        from diffusers import AutoPipelineForInpainting
        self.torch, self.device = torch, device
        err = None
        for mid in self.MODELS:
            try:
                self.pipe = AutoPipelineForInpainting.from_pretrained(
                    mid, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                    safety_checker=None).to(device)
                self.model_id = mid
                break
            except Exception as e:  # repo moved/removed: try the next mirror
                err = e
        else:
            raise RuntimeError(f"no inpainting model available: {err}")
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.enable_slicing() if hasattr(self.pipe.vae, "enable_slicing") else None

    @staticmethod
    def crop_box(mask, H, W, pad=1.6, min_side=160):
        ys, xs = np.where(mask)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        side = max(min_side, pad * max(ys.max() - ys.min(), xs.max() - xs.min()))
        side = int(min(side, H, W))
        y0 = int(np.clip(cy - side / 2, 0, H - side)); x0 = int(np.clip(cx - side / 2, 0, W - side))
        return y0, x0, side

    def _paste(self, img, patch, box, mask):
        y0, x0, side = box
        out = img.astype(np.float32).copy()
        patch = cv2.resize(patch, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
        soft = feather(mask, 3.0)[y0:y0 + side, x0:x0 + side]
        out[y0:y0 + side, x0:x0 + side] = soft * patch + (1 - soft) * out[y0:y0 + side, x0:x0 + side]
        return out.astype(np.uint8)

    def null(self, img, mask, box):
        """VAE round trip of the same crop: the consistent frame gets the same diffusion artifacts."""
        torch = self.torch
        y0, x0, side = box
        crop = cv2.resize(img[y0:y0 + side, x0:x0 + side], (512, 512), interpolation=cv2.INTER_CUBIC)
        x = torch.from_numpy(crop).permute(2, 0, 1)[None].to(self.device, self.pipe.vae.dtype) / 127.5 - 1
        with torch.no_grad():
            z = self.pipe.vae.encode(x).latent_dist.mean
            y = self.pipe.vae.decode(z).sample
        rec = ((y[0].permute(1, 2, 0).float().clamp(-1, 1) + 1) * 127.5).cpu().numpy().astype(np.uint8)
        return self._paste(img, rec, box, mask)

    def __call__(self, img, mask, name, category, rng, steps=18):
        H, W = img.shape[:2]
        box = self.crop_box(mask, H, W)
        y0, x0, side = box
        crop = cv2.resize(img[y0:y0 + side, x0:x0 + side], (512, 512), interpolation=cv2.INTER_CUBIC)
        m = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))[y0:y0 + side, x0:x0 + side]
        m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST)
        if category == "accessory":
            prompt, what = REMOVE_PROMPT.get(name, "background"), "remove"
        else:
            tmpl = INPAINT_PROMPTS[category][rng.integers(len(INPAINT_PROMPTS[category]))]
            prompt = tmpl.format(c=COLORS[rng.integers(len(COLORS))], g=GARMENTS.get(name, name))
            what = prompt
        gen = self.torch.Generator(self.device).manual_seed(int(rng.integers(1 << 30)))
        res = self.pipe(prompt=prompt + ", photo, realistic, consistent lighting",
                        negative_prompt="cartoon, drawing, blurry, deformed, text, watermark",
                        image=Image.fromarray(crop), mask_image=Image.fromarray(m),
                        num_inference_steps=steps, guidance_scale=7.5, generator=gen,
                        height=512, width=512).images[0]
        dil = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        out = self._paste(img, np.asarray(res), box, dil)
        return out, box, dil, what


# ---------------------------------------------------------------- helpers
def resize_short(img, short=448):
    h, w = img.shape[:2]
    s = short / min(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def save_jpg(img, path):
    Image.fromarray(img).save(path, quality=92)


def contact_sheet(rows, out_path, n=24, thumb=200):
    rows = rows[:n]
    if not rows:
        return
    sheet = Image.new("RGB", (thumb * 3, thumb * len(rows)), "white")
    for i, (a, b, orig_b, m, title) in enumerate(rows):
        overlay = orig_b.copy()  # mask shown on the unedited frame
        overlay[m] = (0.5 * overlay[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        for j, im in enumerate([a, b, overlay]):
            t = Image.fromarray(im); t.thumbnail((thumb, thumb))
            sheet.paste(t, (j * thumb, i * thumb))
        ImageDraw.Draw(sheet).text((4, i * thumb + 4), title, fill=(255, 255, 0))
    sheet.save(out_path)


FIELDS = ["pair_id", "video_id", "split", "frame_a", "frame_b", "label", "error_type",
          "region", "mask_path", "delta_e", "edit", "area", "edit_detail"]


def write_manifest(rows, out):
    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs_per_video", type=int, default=20)
    ap.add_argument("--gap", type=float, nargs=2, default=[2.0, 5.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--edits", default="recolor=1",
                    help="error mix, e.g. recolor=0.35,swap=0.25,inpaint=0.4 (v1 = recolor only)")
    ap.add_argument("--min_pixel_de", type=float, default=12.0, help="inpaint: mean per-pixel dE in the mask")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()
    mix = {k: float(v) for k, v in (kv.split("=") for kv in args.edits.split(","))}

    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed + 1000 * args.shard)
    for d in ["frames", "masks"]:
        os.makedirs(os.path.join(args.out, d), exist_ok=True)

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    seg = Segmenter(device)
    inpainter = Inpainter(device) if mix.get("inpaint", 0) > 0 else None

    vids = sorted(f for f in os.listdir(args.videos) if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm")))
    vid_ids = [os.path.splitext(v)[0] for v in vids]
    shuffled = vid_ids[:]; rng.shuffle(shuffled)
    n = len(shuffled); n_tr, n_va = round(0.8 * n), round(0.1 * n)
    split_of = {v: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test")
                for i, v in enumerate(shuffled)}

    rng = random.Random(args.seed + 1000 * args.shard)  # split above uses the shared seed
    rows, sheet_rows = [], []
    stats = {"pairs_sampled": 0, "no_region": 0, "too_subtle": 0, **{f"edit_{k}": 0 for k in mix}}
    man = os.path.join(args.out, "manifest.csv")
    if os.path.exists(man):  # resume: keep rows from videos already done
        rows = list(csv.DictReader(open(man)))
        print(f"resuming: {len({r['video_id'] for r in rows})} videos already done")
    done = {r["video_id"] for r in rows}
    for i, (vf, vid) in enumerate(zip(vids, vid_ids)):
        if vid in done or i % args.num_shards != args.shard:
            continue
        pairs = sample_pairs(os.path.join(args.videos, vf), args.pairs_per_video, args.gap, rng)
        stats["pairs_sampled"] += len(pairs)
        print(f"{vid}: {len(pairs)} pairs ({split_of[vid]})")
        for k, (fa, fb) in enumerate(pairs):
            fa, fb = resize_short(fa), resize_short(fb)
            regions = seg(fb)
            # the same region must be visible in frame_a at a similar size,
            # otherwise the "consistent" pair does not show the same thing (e.g. camera moved)
            regions_a = {}
            for n_a, m_a in seg(fa):
                regions_a[n_a] = max(regions_a.get(n_a, 0.0), float(m_a.mean()))
            regions = [(n, m) for n, m in regions
                       if n in regions_a and 0.5 <= regions_a[n] / max(m.mean(), 1e-6) <= 2.0]
            if not regions:
                stats["no_region"] += 1
                continue
            name, mask = regions[rng.randrange(len(regions))]
            kinds = [k for k in mix if k != "inpaint" or inpainter is not None]
            colorable = [(n, m) for n, m in regions if REGIONS[n] in ("clothing", "hair")]
            pairs_ok = [(a, b) for ai, a in enumerate(colorable) for b in colorable[ai + 1:]
                        if a[0] != b[0] and not (a[1] & b[1]).any()]
            if not pairs_ok:
                kinds = [k for k in kinds if k != "swap"]
            kind = rng.choices(kinds, weights=[mix[k] for k in kinds])[0]
            null_b, detail = None, ""
            if kind == "swap":
                (name, m1), (n2, m2) = pairs_ok[rng.randrange(len(pairs_ok))]
                mask = m1 | m2
                edited, de = swap_colors(fb, m1, m2)
                detail = f"{name}<->{n2}"
            elif kind == "inpaint":
                edited, box, mask, detail = inpainter(fb, mask, name, REGIONS[name], nrng)
                de, pixel_de = mean_delta_e(fb, edited, mask)
                if pixel_de < args.min_pixel_de:
                    edited = None
                else:
                    null_b = inpainter.null(fb, mask, box)
            else:
                edited, de = recolor(fb, mask, nrng)
            if edited is None:
                stats["too_subtle"] += 1
                continue
            stats[f"edit_{kind}"] += 1
            if null_b is None:
                null_b = null_edit(fb, mask)
            pid = f"{vid}_{k:03d}"
            pa = f"frames/{pid}_a.jpg"
            pb0, pb1, pm = f"frames/{pid}_b0.jpg", f"frames/{pid}_b1.jpg", f"masks/{pid}.png"
            save_jpg(fa, os.path.join(args.out, pa))
            save_jpg(null_b, os.path.join(args.out, pb0))
            save_jpg(edited, os.path.join(args.out, pb1))
            Image.fromarray(mask.astype(np.uint8) * 255).save(os.path.join(args.out, pm))
            common = dict(video_id=vid, split=split_of[vid], frame_a=pa, region=name, mask_path=pm,
                          edit=kind, area=round(float(mask.mean()), 4))
            rows.append(dict(pair_id=pid + "_c", frame_b=pb0, label=0, error_type="none",
                             delta_e=0.0, edit_detail="", **common))
            rows.append(dict(pair_id=pid + "_e", frame_b=pb1, label=1, error_type=REGIONS[name],
                             delta_e=round(de, 1), edit_detail=detail, **common))
            if len(sheet_rows) < 24:
                sheet_rows.append((fa, edited, fb, mask, f"{pid} {kind} {name} dE={de:.0f}"))
        write_manifest(rows, args.out)

    write_manifest(rows, args.out)
    contact_sheet(sheet_rows, os.path.join(args.out, f"contact_sheet_shard{args.shard}.jpg"))

    summary = {"videos": len(vids), "examples": len(rows), **stats,
               "per_split": {s: sum(r["split"] == s for r in rows) for s in ["train", "val", "test"]},
               "per_error_type": {t: sum(r["error_type"] == t for r in rows)
                                  for t in ["clothing", "hair", "accessory"]}}
    json.dump(summary, open(os.path.join(args.out, f"summary_shard{args.shard}.json"), "w"), indent=2)
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write(
            "# Pilot pairs (Spot the Goof)\n"
            "- manifest.csv: one row per example. frame_a = reference, frame_b = second frame.\n"
            "- label 1 = synthetic continuity error (masked region recolored), 0 = consistent.\n"
            "- Each source pair appears twice (_c and _e) with the same frame_a; both b-frames go\n"
            "  through identical blend + JPEG processing. mask_path = edited region (use for IoU).\n"
            "- split is by video_id (80/10/10): never mix videos across splits.\n"
            "- delta_e = mean Lab color change in the mask (edit strength). See summary.json.\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
