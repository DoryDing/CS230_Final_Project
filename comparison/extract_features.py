"""Explicitly invoked offline feature extraction. Never runs during training imports."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .common import config, device_for, digest, feature_name, inside, read_manifest

MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)

def prepare(image, short=224, max_long=392, patch=14):
    if short % patch or max_long % patch:
        raise ValueError('Image dimensions must be multiples of patch size')
    w, h = image.size
    if w <= h:
        nw, nh = short, min(max_long, round(h * short / w / patch) * patch)
    else:
        nh, nw = short, min(max_long, round(w * short / h / patch) * patch)
    rgb = np.array(image.convert('RGB').resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    pixels = ((rgb - MEAN) / STD).transpose(2, 0, 1).copy()
    # OpenCV float input produces CIELAB, not the uint8-encoded LAB values.
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB) / np.array([100, 128, 128], np.float32)
    gh, gw = nh // patch, nw // patch
    cells = lab.reshape(gh, patch, gw, patch, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, patch * patch, 3)
    color = np.concatenate([cells.mean(1), cells.std(1)], axis=-1).astype(np.float32)
    return pixels, color, (gh, gw)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--config', default='configs/comparison_pilot.json')
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    cfg = config(args.config)['features']
    rows = read_manifest(args.data)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    metadata = {'schema': 1, 'features': cfg, 'manifest_sha256': digest(Path(args.data) / 'manifest.csv')}
    meta_path = cache / 'metadata.json'
    import torch
    from transformers import AutoModel
    from huggingface_hub import model_info
    # Resolve the public Hub revision explicitly: Transformers 5 no longer
    # guarantees the private config._commit_hash field. Load that exact SHA
    # so the recorded provenance always matches the weights used.
    encoder_commit = model_info(cfg['model'], revision=cfg['revision']).sha
    if not encoder_commit:
        raise ValueError('Cannot resolve encoder revision from the Hub')
    device = device_for(args.device)
    model = AutoModel.from_pretrained(cfg['model'], revision=encoder_commit).to(device).eval()
    model.requires_grad_(False)
    metadata['encoder_commit'] = encoder_commit
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Cache metadata or resolved encoder differs; choose a new cache directory')
    meta_path.write_text(json.dumps(metadata, indent=2))
    if model.config.patch_size != cfg['patch'] or model.config.hidden_size != cfg['dim']:
        raise ValueError('Encoder dimensions differ from config')
    frames = sorted({r[k] for r in rows for k in ('frame_a', 'frame_b')})
    for i, relative in enumerate(frames):
        source = inside(args.data, relative)
        source_hash = digest(source)
        dest = cache / feature_name(relative)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                if str(z['source_hash']) != source_hash:
                    raise ValueError(f'Source image changed: {relative}; choose a new cache')
            continue
        with Image.open(source) as image:
            pixels, color, grid = prepare(image, cfg['short'], cfg['max_long'], cfg['patch'])
        with torch.inference_mode():
            hidden = model(pixel_values=torch.from_numpy(pixels)[None].to(device)).last_hidden_state[0]
        # dinov2-base has one CLS token, followed by spatial patch tokens.
        if hidden.shape[0] != grid[0] * grid[1] + 1:
            raise ValueError('Unexpected special tokens; use the configured non-register encoder')
        tokens = hidden[1:].float().cpu().numpy().astype(np.float16)
        temporary = dest.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, semantic=tokens, color=color, grid=np.array(grid),
                            source_hash=np.array(source_hash), source_path=np.array(relative))
        temporary.replace(dest)
        print(f'{i + 1}/{len(frames)} {relative}', flush=True)

if __name__ == '__main__':
    main()
