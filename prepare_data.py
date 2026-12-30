"""Prepare FaceForensics++ data: extract frames, detect faces, build memmaps.

Usage:
    python prepare_data.py --ffpp_dir E:/FaceForensics++ --output_dir data/ffpp

Expected ffpp_dir structure:
    original_sequences/youtube/c23/videos/000.mp4 ... 999.mp4
    manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures}/c23/videos/
    manipulation_masks/{method}/c23/masks/{video_id}/ (optional)
    splits/train.json  (or train.json at root)

Outputs per split (train/val/test):
    data/ffpp/{split}.mmap   uint8 memmap (N,224,224,3)
    data/ffpp/{split}.csv    manifest: idx,label,method,video_id,compression
    data/ffpp/masks_{split}.mmap  (optional, if masks exist)
"""
import argparse
import csv
import json
import os
import sys
import urllib.request

import cv2
import numpy as np
from tqdm import tqdm

METHODS = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
SPLIT_URL = 'https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ffpp_dir', required=True, help='Root of FaceForensics++ dataset')
    p.add_argument('--output_dir', default='data/ffpp')
    p.add_argument('--compression', default='c23', choices=['c23', 'c40'])
    p.add_argument('--frames_real', type=int, default=32)
    p.add_argument('--frames_fake', type=int, default=8)
    p.add_argument('--val_test_frames', type=int, default=8)
    p.add_argument('--face_scale', type=float, default=1.3)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--align', action='store_true', help='MTCNN 5-point alignment (nuance)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--also_c40_test', action='store_true',
                   help='Also build C40 test memmap')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Split handling
# ---------------------------------------------------------------------------
def ensure_splits(ffpp_dir):
    """Find or download the FF++ split JSON files."""
    for name in ('train', 'val', 'test'):
        candidates = [
            os.path.join(ffpp_dir, 'splits', f'{name}.json'),
            os.path.join(ffpp_dir, f'{name}.json'),
        ]
        found = False
        for c in candidates:
            if os.path.exists(c):
                found = True
                break
        if not found:
            dest = os.path.join(ffpp_dir, 'splits', f'{name}.json')
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            url = SPLIT_URL.format(name)
            print(f'Downloading split file: {url}')
            urllib.request.urlretrieve(url, dest)


def load_splits(ffpp_dir):
    splits = {}
    for name in ('train', 'val', 'test'):
        for loc in (os.path.join(ffpp_dir, 'splits'), ffpp_dir):
            path = os.path.join(loc, f'{name}.json')
            if os.path.exists(path):
                with open(path) as f:
                    splits[name] = json.load(f)
                break
    return splits


def build_split_maps(splits):
    """Return vid_to_split and pair_to_split dicts (string keys)."""
    vid_to_split, pair_to_split = {}, {}
    for split, pairs in splits.items():
        for a, b in pairs:
            sa, sb = str(a).zfill(3), str(b).zfill(3)
            vid_to_split[sa] = split
            vid_to_split[sb] = split
            pair_to_split[f'{sa}_{sb}'] = split
    return vid_to_split, pair_to_split


# ---------------------------------------------------------------------------
# Video / face helpers
# ---------------------------------------------------------------------------
def evenly_spaced_indices(total_frames, n):
    if total_frames <= 0 or n <= 0:
        return []
    n = min(n, total_frames)
    return np.linspace(0, total_frames - 1, n, dtype=int).tolist()


def read_frames(video_path, indices):
    cap = cv2.VideoCapture(video_path)
    frames = []
    for idx in sorted(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append((idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def crop_face_box(frame_rgb, box, face_scale, size):
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw = (x2 - x1) * face_scale
    bh = (y2 - y1) * face_scale
    side = max(bw, bh)
    x1 = max(0, int(cx - side / 2))
    y1 = max(0, int(cy - side / 2))
    x2 = min(w, int(cx + side / 2))
    y2 = min(h, int(cy + side / 2))
    crop = frame_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None
    crop = cv2.resize(crop, (size, size))
    return crop, (x1, y1, x2, y2)


def crop_mask(mask_path, bbox, size):
    if not os.path.exists(mask_path):
        return None
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    x1, y1, x2, y2 = bbox
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def process_videos(ffpp_dir, compression, splits_map, pair_map, detector,
                   frames_real, frames_fake, val_test_frames,
                   face_scale, size, output_dir, has_masks):
    """Extract faces from all videos, write memmaps + CSVs per split."""
    os.makedirs(output_dir, exist_ok=True)

    # Collect per-split data
    split_data = {s: [] for s in ('train', 'val', 'test')}

    orig_dir = os.path.join(ffpp_dir, 'original_sequences', 'youtube', compression, 'videos')

    # --- original videos ---
    print('\n=== Processing original (real) videos ===')
    orig_videos = sorted([f for f in os.listdir(orig_dir) if f.endswith('.mp4')])
    for vfile in tqdm(orig_videos, desc='Real'):
        vid = vfile.replace('.mp4', '')
        split = splits_map.get(vid)
        if split is None:
            continue
        n = frames_real if split == 'train' else val_test_frames
        vpath = os.path.join(orig_dir, vfile)
        cap = cv2.VideoCapture(vpath)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        indices = evenly_spaced_indices(total, n)
        frames = read_frames(vpath, indices)
        for fidx, frgb in frames:
            boxes, probs = detector.detect(frgb)
            if boxes is None or len(boxes) == 0:
                continue
            best = int(probs.argmax())
            face, bbox = crop_face_box(frgb, boxes[best], face_scale, size)
            if face is None:
                continue
            split_data[split].append(dict(
                face=face, label=0, method='real', video_id=vid,
                frame_idx=fidx, mask=None,
            ))

    # --- manipulated videos ---
    for method in METHODS:
        mdir = os.path.join(ffpp_dir, 'manipulated_sequences', method, compression, 'videos')
        mask_base = os.path.join(ffpp_dir, 'manipulation_masks', method, compression, 'masks')
        if not os.path.isdir(mdir):
            print(f'  [SKIP] {mdir} not found')
            continue
        print(f'\n=== Processing {method} ===')
        fake_videos = sorted([f for f in os.listdir(mdir) if f.endswith('.mp4')])
        for vfile in tqdm(fake_videos, desc=method):
            vid = vfile.replace('.mp4', '')
            split = pair_map.get(vid)
            if split is None:
                # try reversed pair
                parts = vid.split('_')
                if len(parts) == 2:
                    split = pair_map.get(f'{parts[1]}_{parts[0]}')
            if split is None:
                continue
            n = frames_fake if split == 'train' else val_test_frames
            vpath = os.path.join(mdir, vfile)
            cap = cv2.VideoCapture(vpath)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            indices = evenly_spaced_indices(total, n)
            frames = read_frames(vpath, indices)
            for fidx, frgb in frames:
                boxes, probs = detector.detect(frgb)
                if boxes is None or len(boxes) == 0:
                    continue
                best = int(probs.argmax())
                face, bbox = crop_face_box(frgb, boxes[best], face_scale, size)
                if face is None:
                    continue
                # mask
                mask_crop = None
                if has_masks and bbox is not None:
                    mpath = os.path.join(mask_base, vid, f'{fidx:04d}.png')
                    mask_crop = crop_mask(mpath, bbox, size)
                split_data[split].append(dict(
                    face=face, label=1, method=method, video_id=vid,
                    frame_idx=fidx, mask=mask_crop,
                ))

    # --- write memmaps + CSVs ---
    for split in ('train', 'val', 'test'):
        entries = split_data[split]
        n = len(entries)
        if n == 0:
            print(f'[WARN] No data for split={split}')
            continue

        print(f'\nWriting {split}: {n} faces')

        # face memmap
        mmap_path = os.path.join(output_dir, f'{split}.mmap')
        mmap = np.memmap(mmap_path, dtype=np.uint8, mode='w+', shape=(n, size, size, 3))
        for i, e in enumerate(entries):
            mmap[i] = e['face']
        mmap.flush()
        del mmap

        # mask memmap (if any masks exist)
        any_mask = any(e['mask'] is not None for e in entries)
        if any_mask:
            mask_path = os.path.join(output_dir, f'masks_{split}.mmap')
            mmask = np.memmap(mask_path, dtype=np.uint8, mode='w+', shape=(n, size, size))
            for i, e in enumerate(entries):
                if e['mask'] is not None:
                    mmask[i] = e['mask']
                else:
                    mmask[i] = 0  # real images get all-zero mask
            mmask.flush()
            del mmask
            print(f'  Masks written to {mask_path}')

        # manifest CSV
        csv_path = os.path.join(output_dir, f'{split}.csv')
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['idx', 'label', 'method', 'video_id',
                                               'frame_idx', 'compression', 'has_mask'])
            w.writeheader()
            for i, e in enumerate(entries):
                w.writerow(dict(idx=i, label=e['label'], method=e['method'],
                                video_id=e['video_id'], frame_idx=e['frame_idx'],
                                compression=compression,
                                has_mask=int(e['mask'] is not None)))
        print(f'  CSV: {csv_path}  Memmap: {mmap_path}  shape=({n},{size},{size},3)')

    # summary
    for split in ('train', 'val', 'test'):
        entries = split_data[split]
        n_real = sum(1 for e in entries if e['label'] == 0)
        n_fake = sum(1 for e in entries if e['label'] == 1)
        print(f'{split}: {len(entries)} total  ({n_real} real, {n_fake} fake)')


def main():
    args = parse_args()

    ensure_splits(args.ffpp_dir)
    splits = load_splits(args.ffpp_dir)
    vid_map, pair_map = build_split_maps(splits)
    print(f'Splits: train={len(splits["train"])} val={len(splits["val"])} test={len(splits["test"])} pairs')

    # check for masks
    mask_dir = os.path.join(args.ffpp_dir, 'manipulation_masks')
    has_masks = os.path.isdir(mask_dir)
    print(f'Masks available: {has_masks}')

    # MTCNN face detector
    try:
        from facenet_pytorch import MTCNN
    except ImportError:
        print('facenet-pytorch not installed. Run: pip install facenet-pytorch --no-deps')
        sys.exit(1)
    detector = MTCNN(keep_all=False, device=args.device, post_process=False)

    process_videos(
        ffpp_dir=args.ffpp_dir,
        compression=args.compression,
        splits_map=vid_map,
        pair_map=pair_map,
        detector=detector,
        frames_real=args.frames_real,
        frames_fake=args.frames_fake,
        val_test_frames=args.val_test_frames,
        face_scale=args.face_scale,
        size=args.size,
        output_dir=args.output_dir,
        has_masks=has_masks,
    )

    # C40 test set
    if args.also_c40_test:
        c40_orig = os.path.join(args.ffpp_dir, 'original_sequences', 'youtube', 'c40', 'videos')
        if os.path.isdir(c40_orig):
            print('\n\n=== Building C40 test set ===')
            process_videos(
                ffpp_dir=args.ffpp_dir,
                compression='c40',
                splits_map={k: v for k, v in vid_map.items() if v == 'test'},
                pair_map={k: v for k, v in pair_map.items() if v == 'test'},
                detector=detector,
                frames_real=args.val_test_frames,
                frames_fake=args.val_test_frames,
                val_test_frames=args.val_test_frames,
                face_scale=args.face_scale,
                size=args.size,
                output_dir=os.path.join(args.output_dir, 'c40_test'),
                has_masks=has_masks,
            )
        else:
            print(f'C40 videos not found at {c40_orig}, skipping')


if __name__ == '__main__':
    main()
